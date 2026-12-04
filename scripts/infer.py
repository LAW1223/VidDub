"""Run clip or bounded-window VidDub inference from a local/HF model repo.

Example:
    python scripts/infer.py --model organization/VidDub \
        --video input.mp4 --audio target.wav --output output.mp4
"""
import argparse
import json
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
for path in (PROJECT,):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def import_runtime():
    """Import GPU/media dependencies only after CLI parsing succeeds."""
    global decord, librosa, np, torch, snapshot_download, load_file
    global CausalConfig, CausalWanDub, autocast, rollout, schedule
    global DubAudioAdapter, HarmonizationConfig, full_context_runtime, FPS, SR, ZeroLatents
    global Mp4StreamWriter, build_inputs, load_models, to_video_tensor, write_mp4
    global DecordFrameSource, PaddedFrameSource, TrimmingFrameWriter
    global dub_video, dub_video_stream, resolve_padding_frames

    import librosa
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file

    from viddub.causal.model import CausalConfig, CausalWanDub
    from viddub.causal.runtime import autocast
    from viddub.causal.sampling import rollout, schedule
    from viddub.full_context.audio import DubAudioAdapter
    from viddub.full_context.color_harmonization import HarmonizationConfig
    # Import inference/mediapipe/torch before decord so decord's bundled VC++
    # runtime on Windows does not shadow the newer runtime expected by mediapipe.
    from viddub.full_context.inference import (
        DecordFrameSource, PaddedFrameSource, TrimmingFrameWriter,
        dub_video, dub_video_stream, resolve_padding_frames,
    )
    from viddub.full_context import runtime as full_context_runtime
    from viddub.full_context.runtime import (
        FPS, SR, Mp4StreamWriter, ZeroLatents, build_inputs, load_models,
        to_video_tensor, write_mp4,
    )
    import decord


def resolve_model(value, revision=None):
    local = Path(value).expanduser()
    if local.is_dir():
        return local.resolve()
    return Path(snapshot_download(
        repo_id=value, revision=revision,
        allow_patterns=["*.json", "*.md", "*.safetensors",
                        "dit/*", "vace/*", "audio_adapter/*"]))


def component_paths(model_dir, config):
    paths = {name: model_dir / relative
             for name, relative in config["components"].items()}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing model files: {missing}")
    return paths


def load_release(model_dir, device):
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    config = json.loads(config_path.read_text())
    if config.get("model_type") != "viddub":
        raise ValueError("The model directory is not a VidDub release")
    required = {
        "stage", "student_steps", "shift", "fps", "latent_chunk_size",
        "num_reference_latents", "inference_audio_cfg", "components",
    }
    missing_keys = sorted(required - config.keys())
    if missing_keys:
        raise ValueError(f"Incomplete VidDub config: {missing_keys}")
    if float(config["inference_audio_cfg"]) != 1.0:
        raise ValueError("Published VidDub checkpoints require inference audio CFG 1")
    if config["stage"] != "bidirectional_sft":
        if (
            config["stage"] != "dmd"
            or config.get("paper_selected") is not True
            or config.get("causal") is not False
            or config.get("source_run") != "FULL2_DMD_R4"
        ):
            raise ValueError(
                "The released two-step path requires the paper-selected "
                "full-context FULL2_DMD_R4 checkpoint")
    paths = component_paths(model_dir, config)
    pipe, whisper = load_models(device, include_text_encoder=False)
    pipe.dit.load_state_dict(load_file(str(paths["dit"]), device=str(device)), strict=True)
    pipe.vace.load_state_dict(load_file(str(paths["vace"]), device=str(device)), strict=True)
    adapter = DubAudioAdapter().to(device)
    adapter.load_state_dict(
        load_file(str(paths["audio_adapter"]), device=str(device)), strict=True)
    adapter.eval()
    return config, pipe, whisper, adapter


def parse_audio_cfg(value, num_steps=None):
    """Parse scalar or comma-separated per-step audio CFG (e.g. '1.0' or '2.0,1.4')."""
    if value is None:
        return None
    if isinstance(value, str):
        parts = [part.strip() for part in value.split(",") if part.strip()]
        if not parts:
            raise ValueError("audio_cfg cannot be empty")
        values = [float(part) for part in parts]
    elif isinstance(value, (int, float)):
        values = [float(value)]
    else:
        values = [float(item) for item in value]
        if not values:
            raise ValueError("audio_cfg sequence cannot be empty")
    for item in values:
        if not (item == item) or item < 1.0 or item == float("inf"):
            raise ValueError(f"audio_cfg values must be finite and >= 1.0; got {value!r}")
    if len(values) == 1:
        return values[0]
    if num_steps is not None and len(values) != int(num_steps):
        raise ValueError(
            f"audio_cfg schedule length ({len(values)}) must equal steps ({num_steps})"
        )
    return tuple(values)


def two_step_sampler(model, config):
    @torch.no_grad()
    def sample(pipe, whisper, adapter, zero, clip, audio, steps=None,
               audio_cfg=1.0, seed=0, fps=FPS):
        trained_steps = int(config["student_steps"])
        if steps is not None and int(steps) != trained_steps:
            raise ValueError(
                f"This checkpoint was trained for {trained_steps} steps; got {steps}")
        resolved_audio_cfg = parse_audio_cfg(audio_cfg, num_steps=trained_steps)
        num_frames = len(clip["frames"])
        video = to_video_tensor(clip["frames"], pipe)
        keep = torch.from_numpy(~clip["mask"]).to(video)[None, None, None]
        latents = {
            "x0": pipe.vae.encode(video, device=pipe.device)[0],
            "inactive": pipe.vae.encode(video * keep, device=pipe.device)[0],
            "ref": pipe.vae.encode(
                to_video_tensor(clip["ref"][None], pipe), device=pipe.device)[0],
        }
        x0, vace_context, context = build_inputs(
            latents, clip["mask"], num_frames, zero,
            drop_ref=int(config["num_reference_latents"]) == 0)
        whisper_hs = whisper([audio], pipe.device, torch.bfloat16)
        model.config = CausalConfig(
            int(config["latent_chunk_size"]),
            int(config["num_reference_latents"]), float(fps))
        conditions = {
            "context": context.to(torch.bfloat16),
            "vace_context": vace_context.to(torch.bfloat16),
            "whisper_hs": whisper_hs.to(torch.bfloat16),
            "num_frames": num_frames,
        }
        noise = torch.randn(
            x0.shape,
            generator=torch.Generator(device=x0.device).manual_seed(seed),
            device=x0.device, dtype=torch.bfloat16)
        with autocast(x0.device, "bf16"):
            output = rollout(
                model, x0.to(torch.bfloat16), conditions,
                schedule(trained_steps, float(config["shift"]), x0.device),
                noise=noise, use_cache=bool(config.get("causal", False)),
                audio_cfg=resolved_audio_cfg)
        video = pipe.vae.decode(
            output[:, :, int(config["num_reference_latents"]):].to(pipe.torch_dtype),
            device=pipe.device)
        return ((video[0].permute(1, 2, 3, 0).float().clamp(-1, 1) + 1)
                * 127.5).round().byte().cpu().numpy()

    return sample


def load_inference_runtime(model, weight_root, device="cuda", revision=None,
                           sft_steps=None, sft_audio_cfg=None):
    """Load the release model once for one or more inference calls."""
    import_runtime()
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for full VidDub inference")
    weight_root = Path(weight_root).expanduser().resolve()
    full_context_runtime.WEIGHTS = weight_root
    full_context_runtime.VACE_DIR = weight_root / "Wan2.1-VACE-1.3B"
    required = [
        full_context_runtime.VACE_DIR / "diffusion_pytorch_model.safetensors",
        full_context_runtime.VACE_DIR / "Wan2.1_VAE.pth",
        full_context_runtime.VACE_DIR / "models_t5_umt5-xxl-enc-bf16.pth",
        full_context_runtime.VACE_DIR / "google/umt5-xxl",
        weight_root / "whisper-small/model.safetensors",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing base dependencies. Follow the model-card Quick Start. "
            f"Missing: {missing}")
    model_dir = resolve_model(model, revision)
    torch_device = torch.device(device)
    config, pipe, whisper, adapter = load_release(model_dir, torch_device)
    zero = ZeroLatents(pipe)

    sample_fn = None
    steps = int(config["student_steps"])
    audio_cfg = float(config["inference_audio_cfg"])
    if config["stage"] != "bidirectional_sft":
        if sft_steps is not None:
            raise ValueError("--sft-steps applies only to bidirectional_sft checkpoints")
        if sft_audio_cfg is not None and float(sft_audio_cfg) != 1.0:
            raise ValueError("Published VidDub DMD checkpoints require audio CFG 1")
        causal = bool(config.get("causal", False))
        inference_model = CausalWanDub(
            pipe.dit, pipe.vace, adapter,
            CausalConfig(
                int(config["latent_chunk_size"]),
                int(config["num_reference_latents"]),
                float(config["fps"]),
            ),
            causal=causal,
        ).eval().requires_grad_(False)
        sample_fn = two_step_sampler(inference_model, config)
    else:
        if sft_steps is not None:
            steps = int(sft_steps)
        if sft_audio_cfg is not None:
            audio_cfg = float(sft_audio_cfg)
    return {
        "models": (pipe, whisper, adapter, zero),
        "config": config,
        "steps": steps,
        "audio_cfg": audio_cfg,
        "sample_fn": sample_fn,
    }


def infer_file(runtime, video, audio, output, seed=0, mode="auto", overlap=17,
               feather=None, harmonize=True, chroma_field_strength=None,
               luminance_field_strength=None, composite_mask="box",
               detail_preserve=0.0, lead_in_seconds=0.0, lead_out_seconds=0.0,
               audio_cfg=None, deroll=True):
    """Run one media pair with an already loaded inference runtime."""
    video = str(video)
    audio = str(audio)
    output = Path(output)
    if composite_mask not in {"box", "contour", "tight"}:
        raise ValueError(
            f"composite_mask must be 'box', 'contour', or 'tight'; got {composite_mask!r}"
        )
    detail_preserve = float(detail_preserve)
    if not np.isfinite(detail_preserve) or not 0.0 <= detail_preserve <= 1.0:
        raise ValueError(f"detail_preserve must be in [0, 1]; got {detail_preserve}")
    effective_feather = 15 if feather is None else int(feather)
    if effective_feather < 1:
        raise ValueError(f"feather must be >= 1; got {feather}")
    harm_kwargs = {}
    if feather is not None:
        harm_kwargs["feather_px"] = float(effective_feather)
    if chroma_field_strength is not None:
        strength = float(chroma_field_strength)
        if not 0.0 <= strength <= 1.0:
            raise ValueError(f"chroma_field_strength must be in [0, 1]; got {strength}")
        harm_kwargs["chroma_field_strength"] = strength
    if luminance_field_strength is not None:
        lum_strength = float(luminance_field_strength)
        if not 0.0 <= lum_strength <= 1.0:
            raise ValueError(
                f"luminance_field_strength must be in [0, 1]; got {lum_strength}"
            )
        harm_kwargs["luminance_field_strength"] = lum_strength
    harmonization_config = HarmonizationConfig(**harm_kwargs) if harm_kwargs else None
    reader = decord.VideoReader(video, num_threads=2)
    fps = float(reader.get_avg_fps())
    num_frames = len(reader)
    lead_in_frames, lead_out_frames = resolve_padding_frames(
        lead_in_seconds, lead_out_seconds, fps=fps
    )
    has_padding = bool(lead_in_frames or lead_out_frames)
    if mode == "clip" and has_padding:
        raise ValueError(
            "lead_in_seconds and lead_out_seconds cannot be used with --mode clip; "
            "use --mode auto or --mode windowed"
        )
    waveform = librosa.load(audio, sr=SR, mono=True)[0]
    audio_samples = round(num_frames / fps * SR)
    waveform = np.pad(
        waveform[:audio_samples],
        (0, max(0, audio_samples - len(waveform))),
    )
    if has_padding:
        lead_in_samples = round(lead_in_frames / fps * SR)
        lead_out_samples = round(lead_out_frames / fps * SR)
        infer_waveform = np.pad(
            waveform, (lead_in_samples, lead_out_samples), mode="constant"
        )
    else:
        infer_waveform = waveform
    output.parent.mkdir(parents=True, exist_ok=True)
    effective_audio_cfg = (
        parse_audio_cfg(audio_cfg, num_steps=runtime["steps"])
        if audio_cfg is not None
        else parse_audio_cfg(runtime.get("audio_cfg", 1.0), num_steps=runtime["steps"])
    )
    padded_num_frames = num_frames + lead_in_frames + lead_out_frames
    if padded_num_frames <= 162:
        frames = reader[:].asnumpy()
        if has_padding:
            frames = np.pad(
                frames,
                ((lead_in_frames, lead_out_frames), (0, 0), (0, 0), (0, 0)),
                mode="edge",
            )
        generated = dub_video(
            runtime["models"], frames, infer_waveform,
            steps=runtime["steps"], audio_cfg=effective_audio_cfg, feather=effective_feather, seed=seed,
            fps=fps, overlap=overlap, mode=mode, harmonize=harmonize,
            sample_fn=runtime["sample_fn"],
            harmonization_config=harmonization_config,
            composite_mask=composite_mask,
            detail_preserve=detail_preserve,
            deroll=deroll,
        )
        if has_padding:
            generated = generated[lead_in_frames:lead_in_frames + num_frames]
        write_mp4(output, generated, waveform, fps=fps)
    else:
        frame_source = DecordFrameSource(reader)
        if has_padding:
            frame_source = PaddedFrameSource(
                frame_source,
                lead_in_frames=lead_in_frames,
                lead_out_frames=lead_out_frames,
            )
        with Mp4StreamWriter(
            output,
            frame_source.width,
            frame_source.height,
            audio=waveform,
            fps=fps,
        ) as writer:
            target_writer = (
                TrimmingFrameWriter(
                    writer, skip_start=lead_in_frames, keep_frames=num_frames
                )
                if has_padding
                else writer
            )
            dub_video_stream(
                runtime["models"],
                frame_source,
                infer_waveform,
                target_writer,
                steps=runtime["steps"],
                audio_cfg=effective_audio_cfg,
                feather=effective_feather,
                seed=seed,
                fps=fps,
                overlap=overlap,
                mode=mode,
                harmonize=harmonize,
                sample_fn=runtime["sample_fn"],
                harmonization_config=harmonization_config,
                composite_mask=composite_mask,
                detail_preserve=detail_preserve,
                deroll=deroll,
            )
            if has_padding and target_writer.written != num_frames:
                raise RuntimeError(
                    f"trimmed stream wrote {target_writer.written} frames, "
                    f"expected {num_frames}"
                )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True,
                        help="Local model folder or Hugging Face repo ID")
    parser.add_argument("--revision")
    parser.add_argument("--video", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--weight-root", type=Path,
        default=Path(os.environ.get("VIDDUB_WEIGHT_ROOT", PROJECT / "weights")),
        help="Directory containing Wan2.1-VACE-1.3B/ and whisper-small/")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--mode", choices=("auto", "clip", "windowed"), default="auto",
        help="auto uses clip mode for 81 frames and windowed mode otherwise")
    parser.add_argument(
        "--overlap", type=int, default=17,
        help="windowed shared frames (paper protocol: 17, giving stride 64)")
    parser.add_argument(
        "--no-color-harmonization", action="store_true",
        help="disable the paper's lower-face Lab correction and source feathering")
    parser.add_argument(
        "--chroma-field-strength", type=float, default=None,
        help="spatial chroma strength for color harmonization in [0, 1] (default: 0.90)")
    parser.add_argument(
        "--luminance-field-strength", type=float, default=None,
        help="spatial luminance strength for color harmonization in [0, 1] (default: 0.35; try 0.60-0.75 on bright/smiling cheeks)")
    parser.add_argument(
        "--composite-mask", choices=("box", "contour", "tight"), default="box",
        help="compositing/harmonization mask shape: 'box' uses the rectangular generation mask (paper default); "
             "'contour' composites within a per-frame lower-face contour; "
             "'tight' hugs inside the nasolabial smile folds while wrapping the chin arc so more of the source cheeks and texture come straight from the source video")
    parser.add_argument(
        "--detail-preserve", type=float, default=0.0,
        help="optional [0, 1] strength for restoring fine source skin micro-texture on non-mouth regions (default: 0.0; try 0.5-0.75 on textured close-ups)")
    parser.add_argument(
        "--lead-in-seconds", type=float, default=0.0,
        help="silence + held-first-frame padding prepended before dubbing and trimmed from the output (seconds)")
    parser.add_argument(
        "--lead-out-seconds", type=float, default=0.0,
        help="silence + held-last-frame padding appended before dubbing and trimmed from the output (seconds)")
    parser.add_argument(
        "--feather", type=int, default=None,
        help="compositing feather width in 512x512 crop pixels (applies to both color harmonization and --no-color-harmonization; defaults: 18 harmonized, 15 unharmonized)")
    parser.add_argument(
        "--audio-cfg", default=None,
        help="Optional audio CFG override: scalar (e.g. '1.6') or comma-separated per-step schedule (e.g. '2.0,1.4')")
    parser.add_argument(
        "--no-deroll", action="store_true",
        help="disable automatic eye-line roll stabilization on tilted talking heads")
    parser.add_argument("--sft-steps", type=int,
                        help="Override SFT sampling steps; default from config")
    parser.add_argument("--sft-audio-cfg", type=float,
                        help="Override SFT audio CFG (e.g., 2.0 for Teacher-48)")
    args = parser.parse_args()
    runtime = load_inference_runtime(
        args.model,
        args.weight_root,
        device=args.device,
        revision=args.revision,
        sft_steps=args.sft_steps,
        sft_audio_cfg=args.sft_audio_cfg,
    )
    infer_file(
        runtime,
        args.video,
        args.audio,
        args.output,
        seed=args.seed,
        mode=args.mode,
        overlap=args.overlap,
        feather=args.feather,
        harmonize=not args.no_color_harmonization,
        chroma_field_strength=args.chroma_field_strength,
        luminance_field_strength=args.luminance_field_strength,
        composite_mask=args.composite_mask,
        detail_preserve=args.detail_preserve,
        lead_in_seconds=args.lead_in_seconds,
        lead_out_seconds=args.lead_out_seconds,
        audio_cfg=args.audio_cfg,
        deroll=not args.no_deroll,
    )
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
