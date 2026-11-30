<div align="center">

<img src="assets/viddub-logo.png" alt="VidDub" width="210">

<h3>Replacement-Aware Supervision for Two-Step Video Dubbing</h3>

<p>
  Preserve the recorded person, performance, and scene while transferring
  replacement-speech articulation with a full-context two-step editor.
</p>

<p>
  <a href="https://arxiv.org/abs/2611.03404"><img src="https://img.shields.io/badge/arXiv-2611.03404-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv paper"></a>
  <a href="https://law1223.github.io/viddub-project-page/"><img src="https://img.shields.io/badge/Project-Page-0f766e?style=flat-square" alt="Project page"></a>
  <a href="https://github.com/LAW1223/VidDub"><img src="https://img.shields.io/badge/GitHub-Code-181717?style=flat-square&logo=github" alt="GitHub code"></a>
  <a href="https://huggingface.co/spaces/hugging-apps/viddub-2611"><img src="assets/badge-demo.svg" alt="VidDub community demo"></a>
  <a href="https://github.com/LAW1223/OpenDub"><img src="assets/badge-opendub.svg" alt="OpenDub application"></a>
  <a href="https://github.com/LAW1223/ComfyUI-VidDub"><img src="https://img.shields.io/badge/ComfyUI-Custom%20Node-111827?style=flat-square" alt="ComfyUI-VidDub custom node"></a>
  <a href="https://huggingface.co/AIPeanutman/VidDub"><img src="https://img.shields.io/badge/🤗%20Model-VidDub-ffd21e?style=flat-square" alt="Model weights"></a>
  <a href="https://huggingface.co/AIPeanutman/VidDub-SFT"><img src="https://img.shields.io/badge/🤗%20Teacher-VidDub--SFT-ffd21e?style=flat-square" alt="Teacher model weights"></a>
  <a href="https://huggingface.co/datasets/AIPeanutman/VidDub-Training-Data"><img src="https://img.shields.io/badge/🤗%20Data-Source%20Videos-ffd21e?style=flat-square" alt="VidDub training source data"></a>
  <a href="https://huggingface.co/datasets/AIPeanutman/VidDub-Training-Clips"><img src="https://img.shields.io/badge/🤗%20Data-Training%20Clips-ffd21e?style=flat-square" alt="VidDub processed training clips"></a>
  <a href="https://huggingface.co/datasets/AIPeanutman/VidDub-Bench"><img src="https://img.shields.io/badge/🤗%20Benchmark-VidDub--Bench-ffd21e?style=flat-square" alt="VidDub-Bench"></a>
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.7-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.7">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Individual%20%26%20Research-7C3AED?style=flat-square" alt="License"></a>
</p>

<p>
  <a href="#quick-start">Quick Start</a> ·
  <a href="#opendub-application">Application</a> ·
  <a href="#comfyui-integration">ComfyUI</a> ·
  <a href="#how-it-works">Method</a> ·
  <a href="#model-release">Model</a> ·
  <a href="#training-data">Data</a> ·
  <a href="#training-and-reproduction">Training</a> ·
  <a href="docs/ARCHITECTURE.md">Architecture</a> ·
  <a href="docs/BENCHMARK.md">Benchmark</a> ·
  <a href="docs/EVALUATION.md">Evaluation</a> ·
  <a href="AGENTS.md">AI / Contributor Guide</a> ·
  <a href="docs/RELEASE_VALIDATION.md">Validation</a>
</p>

</div>

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="VidDub phone-aligned lip shapes, multilingual synchronization, and diffusion-editor throughput">
</p>
<p align="center"><sub>Phone-aligned lip shapes under replacement speech, multilingual Sync-C across 15 language groups, and end-to-end diffusion-editor throughput on one H20.</sub></p>

## Overview

> Source appearance should remain evidence—not become a conflicting target
> after the speech has been replaced.

VidDub is an audio-driven video-dubbing system designed for **replacement
speech**, rather than only same-audio reconstruction. The recorded mouth is a
consistent target when the audio is unchanged, but conflicts with the desired
articulation after speech replacement. VidDub masks source-mouth reconstruction
under unpaired audio while preserving the unmasked face and background, then
distills the resulting full-context teacher into a two-step student.

### Highlights

- **Efficient full-context generation:** two denoising steps with one
  audio-conditioned inference branch per step.
- **Replacement-aware supervision:** removes conflicting source-mouth reconstruction while
  retaining identity, pose, lighting, and background evidence.
- **Long-form inference:** overlapping 81-frame windows with a 64-frame
  stride and 17-frame overlap.
- **Reproducible benchmark:** 256 synthetic source clips with frozen same- and
  cross-audio assignments, per-item seeds, integrity receipts, and a batch
  runner.
- **Release tooling:** public preprocessing, training, inference, validation,
  and release-audit code. Dataset and benchmark media are separate artifacts
  subject to their own rights and redistribution review.

## How it works

1. **Replacement-aware full-context learning** retains full reconstruction for
   paired audio, but masks source-mouth reconstruction under replacement audio.
2. **Matched trajectory regression** transfers guided same- and cross-audio
   teacher trajectories into a two-step student.
3. **Distribution matching distillation** recovers visual quality after step
   compression while preserving non-mouth source content.
4. **Overlapping-window inference** applies the full-context model to long
   videos and blends overlapping predictions.

Masked source and reference inputs preserve appearance, frame-local audio
controls articulation, and bidirectional temporal attention jointly models each
complete window. Auxiliary score networks are removed at inference.

Evaluation results, benchmark protocols, and video comparisons are available
on the [project page](https://law1223.github.io/viddub-project-page/).
The frozen inputs and pairings are released as
[VidDub-Bench](https://huggingface.co/datasets/AIPeanutman/VidDub-Bench).

## News

- **2026-11-18:** Replacement-aware full-context teacher checkpoint released on
  [Hugging Face](https://huggingface.co/AIPeanutman/VidDub-SFT) (`r2a EMA@200`).
- **2026-11-10:** [ComfyUI-VidDub](https://github.com/LAW1223/ComfyUI-VidDub),
  the official ComfyUI custom node, released and validated end to end on
  an NVIDIA H20 with the public two-step model.
- **2026-11-10:** The full paper-selected synthetic training release is public:
  45,221 [source videos](https://huggingface.co/datasets/AIPeanutman/VidDub-Training-Data)
  and 85,435 [model-ready clips](https://huggingface.co/datasets/AIPeanutman/VidDub-Training-Clips).
- **2026-11-06:** A [VidDub community demo](https://huggingface.co/spaces/hugging-apps/viddub-2611)
  is live on Hugging Face Spaces. Thanks to **Apolinario, from the open-source
  team at Hugging Face**, for creating and hosting it.
- **2026-11-06:** [OpenDub](https://github.com/LAW1223/OpenDub), a browser-based
  end-to-end video translation and dubbing workbench, released.
- **2026-11-03:** Training code released.
- **2026-11-03:** Model weights released on [Hugging Face](https://huggingface.co/AIPeanutman/VidDub).
- **2026-11-02:** Paper released on [arXiv](https://arxiv.org/abs/2611.03404).

## Quick start

Requirements: Linux (or native Windows 10/11 / WSL2, community-tested on an RTX
A4500 20 GB with PyTorch 2.7.1+cu126), Python 3.10+, FFmpeg, an NVIDIA CUDA
GPU (16–20 GB+ VRAM for inference; `umt5-xxl` is released immediately after
encoding the empty prompt once), and `flash-attn` is optional (PyTorch
attention fallback works).

### 1. Install

```bash
git clone https://github.com/LAW1223/VidDub.git
cd VidDub
pip install -r requirements.txt
```

On headless Linux servers (missing `libGL.so.1`) or Windows environments where
`mediapipe` pulls in `opencv-contrib-python` alongside
`opencv-contrib-python-headless`, replace the GUI-enabled wheel:

```bash
pip uninstall -y opencv-contrib-python opencv-python
pip install --force-reinstall --no-deps \
  opencv-contrib-python-headless==4.11.0.86
```

### 2. Download model weights

The VidDub model package contains the trained DiT, VACE, and audio adapter.
Wan/VACE base assets and Whisper are downloaded separately:

```bash
mkdir -p weights
huggingface-cli download Wan-AI/Wan2.1-VACE-1.3B \
  --local-dir weights/Wan2.1-VACE-1.3B
huggingface-cli download openai/whisper-small \
  --local-dir weights/whisper-small
huggingface-cli download AIPeanutman/VidDub \
  --local-dir weights/VidDub
```

### 3. Dub a video

```bash
python scripts/infer.py \
  --model weights/VidDub \
  --weight-root weights \
  --video input.mp4 \
  --audio replacement.wav \
  --output output.mp4
```

`--mode auto` is the default and exposes two inference paths:

- **Clip:** an exactly 81-frame input makes one full-context model call
  (`--mode clip` can enforce this contract).
- **Windowed:** longer inputs use overlapping full-context 81-frame windows
  with 64-frame stride, 17-frame overlap,
  per-window seeds, linear overlap blending, and lower-face color
  harmonization (`--mode windowed`).

For example, the explicit long-video form is:

```bash
python scripts/infer.py \
  --model weights/VidDub \
  --weight-root weights \
  --video long_input.mp4 \
  --audio replacement.wav \
  --output long_output.mp4 \
  --mode windowed
```

The source should contain a single detectable, mostly front-facing face and be at
least 81 frames long (in multi-person scenes, the largest face per frame is
selected). Audio is resampled to 16 kHz. The output keeps the source
frame rate and resolution, and long videos (>162 frames) stream sequentially
through FFmpeg instead of buffering the full video in RAM. The reported Long-20 setting uses 25 FPS inputs;
other frame rates retain their native frame timing and are not the exact
Long-20 benchmark protocol. Color harmonization is enabled by default and can be tuned with
`--chroma-field-strength` (0.0–1.0, default 0.90),
`--luminance-field-strength` (0.0–1.0, default 0.35), and `--feather` (in
512×512 crop pixels, default 18 harmonized / 15 unharmonized), or disabled for
ablation with `--no-color-harmonization`. On smiling or high-contrast cheek
footage where a rectangular paste-back seam or smoothed cheeks are visible,
`--composite-mask contour` or `--composite-mask tight` keeps the model's
rectangular generation mask intact while harmonizing and compositing strictly
within a per-frame lower-face contour (`tight` hugs inside the nasolabial smile
folds while wrapping the chin arc so more of the source cheeks and skin texture
stay untouched). You can also add `--detail-preserve` (`0.0`–`1.0`, default
`0.0`; try `0.5`–`0.75`) to restore fine source skin micro-texture on non-mouth
skin (e.g. `--composite-mask tight --feather 18 --luminance-field-strength 0.65
--detail-preserve 0.65`). If the opening or closing frames show
a brief transition blur, `--lead-in-seconds` and `--lead-out-seconds` (e.g.
`0.5`) prepend/append silence with held edge frames during inference and trim
them back out so the final video keeps the original length and audio sync.

The released full-context model fixes inference to two denoising steps.
Incompatible architecture overrides are rejected.

## OpenDub application

[OpenDub](https://github.com/LAW1223/OpenDub) is a separate, browser-based
workbench for end-to-end video translation and dubbing. It provides ASR,
translation, TTS, timeline editing, media composition, and a pluggable lip-sync
provider boundary for local, operator-controlled workflows.

OpenDub does not redistribute or currently wrap the released VidDub
full-context inference stack; use VidDub's CLI above for the public two-step
model. OpenDub's application code is Apache-2.0, but that license would not
replace the [VidDub license](LICENSE) for a future or custom VidDub adapter.
In particular, exposing VidDub inference to third parties through a hosted
service, website, API, bot, or managed deployment requires separate written
permission.

## ComfyUI integration

[ComfyUI-VidDub](https://github.com/LAW1223/ComfyUI-VidDub) is the official
custom node for connecting ComfyUI's native `VIDEO` and `AUDIO` types to the
released VidDub inference stack. It keeps VidDub in a separate Python
environment so its PyTorch and Wan dependencies do not replace ComfyUI's.

The full path has been validated on an NVIDIA H20 with current ComfyUI and the
public `FULL2_DMD_R4@100` release: an 81-frame 1920×1080 source produced an
81-frame dubbed MP4 and a native ComfyUI `VIDEO` output. Linux and WSL2 are
supported; native Windows 10 (Python 3.11, PyTorch 2.7.1+cu126, RTX A4500
20 GB) has also been community-validated.

## Model release

The recommended artifact is `viddub-full2-dmd-r4-step100`, the paper-selected
full-context two-step checkpoint:

```text
r2a EMA@200
  -> FULL2_ODE_R3@400
  -> FULL2_DMD_R4@100
```

Checkpoint components are released atomically: never mix DiT, VACE, and adapter
files from different stages or steps. The Wan backbone is 1.3B parameters, the
adapted DiT/VACE/audio-adapter components contain 2.441B parameters, and the
complete benchmarked inference stack contains 2.81B parameters.

For research and distillation experiments, the replacement-aware full-context
teacher checkpoint (`r2a EMA@200`) is also available at
[AIPeanutman/VidDub-SFT](https://huggingface.co/AIPeanutman/VidDub-SFT):

```bash
python scripts/infer.py \
  --model AIPeanutman/VidDub-SFT \
  --weight-root weights \
  --video input.mp4 \
  --audio replacement.wav \
  --output teacher_output.mp4 \
  --sft-steps 48 \
  --sft-audio-cfg 2.0
```

## Benchmark

Download and validate the frozen VidDub-Bench package:

```bash
huggingface-cli download AIPeanutman/VidDub-Bench \
  --repo-type dataset \
  --local-dir data/VidDub-Bench

python scripts/validate_benchmark.py --root data/VidDub-Bench
```

Run the released model over all fixed same- and cross-audio conditions without
reloading the model between clips:

```bash
python scripts/run_benchmark.py \
  --benchmark data/VidDub-Bench \
  --model weights/VidDub \
  --weight-root weights \
  --output outputs/VidDub-Bench \
  --condition both
```

See [docs/BENCHMARK.md](docs/BENCHMARK.md) for the manifest schema, smoke tests,
resumable/partitioned execution, reporting protocol, and license.

## Training data

The frozen paper-selected synthetic training set is available in two forms:

- [VidDub-Training-Data](https://huggingface.co/datasets/AIPeanutman/VidDub-Training-Data):
  45,221 original-resolution 1344×768 source videos plus the authoritative
  85,435-window selection and preprocessing metadata (approximately 227 GB);
- [VidDub-Training-Clips](https://huggingface.co/datasets/AIPeanutman/VidDub-Training-Clips):
  all 85,435 selected 81-frame 512×512 clips with aligned audio, lower-face
  masks, and reference frames, packaged in 86 checksummed ZIP shards
  (approximately 100.3 GB).

Both packages contain synthetic identities, are disjoint from VidDub-Bench,
and are released under CC BY-NC 4.0. Model-specific latent caches are not
included. See [data/README.md](data/README.md) for the processing contract.

## Repository layout

```text
viddub/                    all model and training source code
  foundation/                reduced Wan2.1-VACE backend
  full_context/              full-context teacher training and inference
  causal/                    experimental causal ablations retained for research
    training/                causal AR, ODE, fake-score, and DMD objectives
data/                        preprocessing package and dataset contract
configs/                     published full-context and causal recipes
scripts/                     primary inference and release utilities
examples/                    release inference and explicitly labeled ablation examples
docs/                        architecture, training, evaluation, and release notes
dependencies/                upstream revisions, notices, and licenses
weights/                     public manifest; binary weights are external
```

## Environment configuration

Base model, data, and auxiliary assets are not vendored in Git. The default
layout uses `weights/` and `data/`; custom locations can be configured with:

```bash
export VIDDUB_WEIGHT_ROOT=/path/to/weights
export VIDDUB_LATENTSYNC_ROOT=/path/to/LatentSync
export VIDDUB_DATA_ROOT=/path/to/viddub-data
```

LatentSync/SyncNet checkpoints are required for preprocessing, training, and
paper metrics, but not all are needed for basic inference. See
`weights/README.md` for the expected files and environment variables.

## Training and reproduction

Detailed release recipes, exact selected checkpoints, resume rules, and
verification commands are in [docs/TRAINING.md](docs/TRAINING.md).

### Data preparation

Only use videos for which you can legally process and redistribute the intended
release fields. Start with a JSONL file described in `data/README.md`:

```bash
python -m data.s00_build_manifest --input /path/to/source.jsonl
python -m data.s01_analyze --shard 0 --num_shards 1
python -m data.s02_make_clips --shard 0 --num_shards 1
python -m data.s03_cache_latents --shard 0 --num_shards 1
```

The result is a 24 fps, 81-frame, 512x512 clip dataset with aligned 16 kHz
audio, a lower-face mask, a reference image, and cached model latents.

### Full-context teacher

Run from the repository root. A minimal two-stage example:

```bash
accelerate launch -m viddub.full_context.train \
  --output outputs/s1 \
  --stage s1 --num_frames 49 --max_steps 3000

accelerate launch -m viddub.full_context.train \
  --output outputs/s2 \
  --stage s2 --num_frames 81 --max_steps 6000 \
  --init_adapter outputs/s1/adapter_step003000.safetensors \
  --lr 5e-5 --lr_base 1e-5
```

The full research trainer exposes S3-style SyncNet/counterfactual/LPIPS/ART,
LoRA and EMA flags through `python -m viddub.full_context.train --help`.

### Full-context two-step student

The released recipe follows the paper's three model stages:

1. Train the replacement-aware full-context teacher with
   `viddub.full_context.train`.
2. Regress the two-step student on matched guided teacher trajectories.
3. Refine the two-step student with distribution matching distillation.

The legacy `viddub.causal` package is retained only for the full-context versus
causal ablation and is not the default VidDub release path.

## Evaluation and release checks

The release implementation is checked against the research implementation with
matched configurations, checkpoint-component hashes, and deterministic
full-context inference from the selected checkpoint.

These checks establish implementation and checkpoint parity; they are not an
independent reproduction of the full training run. See
[docs/RELEASE_VALIDATION.md](docs/RELEASE_VALIDATION.md) for the scope and
tolerances.

```bash
python -m pytest tests/test_release_contract.py -q
python scripts/audit_release.py --root .
```

## Scope and limitations

- Two denoising steps reduce sampling cost, but the public full-video
  implementation is offline and windowed. The reported 11.3 FPS is
  prepared-input throughput on one H20.
- The primary operating regime assumes one detectable, mostly front-facing
  face. Extreme pose, occlusion, multiple faces, severe source artifacts, and
  clips shorter than 81 frames can fail.
- Automatic synchronization and perceptual metrics do not establish human
  preference by themselves.

## Responsible use

Use VidDub only with media and identities for which you have permission.
Do not use it for impersonation, fraud, harassment, non-consensual content, or
deceptive political or media manipulation. Disclose edited media and preserve
provenance or watermarking where appropriate.

## Contact

For questions about VidDub, contact Yexin Liu at
[yliu292@connect.ust.hk](mailto:yliu292@connect.ust.hk).

## Citation

If you find VidDub useful, please cite:

```bibtex
@article{liu2026viddub,
  title   = {VidDub: Replacement-Aware Supervision for Two-Step Video Dubbing},
  author  = {Liu, Yexin and Lin, Yunlong and Wang, Zehan and He, Guangxin and
             Xu, Xinli and Zha, Jiajun and Liu, Yaofu and Wang, Yueze and
             Ping, Bowen and Li, Yuanming and Wang, Amie and Ghanem, Bernard and
             Li, Bing and Yang, Harry},
  journal = {arXiv preprint arXiv:2611.03404},
  year    = {2026}
}
```

## License and acknowledgements

VidDub project code and released model components are available under the
[VidDub Individual Commercial and Research License](LICENSE). Individuals
may use VidDub personally or commercially, including monetizing completed
outputs and project-based creative work. Non-commercial academic research is
also permitted. Use on behalf of a company and providing VidDub through
SaaS, hosted inference, an API, web application, bot, platform integration, or
other managed/remote service require separate written permission. This is a
source-available license, not an open-source license.

The reduced `viddub/foundation/` backend is derived from the pinned Wan/VACE
upstream revision recorded under `dependencies/`; the adapted
causal-consistency code carries its own notice. Those identified third-party
components remain under Apache-2.0, whose text is retained at
`dependencies/licenses/Apache-2.0.txt`.

This project builds on Wan2.1-VACE, Whisper, LatentSync/SyncNet, and related
open research listed in the paper. Base models, auxiliary checkpoints, dataset
media, and release weights are separate artifacts whose licenses and usage
terms apply independently.
