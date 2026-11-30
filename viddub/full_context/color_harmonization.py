"""Color harmonization for source-video lower-face editing."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class HarmonizationConfig:
    feather_px: float = 18.0
    anchor_side_fraction: float = 0.22
    anchor_top_fraction: float = 0.24
    temporal_window: int = 9
    max_lab_delta: tuple[float, float, float] = (18.0, 20.0, 20.0)
    spatial_sigma_px: float = 24.0
    luminance_field_strength: float = 0.35
    chroma_field_strength: float = 0.90
    max_spatial_delta: tuple[float, float, float] = (18.0, 30.0, 30.0)


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise ValueError("editable mask is empty")
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def skin_anchor_mask(mask: np.ndarray, config: HarmonizationConfig) -> np.ndarray:
    """Select cheek and upper-mask anchors while excluding the central mouth."""
    mask = np.asarray(mask, dtype=bool)
    left, top, right, bottom = _bbox(mask)
    width, height = right - left, bottom - top
    side = max(4, round(width * config.anchor_side_fraction))
    upper = max(4, round(height * config.anchor_top_fraction))
    yy, xx = np.ogrid[: mask.shape[0], : mask.shape[1]]
    geometry = (xx < left + side) | (xx >= right - side) | (yy < top + upper)
    interior = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    anchors = mask & geometry & interior
    if anchors.sum() < 64:
        raise ValueError("editable mask has too few skin anchors")
    return anchors


def feather_alpha(mask: np.ndarray, feather_px: float) -> np.ndarray:
    """Return an alpha that is zero outside and ramps inward from every edge."""
    binary = np.asarray(mask, dtype=bool).astype(np.uint8)
    padded = np.pad(binary, 1)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    alpha = np.clip(distance / max(float(feather_px), 1.0), 0.0, 1.0)
    return alpha * alpha * (3.0 - 2.0 * alpha)


def _lowfreq_gaussian_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Fast, accurate Gaussian blur for wide spatial smoothing fields."""
    h, w = arr.shape[:2]
    if sigma >= 12.0 and h >= 128 and w >= 128:
        sh, sw = max(32, h // 4), max(32, w // 4)
        small = cv2.resize(arr, (sw, sh), interpolation=cv2.INTER_AREA)
        blurred = cv2.GaussianBlur(
            small, (0, 0), sigma / 4.0, borderType=cv2.BORDER_REFLECT
        )
        return cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(arr, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def _smooth_deltas(values: np.ndarray, window: int) -> np.ndarray:
    window = max(1, int(window) | 1)
    radius = window // 2
    if radius == 0:
        return values
    padded = np.pad(values, ((radius, radius), (0, 0)), mode="edge")
    return np.stack(
        [np.median(padded[index:index + window], axis=0)
         for index in range(len(values))]
    )


def estimate_lab_deltas(
    generated: np.ndarray,
    source: np.ndarray,
    anchors: np.ndarray,
    config: HarmonizationConfig,
) -> np.ndarray:
    """Estimate temporally stable source-minus-generated Lab offsets.

    ``anchors`` may be a static ``[H, W]`` boolean mask or a per-frame
    ``[T, H, W]`` boolean mask sequence.
    """
    if generated.shape != source.shape or generated.ndim != 4 or generated.shape[-1] != 3:
        raise ValueError("generated and source must be matching [T,H,W,3] RGB arrays")
    anchors = np.asarray(anchors, dtype=bool)
    per_frame = anchors.ndim == 3
    if per_frame:
        if anchors.shape != generated.shape[:3]:
            raise ValueError("per-frame anchors must match [T,H,W] of generated frames")
    elif anchors.shape != generated.shape[1:3]:
        raise ValueError("static anchors must match [H,W] of generated frames")

    raw = np.full((len(generated), 3), np.nan, dtype=np.float32)
    for index, (generated_frame, source_frame) in enumerate(zip(generated, source)):
        frame_anchors = anchors[index] if per_frame else anchors
        if not frame_anchors.any():
            continue
        generated_lab = cv2.cvtColor(
            generated_frame, cv2.COLOR_RGB2LAB).astype(np.float32)
        source_lab = cv2.cvtColor(
            source_frame, cv2.COLOR_RGB2LAB).astype(np.float32)
        valid = frame_anchors & (source_lab[..., 0] > 35) & (source_lab[..., 0] < 235)
        if valid.sum() < 64:
            valid = frame_anchors
        if valid.any():
            raw[index] = np.median(source_lab[valid] - generated_lab[valid], axis=0)

    finite = np.isfinite(raw).all(axis=1)
    if not finite.any():
        raise ValueError("editable mask has too few skin anchors")
    if not finite.all():
        t_idx = np.arange(len(raw), dtype=np.float64)
        v_idx = np.flatnonzero(finite).astype(np.float64)
        for ch in range(3):
            raw[:, ch] = np.interp(t_idx, v_idx, raw[finite, ch]).astype(np.float32)

    deltas = _smooth_deltas(raw, config.temporal_window)
    limits = np.asarray(config.max_lab_delta, dtype=np.float32)
    return np.clip(deltas, -limits, limits)


def harmonize_lower_face(
    generated: np.ndarray,
    source: np.ndarray,
    mask: np.ndarray,
    config: HarmonizationConfig | None = None,
) -> tuple[np.ndarray, dict]:
    """Correct masked-region color and composite it into exact source context.

    ``mask`` may be a static ``[H, W]`` boolean mask or a per-frame
    ``[T, H, W]`` boolean mask sequence (e.g. landmark-tracked lower-face
    contours that preserve raised smiling cheeks from the source video).
    """
    config = config or HarmonizationConfig()
    generated = np.asarray(generated, dtype=np.uint8)
    source = np.asarray(source, dtype=np.uint8)
    mask_bool = np.asarray(mask, dtype=bool)
    per_frame = mask_bool.ndim == 3
    if per_frame:
        if mask_bool.shape != generated.shape[:3]:
            raise ValueError("per-frame mask must match [T,H,W] of generated frames")
        anchors = np.zeros_like(mask_bool, dtype=bool)
        for index in range(len(generated)):
            if mask_bool[index].any():
                try:
                    anchors[index] = skin_anchor_mask(mask_bool[index], config)
                except ValueError:
                    anchors[index] = False
        if not anchors.any():
            raise ValueError("editable mask has too few skin anchors")
        anchor_pixels = int(round(float(anchors.sum(axis=(1, 2)).mean())))
    else:
        if mask_bool.shape != generated.shape[1:3]:
            raise ValueError("static mask must match [H,W] of generated frames")
        anchors = skin_anchor_mask(mask_bool, config)
        alpha_static = feather_alpha(mask_bool, config.feather_px)[..., None].astype(np.float32)
        interior_static = mask_bool & (alpha_static[..., 0] > 0.95)
        if not interior_static.any():
            interior_static = mask_bool
        support_static = ((~mask_bool) | anchors).astype(np.float32)
        support_blur_static = cv2.GaussianBlur(
            support_static,
            (0, 0),
            config.spatial_sigma_px,
            borderType=cv2.BORDER_REFLECT,
        )[..., None]
        anchor_pixels = int(anchors.sum())

    deltas = estimate_lab_deltas(generated, source, anchors, config)
    limits = np.asarray(config.max_spatial_delta, dtype=np.float32)

    output = np.empty_like(generated)
    before = []
    after = []
    for index, (generated_frame, source_frame) in enumerate(
        zip(generated, source)
    ):
        if per_frame:
            frame_mask = mask_bool[index]
            if not frame_mask.any():
                output[index] = source_frame
                continue
            alpha = feather_alpha(frame_mask, config.feather_px)[..., None].astype(np.float32)
            interior = frame_mask & (alpha[..., 0] > 0.95)
            if not interior.any():
                interior = frame_mask
            support_f = ((~frame_mask) | anchors[index]).astype(np.float32)
            support_blur = _lowfreq_gaussian_blur(
                support_f, config.spatial_sigma_px
            )[..., None]
        else:
            alpha = alpha_static
            interior = interior_static
            support_f = support_static
            support_blur = support_blur_static

        generated_lab = cv2.cvtColor(
            generated_frame, cv2.COLOR_RGB2LAB).astype(np.float32)
        source_lab = cv2.cvtColor(
            source_frame, cv2.COLOR_RGB2LAB).astype(np.float32)
        base_lab = generated_lab + deltas[index]
        if per_frame:
            field_num = _lowfreq_gaussian_blur(
                (source_lab - base_lab) * support_f[..., None],
                config.spatial_sigma_px,
            )
        else:
            field_num = cv2.GaussianBlur(
                (source_lab - base_lab) * support_f[..., None],
                (0, 0),
                config.spatial_sigma_px,
                borderType=cv2.BORDER_REFLECT,
            )
        field = np.where(
            support_blur > 1e-4,
            field_num / np.maximum(support_blur, 1e-4),
            0.0,
        )
        field[..., 0] *= config.luminance_field_strength
        field[..., 1:] *= config.chroma_field_strength
        field = np.clip(field, -limits, limits)
        corrected_lab = np.clip(base_lab + field, 0, 255).astype(np.uint8)
        corrected = cv2.cvtColor(
            corrected_lab, cv2.COLOR_LAB2RGB).astype(np.float32)
        composite = (
            source_frame.astype(np.float32) * (1.0 - alpha) + corrected * alpha
        )
        output[index] = np.clip(np.rint(composite), 0, 255).astype(np.uint8)
        before.append(np.mean(np.abs(
            generated_lab[interior][:, 1:] - source_lab[interior][:, 1:]
        )))
        output_lab = cv2.cvtColor(
            output[index], cv2.COLOR_RGB2LAB).astype(np.float32)
        after.append(np.mean(np.abs(
            output_lab[interior][:, 1:] - source_lab[interior][:, 1:]
        )))

    report = {
        "method": "low_frequency_lab_field_source_feather",
        "feather_px": config.feather_px,
        "spatial_sigma_px": config.spatial_sigma_px,
        "luminance_field_strength": config.luminance_field_strength,
        "chroma_field_strength": config.chroma_field_strength,
        "anchor_pixels": anchor_pixels,
        "median_lab_delta": np.median(deltas, axis=0).round(4).tolist(),
        "interior_chroma_mae_before": float(np.mean(before)) if before else 0.0,
        "interior_chroma_mae_after": float(np.mean(after)) if after else 0.0,
    }
    return output, report


def restore_skin_detail(
    composited: np.ndarray,
    source: np.ndarray,
    mask: np.ndarray,
    mouth_exclusion_mask: np.ndarray | None = None,
    strength: float = 0.65,
    feather_px: float = 14.0,
    highpass_sigma_px: float = 3.0,
    macro_sigma_px: float = 9.0,
    similarity_tau: float = 20.0,
    max_delta: float = 12.0,
) -> np.ndarray:
    """Restore fine source skin luminance micro-texture on non-mouth regions.

    Uses float32 high-pass luminance frequency separation gated by:
    1. A smooth inward feather inside ``mask`` so exterior pixels stay exact.
    2. An optional ``mouth_exclusion_mask`` (1.0 on lips/mouth, 0.0 on skin) so
       dubbed lip and teeth articulation is never altered.
    3. A macro-luminance similarity gate so regions where jaw motion shifts the
       chin or shadow boundary do not ghost source structure.
    """
    strength = float(strength)
    if not np.isfinite(strength) or not 0.0 <= strength <= 1.0:
        raise ValueError(f"detail_preserve strength must be in [0, 1]; got {strength}")
    composited = np.asarray(composited, dtype=np.uint8)
    source = np.asarray(source, dtype=np.uint8)
    if composited.shape != source.shape or composited.ndim != 4 or composited.shape[-1] != 3:
        raise ValueError("composited and source must be matching [T,H,W,3] RGB arrays")
    if strength == 0.0:
        return composited

    mask_bool = np.asarray(mask, dtype=bool)
    per_frame_mask = mask_bool.ndim == 3
    if per_frame_mask:
        if mask_bool.shape != composited.shape[:3]:
            raise ValueError("per-frame mask must match [T,H,W] of composited frames")
    elif mask_bool.shape != composited.shape[1:3]:
        raise ValueError("static mask must match [H,W] of composited frames")

    excl_arr = None
    per_frame_excl = False
    if mouth_exclusion_mask is not None:
        excl_arr = np.clip(np.asarray(mouth_exclusion_mask, dtype=np.float32), 0.0, 1.0)
        per_frame_excl = excl_arr.ndim == 3
        if per_frame_excl:
            if excl_arr.shape != composited.shape[:3]:
                raise ValueError("per-frame mouth_exclusion_mask must match [T,H,W]")
        elif excl_arr.shape != composited.shape[1:3]:
            raise ValueError("static mouth_exclusion_mask must match [H,W]")

    alpha_static = None if per_frame_mask else feather_alpha(mask_bool, feather_px).astype(np.float32)
    luma_w = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    inv_tau = 1.0 / max(float(similarity_tau), 1e-3)
    output = composited.copy()

    for index, (comp_frame, src_frame) in enumerate(zip(composited, source)):
        frame_mask = mask_bool[index] if per_frame_mask else mask_bool
        if not frame_mask.any():
            continue
        alpha = (
            feather_alpha(frame_mask, feather_px).astype(np.float32)
            if per_frame_mask
            else alpha_static
        )
        if excl_arr is not None:
            frame_excl = excl_arr[index] if per_frame_excl else excl_arr
            non_mouth = 1.0 - frame_excl
        else:
            non_mouth = 1.0

        src_f = src_frame.astype(np.float32)
        comp_f = comp_frame.astype(np.float32)
        src_y = src_f @ luma_w
        comp_y = comp_f @ luma_w
        src_hf = src_y - cv2.GaussianBlur(
            src_y, (0, 0), highpass_sigma_px, borderType=cv2.BORDER_REFLECT
        )
        comp_hf = comp_y - cv2.GaussianBlur(
            comp_y, (0, 0), highpass_sigma_px, borderType=cv2.BORDER_REFLECT
        )
        src_macro = cv2.GaussianBlur(
            src_y, (0, 0), macro_sigma_px, borderType=cv2.BORDER_REFLECT
        )
        comp_macro = cv2.GaussianBlur(
            comp_y, (0, 0), macro_sigma_px, borderType=cv2.BORDER_REFLECT
        )
        w_sim = np.exp(-(((src_macro - comp_macro) * inv_tau) ** 2))
        weight = (strength * alpha * non_mouth * w_sim).astype(np.float32)
        delta_y = np.clip(src_hf - comp_hf, -max_delta, max_delta) * weight
        output[index] = np.clip(np.rint(comp_f + delta_y[..., None]), 0, 255).astype(np.uint8)
    return output
