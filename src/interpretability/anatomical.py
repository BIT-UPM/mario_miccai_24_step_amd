"""Anatomical sanity check: Retina-vs-Background attention concentration on OCT B-scans."""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage


def _otsu_threshold(values: np.ndarray) -> float:
    """Compute Otsu threshold on 1D uint8/float values in [0, 255]."""
    hist, bin_edges = np.histogram(values, bins=256, range=(0, 256))
    total = hist.sum()
    if total == 0:
        return 20.0
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    w1 = np.cumsum(hist).astype(np.float64)
    w2 = total - w1
    m1 = np.cumsum(hist * centers).astype(np.float64)
    m_total = m1[-1]
    mu1 = m1 / np.maximum(w1, 1e-12)
    mu2 = (m_total - m1) / np.maximum(w2, 1e-12)
    between = w1[:-1] * w2[:-1] * (mu1[:-1] - mu2[:-1]) ** 2
    best_idx = int(np.argmax(between))
    return float(centers[best_idx])


def segment_oct_retina_band(img_gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Segment hyper-reflective retinal tissue band and pure-black padding borders on a 2D OCT B-scan.

    Returns:
        ``(retina_mask, border_mask)`` as boolean arrays matching ``img_gray.shape``.
    """
    arr = np.asarray(img_gray, dtype=np.float32)
    border_mask = arr <= 2.0
    valid = ~border_mask

    if valid.sum() < 100:
        return np.ones(arr.shape, dtype=bool), border_mask

    smooth = ndimage.gaussian_filter(arr, sigma=3.0)
    thresh = max(12.0, _otsu_threshold(smooth[valid]))
    raw_mask = (smooth >= thresh) & valid

    # Morphological closing + hole filling to produce a cohesive retinal band mask
    struct = np.ones((11, 21), dtype=bool)
    closed = ndimage.binary_closing(raw_mask, structure=struct)
    filled = ndimage.binary_fill_holes(closed)

    labeled, n_comp = ndimage.label(filled)
    if n_comp == 0:
        return raw_mask, border_mask

    comp_sizes = ndimage.sum(filled, labeled, range(1, n_comp + 1))
    min_area = 0.02 * arr.size
    keep = [i + 1 for i, sz in enumerate(comp_sizes) if sz >= min_area]
    if not keep:
        keep = [int(np.argmax(comp_sizes)) + 1]
    retina_mask = np.isin(labeled, keep)
    return retina_mask, border_mask


def upsample_heatmap(heatmap_14x14: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Bilinearly upsample a 2D patch heatmap to ``(H, W)``."""
    h, w = target_hw
    pil_map = Image.fromarray(np.asarray(heatmap_14x14, dtype=np.float32), mode="F")
    up = np.asarray(pil_map.resize((w, h), resample=Image.BILINEAR), dtype=np.float32)
    return np.clip(up, 0.0, None)


def compute_retina_attention_metrics(
    img_gray: np.ndarray,
    heatmap_14x14: np.ndarray,
) -> dict[str, float]:
    """Quantify fraction of spatial rollout energy on retinal tissue vs. background/borders."""
    retina_mask, border_mask = segment_oct_retina_band(img_gray)
    up_map = upsample_heatmap(heatmap_14x14, img_gray.shape)
    total_mass = float(up_map.sum())
    retina_area_frac = float(retina_mask.mean())
    border_area_frac = float(border_mask.mean())

    if total_mass <= 1e-12:
        return {
            "retina_attention_share": float("nan"),
            "background_attention_share": float("nan"),
            "border_artifact_share": float("nan"),
            "retina_area_fraction": retina_area_frac,
            "border_area_fraction": border_area_frac,
            "retina_enrichment_ratio": float("nan"),
        }

    norm_map = up_map / total_mass
    retina_share = float(norm_map[retina_mask].sum())
    border_share = float(norm_map[border_mask].sum())
    bg_share = float(1.0 - retina_share)
    enrichment = float(retina_share / max(retina_area_frac, 1e-6))

    return {
        "retina_attention_share": retina_share,
        "background_attention_share": bg_share,
        "border_artifact_share": border_share,
        "retina_area_fraction": retina_area_frac,
        "border_area_fraction": border_area_frac,
        "retina_enrichment_ratio": enrichment,
    }
