from __future__ import annotations

import base64
import io
import math
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, Optional, List

import cv2
import numpy as np
from PIL import Image
import tifffile

try:
    import rasterio  # optional; used only for GeoTIFF metadata
except Exception:  # pragma: no cover
    rasterio = None

MAX_WORKING_DIM = 1600


LAND_COVER_COLORS = {
    "Water": (42, 126, 214),
    "Vegetation": (49, 151, 79),
    "Built-up": (187, 187, 187),
    "Bare land": (198, 145, 73),
    "Snow / Cloud": (236, 244, 248),
    "Shadow / Other": (69, 76, 88),
}


@dataclass
class LoadedImage:
    rgb: np.ndarray
    metadata: dict
    original_shape: tuple
    raw_band_count: int


def _percentile_norm(channel: np.ndarray) -> np.ndarray:
    x = channel.astype(np.float32)
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        return np.zeros(channel.shape, dtype=np.uint8)
    lo, hi = np.percentile(finite, (2, 98))
    if hi <= lo:
        lo, hi = float(np.min(finite)), float(np.max(finite))
    if hi <= lo:
        return np.zeros(channel.shape, dtype=np.uint8)
    x = (x - lo) * (255.0 / (hi - lo))
    return np.clip(x, 0, 255).astype(np.uint8)


def _to_rgb8(arr: np.ndarray) -> Tuple[np.ndarray, int]:
    arr = np.asarray(arr)
    arr = np.squeeze(arr)

    # If TIFF is [bands, height, width], convert to [height, width, bands].
    if arr.ndim == 3 and arr.shape[0] <= 32 and arr.shape[1] > 64 and arr.shape[2] > 64:
        arr = np.moveaxis(arr, 0, -1)

    if arr.ndim == 2:
        g = _percentile_norm(arr)
        return np.dstack([g, g, g]), 1

    if arr.ndim != 3:
        # For stacks/pages, use the first image-like plane.
        while arr.ndim > 3:
            arr = arr[0]
        if arr.ndim == 2:
            g = _percentile_norm(arr)
            return np.dstack([g, g, g]), 1

    bands = arr.shape[2]
    if bands == 1:
        g = _percentile_norm(arr[..., 0])
        return np.dstack([g, g, g]), 1

    if bands >= 3:
        chans = [_percentile_norm(arr[..., i]) for i in range(3)]
        return np.dstack(chans), bands

    # Two channels: replicate second channel for a stable RGB preview.
    c0 = _percentile_norm(arr[..., 0])
    c1 = _percentile_norm(arr[..., 1])
    return np.dstack([c0, c1, c1]), bands


def _resize_working(rgb: np.ndarray, max_dim: int = MAX_WORKING_DIM) -> Tuple[np.ndarray, float]:
    h, w = rgb.shape[:2]
    scale = min(1.0, max_dim / float(max(h, w)))
    if scale < 1.0:
        out = cv2.resize(rgb, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
        return out, scale
    return rgb, 1.0


def load_image(path: str | Path) -> LoadedImage:
    path = Path(path)
    suffix = path.suffix.lower()
    metadata = {
        "filename": path.name,
        "format": suffix.replace(".", "").upper(),
        "geotiff": False,
        "crs": None,
        "bounds": None,
    }

    if suffix in {".tif", ".tiff"}:
        arr = tifffile.imread(str(path))
        raw_shape = tuple(arr.shape)
        raw_dtype = str(arr.dtype)
        raw_min = float(np.nanmin(arr)) if arr.size else 0
        raw_max = float(np.nanmax(arr)) if arr.size else 0
        rgb, raw_band_count = _to_rgb8(arr)

        if rasterio is not None:
            try:
                with rasterio.open(str(path)) as src:
                    metadata["geotiff"] = bool(src.crs)
                    metadata["crs"] = str(src.crs) if src.crs else None
                    if src.bounds:
                        metadata["bounds"] = [round(float(v), 6) for v in src.bounds]
                    metadata["rasterio_band_count"] = int(src.count)
            except Exception:
                pass
    else:
        data = np.fromfile(str(path), dtype=np.uint8)
        arr = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise ValueError("Unsupported or unreadable image file.")
        raw_shape = tuple(arr.shape)
        raw_dtype = str(arr.dtype)
        raw_min = float(np.min(arr)) if arr.size else 0
        raw_max = float(np.max(arr)) if arr.size else 0
        if arr.ndim == 2:
            rgb = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
            raw_band_count = 1
        elif arr.shape[2] == 4:
            rgb = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGB)
            raw_band_count = 4
        else:
            rgb = cv2.cvtColor(arr[..., :3], cv2.COLOR_BGR2RGB)
            raw_band_count = arr.shape[2]
        if rgb.dtype != np.uint8:
            rgb, _ = _to_rgb8(rgb)

    working, scale = _resize_working(rgb)
    h, w = working.shape[:2]
    metadata.update({
        "original_shape": list(raw_shape),
        "working_shape": [h, w, 3],
        "original_dtype": raw_dtype,
        "raw_min": round(raw_min, 4),
        "raw_max": round(raw_max, 4),
        "raw_band_count": int(raw_band_count),
        "working_scale": round(scale, 5),
        "channels": 3,
        "width": int(w),
        "height": int(h),
        "pixel_count": int(w * h),
    })
    if suffix in {".tif", ".tiff"} and raw_band_count > 3:
        metadata["multiband_note"] = (
            "Multiband TIFF detected. The web preview uses the first three bands after robust 2–98% normalization. "
            "For spectral indices such as NDVI/NDWI, configure sensor-specific band mapping in a later extension."
        )
    return LoadedImage(rgb=working, metadata=metadata, original_shape=raw_shape, raw_band_count=raw_band_count)


def rgb_to_data_url(rgb: np.ndarray, quality: int = 90) -> str:
    arr = np.asarray(rgb)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ValueError("Could not encode preview image.")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def gray_to_data_url(gray: np.ndarray) -> str:
    g = np.clip(gray, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", g)
    if not ok:
        raise ValueError("Could not encode grayscale preview.")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    return np.dstack([mask, mask, mask]).astype(np.uint8)


def stage_color(rgb: np.ndarray) -> dict:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    # Component visualization: H,S,V mapped into RGB slots for visual inspection.
    hsv_vis = np.dstack([
        np.clip(hsv[..., 0].astype(np.float32) * (255.0 / 179.0), 0, 255).astype(np.uint8),
        hsv[..., 1],
        hsv[..., 2],
    ])
    return {
        "outputs": {
            "RGB": rgb,
            "Grayscale": gray,
            "HSV component view": hsv_vis,
        },
        "selected": rgb,
        "metrics": {
            "gray_min": int(gray.min()),
            "gray_max": int(gray.max()),
            "gray_mean": round(float(gray.mean()), 2),
        },
        "note": "RGB is retained for downstream processing; grayscale and HSV are shown for analysis.",
    }


def _gamma(rgb: np.ndarray, gamma: float) -> np.ndarray:
    gamma = max(0.05, float(gamma))
    lut = np.array([((i / 255.0) ** gamma) * 255 for i in np.arange(256)]).astype("uint8")
    return cv2.LUT(rgb, lut)


def _contrast_stretch(rgb: np.ndarray) -> np.ndarray:
    out = np.empty_like(rgb)
    for c in range(3):
        ch = rgb[..., c].astype(np.float32)
        lo, hi = np.percentile(ch, [2, 98])
        if hi <= lo:
            out[..., c] = ch.astype(np.uint8)
        else:
            out[..., c] = np.clip((ch - lo) * (255.0 / (hi - lo)), 0, 255)
    return out.astype(np.uint8)


def _hist_equalize_color(rgb: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    ycrcb[..., 0] = cv2.equalizeHist(ycrcb[..., 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)


def stage_enhancement(rgb: np.ndarray, gamma: float = 0.8) -> dict:
    negative = 255 - rgb
    gamma_img = _gamma(rgb, gamma)
    stretch = _contrast_stretch(rgb)
    hist_eq = _hist_equalize_color(rgb)
    gray0 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray_eq = cv2.cvtColor(hist_eq, cv2.COLOR_RGB2GRAY)
    return {
        "outputs": {
            "Original": rgb,
            "Negative": negative,
            f"Gamma (γ={gamma:.2f})": gamma_img,
            "Contrast Stretch": stretch,
            "Histogram Equalized": hist_eq,
        },
        "selected": hist_eq,
        "metrics": {
            "contrast_before_std": round(float(gray0.std()), 2),
            "contrast_after_std": round(float(gray_eq.std()), 2),
        },
        "note": "Histogram equalization on luminance is selected as the default enhanced image; parameters can be changed from the interface.",
    }


def _impulse_noise_score(gray: np.ndarray) -> float:
    extreme = np.logical_or(gray < 5, gray > 250)
    return float(extreme.mean())


def stage_smoothing(rgb: np.ndarray, kernel: int = 3) -> dict:
    k = int(kernel)
    if k not in {3, 5, 7}:
        k = 3
    mean = cv2.blur(rgb, (k, k))
    gauss = cv2.GaussianBlur(rgb, (k, k), 0)
    median = cv2.medianBlur(rgb, k)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    impulse = _impulse_noise_score(gray)
    selected_name = "Median" if impulse > 0.035 else "Gaussian"
    selected = median if selected_name == "Median" else gauss
    return {
        "outputs": {
            "Input": rgb,
            f"Mean {k}×{k}": mean,
            f"Gaussian {k}×{k}": gauss,
            f"Median {k}×{k}": median,
        },
        "selected": selected,
        "metrics": {
            "impulse_noise_score": round(impulse, 4),
            "auto_selected": selected_name,
        },
        "note": f"{selected_name} filtering is selected automatically from a simple impulse-noise estimate.",
    }


def stage_sharpening(rgb: np.ndarray, high_boost_a: float = 1.5) -> dict:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    lap_abs = cv2.convertScaleAbs(lap)
    lap_sharp = cv2.addWeighted(rgb, 1.0, cv2.cvtColor(lap_abs, cv2.COLOR_GRAY2RGB), 0.55, 0)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)
    grad = cv2.normalize(grad, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    sobel_sharp = cv2.addWeighted(rgb, 1.0, cv2.cvtColor(grad, cv2.COLOR_GRAY2RGB), 0.35, 0)

    blur = cv2.GaussianBlur(rgb, (5, 5), 0)
    mask = cv2.subtract(rgb, blur)
    high = cv2.addWeighted(rgb, float(high_boost_a), blur, -(float(high_boost_a) - 1.0), 0)
    high = np.clip(high, 0, 255).astype(np.uint8)

    return {
        "outputs": {
            "Input": rgb,
            "Sobel Gradient": grad,
            "Gradient Sharpened": sobel_sharp,
            "Laplacian Sharpened": lap_sharp,
            f"High-Boost A={high_boost_a:.2f}": high,
        },
        "selected": high,
        "metrics": {
            "edge_mean": round(float(grad.mean()), 2),
            "edge_max": int(grad.max()),
        },
        "note": "High-boost is used as the default sharpened image while Sobel and Laplacian outputs remain visible for comparison.",
    }


def _largest_component(mask: np.ndarray) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    if n <= 1:
        return mask
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == idx, 255, 0).astype(np.uint8)


def stage_segmentation(rgb: np.ndarray) -> dict:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    sobel = cv2.magnitude(gx, gy)
    sobel = cv2.normalize(sobel, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    lap = cv2.convertScaleAbs(lap)
    otsu_t, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 31, 4)
    fg = float((otsu > 0).mean())
    selected_name = "Otsu"
    selected = otsu
    if fg < 0.03 or fg > 0.97:
        selected_name = "Adaptive"
        selected = adaptive
    return {
        "outputs": {
            "Input": rgb,
            "Sobel Edges": sobel,
            "Laplacian Edges": lap,
            f"Otsu Binary (T={otsu_t:.0f})": otsu,
            "Adaptive Threshold": adaptive,
        },
        "selected": selected,
        "metrics": {
            "otsu_threshold": round(float(otsu_t), 2),
            "otsu_foreground_percent": round(fg * 100, 2),
            "auto_selected": selected_name,
        },
        "note": f"{selected_name} thresholding is selected for the next step; edge maps remain available for boundary analysis.",
    }


def region_growing(gray: np.ndarray, seed: Tuple[int, int], threshold: float = 18.0,
                   connectivity: int = 8, max_pixels: int = 2_000_000) -> np.ndarray:
    h, w = gray.shape
    sx, sy = int(seed[0]), int(seed[1])
    sx = min(max(sx, 0), w - 1)
    sy = min(max(sy, 0), h - 1)

    # Downsample only for extremely large masks, then scale back.
    if h * w > max_pixels:
        scale = math.sqrt(max_pixels / float(h * w))
        small = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        smask = region_growing(small, (int(sx * scale), int(sy * scale)), threshold, connectivity, max_pixels)
        return cv2.resize(smask, (w, h), interpolation=cv2.INTER_NEAREST)

    mask = np.zeros((h, w), np.uint8)
    visited = np.zeros((h, w), np.uint8)
    q = deque([(sy, sx)])
    region_sum = float(gray[sy, sx])
    region_count = 1
    mask[sy, sx] = 255
    visited[sy, sx] = 1

    neigh4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    neigh8 = neigh4 + [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    neigh = neigh8 if connectivity == 8 else neigh4

    while q:
        y, x = q.popleft()
        mean = region_sum / region_count
        for dy, dx in neigh:
            ny, nx = y + dy, x + dx
            if ny < 0 or nx < 0 or ny >= h or nx >= w or visited[ny, nx]:
                continue
            visited[ny, nx] = 1
            val = float(gray[ny, nx])
            if abs(val - mean) <= threshold:
                mask[ny, nx] = 255
                q.append((ny, nx))
                region_sum += val
                region_count += 1
    return mask


def _auto_seed_from_mask(mask: np.ndarray) -> Tuple[int, int]:
    n, labels, stats, cents = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    if n <= 1:
        h, w = mask.shape
        return w // 2, h // 2
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    cx, cy = cents[idx]
    return int(round(cx)), int(round(cy))


def split_merge(gray: np.ndarray, std_threshold: float = 14.0, min_size: int = 24,
                merge_threshold: float = 12.0) -> np.ndarray:
    h, w = gray.shape
    labels = np.full((h, w), -1, dtype=np.int32)
    means: List[float] = []

    def split(x0: int, y0: int, x1: int, y1: int):
        region = gray[y0:y1, x0:x1]
        if region.size == 0:
            return
        if (x1 - x0) <= min_size or (y1 - y0) <= min_size or float(region.std()) <= std_threshold:
            idx = len(means)
            means.append(float(region.mean()))
            labels[y0:y1, x0:x1] = idx
            return
        xm = (x0 + x1) // 2
        ym = (y0 + y1) // 2
        split(x0, y0, xm, ym)
        split(xm, y0, x1, ym)
        split(x0, ym, xm, y1)
        split(xm, ym, x1, y1)

    split(0, 0, w, h)
    n = len(means)
    parent = np.arange(n, dtype=np.int32)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Examine horizontal and vertical region boundaries and merge similar neighbours.
    right_a = labels[:, :-1]
    right_b = labels[:, 1:]
    down_a = labels[:-1, :]
    down_b = labels[1:, :]
    for a, b in np.unique(np.stack([right_a[right_a != right_b], right_b[right_a != right_b]], axis=1), axis=0) if np.any(right_a != right_b) else []:
        if abs(means[int(a)] - means[int(b)]) <= merge_threshold:
            union(int(a), int(b))
    for a, b in np.unique(np.stack([down_a[down_a != down_b], down_b[down_a != down_b]], axis=1), axis=0) if np.any(down_a != down_b) else []:
        if abs(means[int(a)] - means[int(b)]) <= merge_threshold:
            union(int(a), int(b))

    root_vals = {}
    for idx in range(n):
        root = find(idx)
        root_vals.setdefault(root, []).append(means[idx])
    root_mean = {r: float(np.mean(v)) for r, v in root_vals.items()}

    out = np.zeros_like(gray)
    for idx in range(n):
        out[labels == idx] = int(round(root_mean[find(idx)]))
    return out


def stage_region_processing(rgb: np.ndarray, binary_mask: np.ndarray,
                            seed: Optional[Tuple[int, int]] = None,
                            threshold: float = 18.0, connectivity: int = 8) -> dict:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if seed is None:
        seed = _auto_seed_from_mask(binary_mask)
    rg = region_growing(gray, seed, threshold, connectivity)
    overlay = rgb.copy()
    tint = np.zeros_like(rgb)
    tint[..., 1] = 220
    overlay = np.where((rg > 0)[..., None], (0.55 * overlay + 0.45 * tint).astype(np.uint8), overlay)
    cv2.circle(overlay, seed, max(3, min(rgb.shape[:2]) // 150), (255, 70, 70), -1)
    sm = split_merge(gray)
    return {
        "outputs": {
            "Region Growing Mask": rg,
            "Region Growing Overlay": overlay,
            "Splitting-Merging Result": sm,
        },
        "selected": rg,
        "metrics": {
            "seed_x": int(seed[0]),
            "seed_y": int(seed[1]),
            "threshold_T": float(threshold),
            "connectivity": int(connectivity),
            "region_percent": round(float((rg > 0).mean()) * 100, 2),
        },
        "note": "The seed is chosen automatically from the largest thresholded component unless the user clicks a custom seed.",
    }


def stage_morphology(binary: np.ndarray, kernel_size: int = 3, iterations: int = 1) -> dict:
    mask = (binary > 0).astype(np.uint8) * 255
    k = 5 if int(kernel_size) >= 5 else 3
    it = max(1, min(5, int(iterations)))
    square = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (k, k))
    er_sq = cv2.erode(mask, square, iterations=it)
    er_cross = cv2.erode(mask, cross, iterations=it)
    di_sq = cv2.dilate(mask, square, iterations=it)
    di_cross = cv2.dilate(mask, cross, iterations=it)
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, square, iterations=1)
    cleaned = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, square, iterations=1)
    return {
        "outputs": {
            "Binary Input": mask,
            f"Erosion Square {k}×{k}": er_sq,
            f"Erosion Cross {k}×{k}": er_cross,
            f"Dilation Square {k}×{k}": di_sq,
            f"Dilation Cross {k}×{k}": di_cross,
            "Cleaned Mask (Open + Close)": cleaned,
        },
        "selected": cleaned,
        "metrics": {
            "iterations": it,
            "kernel_size": k,
            "input_foreground_percent": round(float((mask > 0).mean()) * 100, 2),
            "cleaned_foreground_percent": round(float((cleaned > 0).mean()) * 100, 2),
        },
        "note": "Erosion and dilation are displayed individually; opening followed by closing is used as a practical cleaned mask for analysis.",
    }


def _classify_landcover(rgb: np.ndarray) -> Tuple[np.ndarray, Dict[str, float], np.ndarray]:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h = hsv[..., 0].astype(np.float32) * 2.0  # 0..360 degrees
    s = hsv[..., 1].astype(np.float32) / 255.0
    v = hsv[..., 2].astype(np.float32) / 255.0
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)

    labels = np.full(rgb.shape[:2], 5, dtype=np.uint8)  # other

    snow = (v > 0.78) & (s < 0.22)
    veg = (((h >= 55) & (h <= 165) & (s > 0.22) & (v > 0.16)) |
           ((g - r > 12) & (g - b > 7) & (g > 55))) & ~snow
    water = (((b > g * 1.06) & (b > r * 1.10) & (v < 0.82)) |
             ((v < 0.30) & (s < 0.55))) & ~snow & ~veg
    bare = ((r > g * 1.05) & (g > b * 1.03) & (v > 0.25) & (s > 0.12)) & ~snow & ~veg & ~water
    built = (s < 0.26) & (v >= 0.28) & (v <= 0.82) & ~snow & ~water

    labels[water] = 0
    labels[veg] = 1
    labels[built] = 2
    labels[bare] = 3
    labels[snow] = 4

    # Majority smoothing for more coherent map regions.
    smooth = cv2.medianBlur(labels, 5)
    labels = smooth

    names = list(LAND_COVER_COLORS.keys())
    cmap = np.zeros_like(rgb)
    percentages = {}
    total = labels.size
    for idx, name in enumerate(names):
        pct = float((labels == idx).sum()) * 100.0 / total
        percentages[name] = round(pct, 2)
        cmap[labels == idx] = LAND_COVER_COLORS[name]

    overlay = cv2.addWeighted(rgb, 0.45, cmap, 0.55, 0)
    return cmap, percentages, overlay


def stage_landcover(rgb: np.ndarray) -> dict:
    cmap, percentages, overlay = _classify_landcover(rgb)
    dominant = max(percentages, key=percentages.get)
    sorted_pct = sorted(percentages.values(), reverse=True)
    margin = sorted_pct[0] - sorted_pct[1] if len(sorted_pct) > 1 else sorted_pct[0]
    reliability = max(35.0, min(85.0, 45.0 + margin * 0.75))
    cloud_snow = percentages.get("Snow / Cloud", 0.0)
    warning = None
    if cloud_snow > 40:
        warning = "A large bright/low-saturation area was detected. Snow and cloud can be spectrally similar in RGB imagery, so interpretation should be verified with metadata or multispectral bands."
    return {
        "outputs": {
            "Land-cover Map": cmap,
            "Land-cover Overlay": overlay,
        },
        "selected": overlay,
        "metrics": {
            "percentages": percentages,
            "dominant_class": dominant,
            "baseline_reliability_score": round(reliability, 1),
            "warning": warning,
        },
        "note": (
            "This is a classical RGB heuristic baseline, not a trained model. It is useful for the semester project workflow, but authoritative land-cover mapping should use validated multispectral indices or a trained classifier."
        ),
    }


def serialize_stage(stage: dict) -> dict:
    serial = {
        "outputs": {},
        "metrics": stage.get("metrics", {}),
        "note": stage.get("note", ""),
    }
    for name, arr in stage.get("outputs", {}).items():
        if arr.ndim == 2:
            serial["outputs"][name] = gray_to_data_url(arr)
        else:
            serial["outputs"][name] = rgb_to_data_url(arr)
    return serial


def chatbot_response(percentages: dict, category: Optional[str] = None, question: Optional[str] = None) -> str:
    p = {k: float(v) for k, v in percentages.items()}
    dom = max(p, key=p.get) if p else "Unknown"
    summary = ", ".join(f"{k} {v:.1f}%" for k, v in sorted(p.items(), key=lambda x: -x[1])[:4])

    if question:
        q = question.lower()
        if "percentage" in q or "cover" in q:
            return f"The current baseline estimate is: {summary}. The dominant mapped class is {dom}."
        if "snow" in q:
            return (f"Snow / Cloud is estimated at {p.get('Snow / Cloud', 0):.1f}%. In RGB imagery, snow and cloud may look similar, so confirm this with image metadata, season, location, or multispectral bands before making a field decision.")
        if "water" in q or "flood" in q:
            return (f"Water is estimated at {p.get('Water', 0):.1f}%. Use the mapped water boundary to review drainage, shoreline buffers and possible flood-prone low areas; a single image cannot establish flood frequency.")
        if "crop" in q or "mango" in q or "apple" in q or "agriculture" in q:
            return _category_advice(p, "Agriculture")
        if "house" in q or "building" in q or "habitation" in q or "urban" in q:
            return _category_advice(p, "Habitation / Urban Planning")
        if "forest" in q or "tree" in q:
            return _category_advice(p, "Forestry & Biodiversity")
        if "risk" in q or "disaster" in q or "landslide" in q or "avalanche" in q:
            return _category_advice(p, "Disaster Risk")
        return (f"For this image the dominant class is {dom} and the current estimate is {summary}. Ask about agriculture, habitation, water, forestry, disaster risk, infrastructure, tourism, coastal management or cryosphere interpretation for a focused answer.")

    if category:
        return _category_advice(p, category)

    return (f"Analysis complete. The dominant mapped class is {dom}. Current baseline estimate: {summary}. Choose a category below and I will explain what the pattern may imply, what could be continued, what should be checked, and what should be avoided.")


def _category_advice(p: dict, category: str) -> str:
    snow = p.get("Snow / Cloud", 0)
    water = p.get("Water", 0)
    veg = p.get("Vegetation", 0)
    built = p.get("Built-up", 0)
    bare = p.get("Bare land", 0)

    cat = category.lower()
    if "agri" in cat:
        if snow > 60:
            return (
                f"Agriculture view — Snow / Cloud is about {snow:.1f}%.\n"
                "DO: Treat the snow-free portion as the first candidate area and verify slope, soil depth, drainage, water access and length of the growing season. Protected cultivation or short-season cold-tolerant crops may be more realistic in severe climates.\n"
                "CONTINUE: Preserve stable vegetation and natural drainage where already present.\n"
                "AVOID: Do not recommend mango or other warm-climate crops merely because open land is visible. Persistent snow conditions generally make such a recommendation unsuitable. Apple or cold-tolerant conifers may be plausible only after local climate, altitude, soil and chilling requirements are confirmed.\n"
                "CHECK NEXT: seasonal satellite images, local temperature/rainfall, soil test, slope/elevation and field verification."
            )
        if veg > 45:
            return (
                f"Agriculture view — Vegetation is already high at {veg:.1f}%.\n"
                "DO: Separate crop fields from natural vegetation before planning expansion; examine irrigation stress and field boundaries with seasonal imagery.\n"
                "CONTINUE: Maintain healthy productive cover and water-efficient practices where vegetation remains stable.\n"
                "AVOID: Clearing continuous green cover without confirming whether it is forest, orchard, crop or protected habitat.\n"
                "CHECK NEXT: soil, crop calendar, rainfall, irrigation source and NDVI when NIR data are available."
            )
        if bare > 35:
            return (
                f"Agriculture view — Bare land is relatively high at {bare:.1f}%.\n"
                "DO: Screen for fallow land, exposed soil and erosion; prioritise soil testing, water availability and erosion control.\n"
                "CONTINUE: Retain vegetation strips along drainage and slope breaks.\n"
                "AVOID: Assuming every bare pixel is cultivable land. It may be rock, dry soil, construction or degraded terrain.\n"
                "CHECK NEXT: soil texture/fertility, slope, rainfall and seasonal land-cover change."
            )
        return (
            "Agriculture view — the scene is mixed.\n"
            "DO: Use vegetation, water and bare-land zones to shortlist candidate fields.\n"
            "CONTINUE: Preserve stable productive vegetation and drainage.\n"
            "AVOID: Crop recommendations from RGB appearance alone.\n"
            "CHECK NEXT: soil, slope, rainfall, temperature, irrigation and seasonal imagery."
        )

    if "habitation" in cat or "urban" in cat:
        issues = []
        if water > 20: issues.append("water/drainage margins")
        if snow > 35: issues.append("snow/freeze-thaw or avalanche-prone terrain")
        if veg > 40: issues.append("continuous green/ecological cover")
        issue_text = ", ".join(issues) if issues else "slope, drainage and access constraints"
        return (
            f"Habitation / urban-planning view — Built-up cover is about {built:.1f}%.\n"
            f"DO: Direct detailed site checks toward existing accessible zones and explicitly screen {issue_text}.\n"
            "CONTINUE: Compact development, drainage protection and retention of useful green buffers where possible.\n"
            "AVOID: Building inside flood paths, unstable slopes, persistent snow hazard zones or environmentally sensitive vegetation without formal assessment.\n"
            "CHECK NEXT: DEM/slope, drainage network, road access, hazard maps, land ownership and local planning rules."
        )

    if "water" in cat:
        return (
            f"Water-resources view — Water is mapped at {water:.1f}%.\n"
            "DO: Track shoreline/reservoir extent through multiple dates and protect inflow/drainage channels.\n"
            "CONTINUE: Maintain riparian vegetation and buffers where they are intact.\n"
            "AVOID: Interpreting one image as proof of long-term water availability or water quality.\n"
            "CHECK NEXT: seasonal images, rainfall, catchment boundaries, turbidity/field data and NDWI when suitable bands are available."
        )

    if "forest" in cat or "biodiversity" in cat:
        return (
            f"Forestry & biodiversity view — Vegetation is mapped at {veg:.1f}%.\n"
            "DO: Identify large connected vegetation patches and locations where built-up/bare zones fragment them.\n"
            "CONTINUE: Protect continuous canopy/green corridors and riparian vegetation.\n"
            "AVOID: Calling all green pixels forest or inferring species/biomass from RGB alone.\n"
            "CHECK NEXT: seasonal imagery, NDVI, field inventory, fire history and protected-area boundaries."
        )

    if "disaster" in cat:
        risks = []
        if water > 20: risks.append("flood/shoreline exposure")
        if snow > 30: risks.append("snow/avalanche and freeze-thaw exposure")
        if bare > 25: risks.append("erosion or slope-instability screening")
        if built > 30: risks.append("high settlement/infrastructure exposure")
        if not risks: risks.append("no single dominant RGB hazard signal")
        return (
            "Disaster-risk view — Screening signals: " + ", ".join(risks) + ".\n"
            "DO: Overlay terrain, drainage and historical hazard information before prioritising risk areas.\n"
            "CONTINUE: Keep natural drainage and protective vegetation where possible.\n"
            "AVOID: Declaring a hazard zone from this one image alone.\n"
            "CHECK NEXT: DEM/slope, rainfall/snow history, past events, geology and multi-date imagery."
        )

    if "infrastructure" in cat:
        return (
            f"Infrastructure view — Water {water:.1f}%, vegetation {veg:.1f}%, snow/cloud-like {snow:.1f}%.\n"
            "DO: Prefer candidate alignments that minimise water crossings, steep/unstable terrain and ecologically sensitive cover.\n"
            "CONTINUE: Use existing corridors where they are safe and environmentally appropriate.\n"
            "AVOID: Choosing routes solely because they appear visually open in the image.\n"
            "CHECK NEXT: elevation/slope, ownership, drainage, environmental constraints and engineering survey."
        )

    if "tourism" in cat:
        if snow > 40:
            lead = f"Snow / Cloud-like cover is high at {snow:.1f}%, which may support a winter-tourism concept after snow is verified."
        else:
            lead = "The scene can be screened for scenic water, vegetation and access features."
        return (
            f"Tourism view — {lead}\n"
            "DO: Match activities to verified seasonal conditions, safe access and ecological carrying capacity.\n"
            "CONTINUE: Protect scenic natural cover and manage waste/water pressure.\n"
            "AVOID: Promoting snow or adventure activities without weather, avalanche/slope and access assessment.\n"
            "CHECK NEXT: seasonality, roads, hazards, protected zones and visitor-capacity constraints."
        )

    if "coastal" in cat or "wetland" in cat:
        return (
            f"Coastal / wetland view — Water {water:.1f}% and vegetation {veg:.1f}%.\n"
            "DO: Review shoreline buffers, mangrove/wetland continuity, erosion-prone edges and built-up pressure.\n"
            "CONTINUE: Preserve connected wetland/mangrove vegetation and natural tidal/drainage pathways.\n"
            "AVOID: Treating a single shoreline position as a long-term erosion trend.\n"
            "CHECK NEXT: multi-date imagery, tide/season, shoreline history and local wetland boundaries."
        )

    if "climate" in cat or "cryo" in cat:
        return (
            f"Climate / cryosphere view — Snow / Cloud is mapped at {snow:.1f}%.\n"
            "DO: Compare the same season across multiple years and separate cloud from snow with better spectral information.\n"
            "CONTINUE: Record snow extent consistently using comparable dates/sensors.\n"
            "AVOID: Inferring climate trend from one scene or treating bright cloud as confirmed snow.\n"
            "CHECK NEXT: NDSI-capable bands, elevation, temperature, cloud mask and multi-year same-season imagery."
        )

    return (
        f"Category '{category}' decision-support view. Current estimates: Water {water:.1f}%, Vegetation {veg:.1f}%, "
        f"Built-up {built:.1f}%, Bare land {bare:.1f}%, Snow / Cloud {snow:.1f}%."
    )

