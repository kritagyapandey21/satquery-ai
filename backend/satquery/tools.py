"""Specialist image-analysis tools."""

from __future__ import annotations

import os
from pathlib import Path
from time import perf_counter

import numpy as np
import rasterio
from PIL import Image
from skimage.filters import threshold_otsu

from .backends import ModelBackend
from .models import ToolResult


def vlm_vqa(backend: ModelBackend, image_path: str | Path,
            question: str) -> ToolResult:
    result = backend.vqa(image_path, question)
    statement = f"Demo mode: {result['answer']}" if result.get("demo_mode") else result["answer"]
    return ToolResult(data=result, statement=statement,
                      demo_mode=bool(result.get("demo_mode")))


def vlm_caption(backend: ModelBackend, image_path: str | Path) -> ToolResult:
    result = backend.caption(image_path)
    statement = result["caption"]
    return ToolResult(data=result, statement=statement,
                      demo_mode=bool(result.get("demo_mode")))


def vlm_ground(backend: ModelBackend, image_path: str | Path,
               prompt: str) -> ToolResult:
    result = backend.ground(image_path, prompt)
    if result.get("demo_mode"):
        statement = f"Demo mode: a likely region was located for '{prompt}'."
    elif result.get("unsupported_modality"):
        statement = result.get("message", "Grounding is not supported for this image.")
    elif "target" in result:
        bbox = result.get("bbox")
        if result.get("found"):
            statement = (f"The largest patch of {result['target']} was located at pixel box "
                         f"{bbox} (mean model probability {result['confidence']:.0%}).")
        else:
            statement = (f"No area was confidently classified as {result['target']}; "
                         f"the box {bbox} marks the most likely tile.")
    else:
        statement = f"A region was located for '{prompt}'."
    return ToolResult(data=result, statement=statement,
                      demo_mode=bool(result.get("demo_mode")))


def change_analyse(before_path: str | Path,
                   after_path: str | Path,
                   job_id: str | None = None) -> ToolResult:
    """Use pixel differences as a deliberately simple baseline change detector."""

    with rasterio.open(before_path) as before_ds:
        before = before_ds.read(masked=True).astype("float32")
    with rasterio.open(after_path) as after_ds:
        after = after_ds.read(masked=True).astype("float32")

    count = min(before.shape[0], after.shape[0])
    before = before[:count]
    after = after[:count]
    if before.shape[1:] != after.shape[1:]:
        size = (before.shape[2], before.shape[1])
        after = np.asarray(
            Image.fromarray(after.mean(axis=0).astype("float32")).resize(size),
            dtype="float32",
        )[np.newaxis, ...]

    difference = np.abs(after - before)
    per_pixel = np.ma.mean(difference, axis=0)
    valid = np.ma.getmaskarray(per_pixel) == False
    values = np.asarray(per_pixel.compressed() if hasattr(per_pixel, "compressed")
                        else per_pixel[valid], dtype="float32")
    threshold = float(np.percentile(values, 80)) if values.size else 0.0
    mask = np.asarray(per_pixel > threshold, dtype="uint8")
    share = float(mask.mean())
    statement = (
        f"Baseline change detection found noticeable change across about "
        f"{share:.0%} of the scene."
    )
    artifacts: dict[str, str] = {}
    if job_id:
        output_dir = Path(os.getenv("SATQUERY_DATA_DIR", "data")).resolve() / "outputs" / job_id
        output_dir.mkdir(parents=True, exist_ok=True)
        mask_path = output_dir / "change-mask.png"
        Image.fromarray(mask * 255, "L").save(mask_path)
        artifacts["change_mask"] = str(mask_path)
    return ToolResult(
        data={"changed_fraction": share, "change_mask": _inline_mask(mask),
              "method": "simple pixel differencing baseline",
              "demo_mode": True,
              "artifacts": artifacts,
              "baseline_method": "simple pixel differencing baseline"},
        statement=statement,
        demo_mode=True,
    )


INLINE_MASK_MAX = 64 * 64  # larger masks live only in the artifact PNG, not in the trace


def _inline_mask(mask: np.ndarray) -> list | None:
    return mask.astype("uint8").tolist() if mask.size <= INLINE_MASK_MAX else None


def _dominant_quadrant(mask: np.ndarray, min_share: float = 0.05) -> str:
    if mask.mean() < min_share:
        return "no clear dominant area"
    height, width = mask.shape
    horizontal = "left" if mask[:, :width // 2].mean() >= mask[:, width // 2:].mean() else "right"
    vertical = "upper" if mask[:height // 2].mean() >= mask[height // 2:].mean() else "lower"
    return f"{vertical}-{horizontal}"


def _output_dir(job_id: str) -> Path:
    path = Path(os.getenv("SATQUERY_DATA_DIR", "data")).resolve() / "outputs" / job_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def _water_mask(sar_path: str | Path) -> tuple[np.ndarray, np.ndarray, str]:
    """(water mask, valid-pixel mask, method) from the U-Net, or Otsu as fallback."""
    from .trained_models import get_sar_segmenter
    from .vlm_preprocess import to_db

    with rasterio.open(sar_path) as dataset:
        vv_db = to_db(dataset.read(1).astype("float32"))
    valid = np.isfinite(vv_db)
    segmenter = get_sar_segmenter()
    if segmenter is not None:
        mask, _ = segmenter.segment(sar_path)
        return mask.astype(bool) & valid, valid, "SmallUNet (Sen1Floods11)"
    threshold = threshold_otsu(vv_db[valid])
    return (np.nan_to_num(vv_db, nan=np.inf) <= threshold) & valid, valid, "Otsu baseline"


FLOOD_DROP_DB = 3.0       # VV must darken by at least this much vs the dry season
REF_WATER_DB = -15.0      # dry-season VV at or below this counts as (shallow) water
FLOOD_MIN_PATCH = 20      # ignore flood specks smaller than 20 px (~0.2 ha at 10 m)


def _vv_db(path: str | Path) -> np.ndarray:
    from .vlm_preprocess import to_db

    with rasterio.open(path) as dataset:
        return to_db(dataset.read(1).astype("float32"))


def flood_change(current_sar: str | Path, reference_sar: str | Path,
                 season: str = "dry season", job_id: str | None = None) -> ToolResult:
    """Separate new flood water from permanent water using a dry-season reference.

    Change detection on the before/after backscatter ratio (UN-SPIDER recommended
    practice), on the same pixel grid, after 5x5 speckle smoothing:
      flood     = water now AND land in the dry season (VV > -15 dB) AND darkened
                  by >= 3 dB, ignoring patches under ~0.2 ha
      permanent = all other water now (rivers/lakes already present)
      receded   = dry-season water (VV <= -15 dB) that is not water now
    The U-Net decides "water now"; the reference only needs the ratio, because
    dry-season rivers are often shallow or wind-roughened (around -17 dB) and the
    U-Net, trained on flood events, under-detects them.
    """
    now, valid_now, method = _water_mask(current_sar)
    vv_now, vv_ref = _vv_db(current_sar), _vv_db(reference_sar)
    if vv_now.shape != vv_ref.shape:
        raise ValueError(f"Reference grid {vv_ref.shape} does not match {vv_now.shape}")
    from scipy.ndimage import median_filter, uniform_filter
    from skimage.morphology import remove_small_objects

    valid = valid_now & np.isfinite(vv_ref)
    n = max(int(valid.sum()), 1)
    # Radar speckle: compare locally smoothed values, not single pixels.
    ref_s = median_filter(np.nan_to_num(vv_ref, nan=0.0), size=5)
    diff_s = uniform_filter(np.nan_to_num(vv_now - vv_ref, nan=0.0), size=5)
    ref_water = ref_s <= REF_WATER_DB           # already water-like in the dry season
    darkened = diff_s <= -FLOOD_DROP_DB          # clearly darker than in the dry season
    flood = now & ~ref_water & darkened & valid  # land then, water now
    flood = remove_small_objects(flood, min_size=FLOOD_MIN_PATCH)
    permanent = now & ~flood & valid
    receded = ref_water & ~now & valid
    before = ref_water
    flood_share, permanent_share = flood.sum() / n, permanent.sum() / n
    receded_share = receded.sum() / n
    quadrant = _dominant_quadrant(flood, 0.01)

    if flood_share >= 0.01:
        statement = (f"Water beyond the {season} (dry-season) extent (flooding or seasonal high water) "
                     f"covers about {flood_share:.0%} of the scene"
                     + (f", mostly {quadrant}" if quadrant != "no clear dominant area" else "")
                     + ".")
    else:
        statement = ("No significant flooding: water extent is close to the dry-season ("
                     f"{season}) level.")
    statement += (f" Permanent water (also present in {season}, e.g. rivers and lakes)"
                  f" covers about {permanent_share:.0%}.")
    if receded_share >= 0.02:
        statement += f" About {receded_share:.0%} that was water in {season} is now dry."

    artifacts: dict[str, str] = {}
    if job_id:
        out = _output_dir(job_id)
        for name, mask in (("flood_mask", flood), ("permanent_water", permanent)):
            path = out / f"{name.replace('_', '-')}.png"
            Image.fromarray(mask.astype("uint8") * 255, "L").save(path)
            artifacts[name] = str(path)
    return ToolResult(
        data={"flood_fraction": round(float(flood_share), 4),
              "permanent_water_fraction": round(float(permanent_share), 4),
              "receded_fraction": round(float(receded_share), 4),
              "water_now_fraction": round(float((now & valid).sum() / n), 4),
              "water_reference_fraction": round(float((before & valid).sum() / n), 4),
              "dominant_quadrant": quadrant, "reference_season": season,
              "flood_present": bool(flood_share >= 0.01),
              "flood_drop_db": FLOOD_DROP_DB,
              "method": (f"water now ({method}) + VV log-ratio change vs dry-season "
                         f"median (flood if darkened >= {FLOOD_DROP_DB:g} dB)"),
              "artifacts": artifacts},
        statement=statement,
        demo_mode=method == "Otsu baseline",
    )


def sar_segment(sar_path: str | Path,
                job_id: str | None = None) -> ToolResult:
    """Map likely water with the trained U-Net, falling back to VV dB + Otsu."""

    from .vlm_preprocess import to_db

    with rasterio.open(sar_path) as dataset:
        vv_db = to_db(dataset.read(1).astype("float32"))
    finite = vv_db[np.isfinite(vv_db)]
    threshold = float(threshold_otsu(finite))
    otsu_mask = (np.nan_to_num(vv_db, nan=np.inf) <= threshold).astype("uint8")
    otsu_share = float(otsu_mask.mean())

    from .trained_models import get_sar_segmenter

    segmenter = get_sar_segmenter()
    model_info: dict = {}
    if segmenter is not None:
        mask, prob = segmenter.segment(sar_path)
        method = "SmallUNet trained on Sen1Floods11 (Sentinel-1 VV/VH)"
        confidence = float(np.mean(np.maximum(prob, 1 - prob)))
        model_info = {"model_test_water_iou": segmenter.test_iou,
                      "otsu_water_fraction": otsu_share}
        demo = False
    else:
        mask = otsu_mask
        method = "SAR VV dB conversion + Otsu threshold baseline"
        confidence = 0.7
        demo = True
    share = float(mask.mean())
    quadrant = _dominant_quadrant(mask)

    statement = (
        f"Water covers about {share:.0%} of the scene"
        + (", mostly " + quadrant + "." if share >= 0.05 else ".")
    )
    artifacts: dict[str, str] = {}
    if job_id:
        output_dir = Path(os.getenv("SATQUERY_DATA_DIR", "data")).resolve() / "outputs" / job_id
        output_dir.mkdir(parents=True, exist_ok=True)
        mask_path = output_dir / "water-mask.png"
        Image.fromarray(mask * 255, "L").save(mask_path)
        artifacts["water_mask"] = str(mask_path)
    return ToolResult(
        data={"threshold_db": threshold, "water_fraction": share,
              "dominant_quadrant": quadrant, "water_mask": _inline_mask(mask),
              "method": method, "confidence": round(confidence, 3),
              "artifacts": artifacts,
              "baseline_method": "SAR VV dB conversion + Otsu threshold baseline",
              **model_info},
        statement=statement,
        demo_mode=demo,
    )


def cloud_check(optical_path: str | Path) -> ToolResult:
    """Estimate cloud and shadow fractions with brightness and whiteness."""

    from .cloud import masks_from_array

    with rasterio.open(optical_path) as dataset:
        cloud, shadow = masks_from_array(dataset.read())
    cloud_fraction = float(cloud.mean())
    shadow_fraction = float(shadow.mean())
    statement = (
        f"The image is about {cloud_fraction:.0%} cloud"
        f" and {shadow_fraction:.0%} shadow."
    )
    return ToolResult(
        data={"cloud_fraction": cloud_fraction,
              "shadow_fraction": shadow_fraction,
              "cloud_mask": _inline_mask(cloud),
              "method": "brightness and whiteness baseline"},
        statement=statement,
        demo_mode=True,
    )
