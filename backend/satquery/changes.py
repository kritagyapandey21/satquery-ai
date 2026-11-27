"""What changed in an area, where, when, and what kind of development it was.

Works on the per-year class maps produced by `timeseries` (water, vegetation,
built-up/bare, other on one 20 m grid). For every pixel the year sequence is split
at the point where the class before and after is most stable; a pixel only counts
as changed when it held one class before (>= 67 % of valid years) and another after
(>= 75 %, and for Sentinel-2 at least two years, so one odd scene cannot create a
change). Changed pixels are grouped into patches and each patch is typed:

  vegetation/other -> built-up        new construction / built-up
     ... and long and thin            new road / rail line
  water -> built-up, long and thin    bridge or embankment across water
  water -> built-up/land, compact     water turned to land (river shift, sandbar, reclamation)
  vegetation -> other                 vegetation cleared
  built/other -> vegetation           greening
  land -> water                       new water body

Each patch is dated (first year the new class is seen) and the largest ones get
before/after image chips read at full resolution from the same scenes. Sentinel-2
years (2017+) are dated yearly; Landsat years (1990-2015, 5-year steps, 30 m) give
earlier changes at lower confidence. Sensors are never mixed inside one sequence.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image
from scipy import ndimage

CATEGORY_INFO: dict[str, tuple[str, tuple[int, int, int]]] = {
    "new_built": ("New construction / built-up", (255, 112, 32)),
    "linear": ("New road or rail line", (255, 214, 10)),
    "bridge": ("Bridge or embankment across water", (236, 72, 153)),
    "veg_loss": ("Vegetation cleared", (180, 120, 70)),
    "greening": ("New vegetation / greening", (34, 197, 94)),
    "new_water": ("New water body", (59, 130, 246)),
    "water_to_land": ("Water turned to land (river shift, sandbar, reclamation)", (148, 163, 184)),
}
ORDER = list(CATEGORY_INFO)

FOCUS_WORDS = {
    "bridge": ("bridge", "flyover", "setu", "embankment"),
    "linear": ("road", "highway", "expressway", "rail", "flyover", "bridge"),
    "new_built": ("building", "construction", "construct", "built", "urban", "settlement",
                  "house", "housing", "industr", "factory"),
    "veg_loss": ("deforest", "tree", "forest", "vegetation", "green cover", "clear"),
    "greening": ("green", "plantation", "afforest", "park"),
    "new_water": ("pond", "lake", "reservoir", "dam", "canal"),
    "water_to_land": ("river", "sand", "reclaim", "lake", "encroach", "wetland"),
}

# from-class x to-class -> transition code (0 none). Classes: 0 water, 1 veg, 2 built/bare, 3 other.
NEW_BUILT, NEW_WATER, GREENING, VEG_LOSS, WATER_TO_LAND, WATER_TO_BUILT = 1, 2, 3, 4, 5, 6
LUT = np.zeros((4, 4), np.int8)
LUT[1, 2] = LUT[3, 2] = NEW_BUILT
LUT[1, 0] = LUT[2, 0] = LUT[3, 0] = NEW_WATER
LUT[2, 1] = LUT[3, 1] = GREENING
LUT[1, 3] = VEG_LOSS
LUT[0, 1] = LUT[0, 3] = WATER_TO_LAND
LUT[0, 2] = WATER_TO_BUILT

MIN_PX = 10              # 0.4 ha at 20 m (linear features need >= 200 m anyway)
MAX_CHIP_EVENTS = 16
LINEAR_ELONGATION = 4.0
LINEAR_MIN_M = 200.0


def focus_from_question(question: str) -> list[str]:
    text = question.lower()
    return [cat for cat, words in FOCUS_WORDS.items() if any(w in text for w in words)]


def date_changes(classes: list[np.ndarray], min_after: int = 2,
                 min_before: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Per pixel: (transition code, index of the first 'after' year), code 0 = stable."""
    stack = np.stack(classes).astype(np.int8)
    t_len, h, w = stack.shape
    cum = np.zeros((t_len + 1, 4, h, w), np.int16)
    for t in range(t_len):
        cum[t + 1] = cum[t]
        for c in range(4):
            cum[t + 1, c] += stack[t] == c
    total = cum[t_len]
    best = np.zeros((h, w), np.float32)
    code = np.zeros((h, w), np.int8)
    split = np.full((h, w), -1, np.int16)
    for k in range(1, t_len):
        before, after = cum[k], total - cum[k]
        nb, na = before.sum(0), after.sum(0)
        mb, ma = before.argmax(0), after.argmax(0)
        fb = before.max(0) / np.maximum(nb, 1)
        fa = after.max(0) / np.maximum(na, 1)
        c = LUT[mb, ma]
        ok = (nb >= min_before) & (na >= min_after) & (fb >= 0.67) & (fa >= 0.75) & (c > 0)
        score = fb + fa + 0.01 * np.minimum(nb, na)
        upd = ok & (score > best)
        best[upd], code[upd], split[upd] = score[upd], c[upd], k
    return code, split


def _shape(ys: np.ndarray, xs: np.ndarray, px: float) -> tuple[float, float]:
    """(length in metres, elongation) from the patch's principal axes."""
    if len(ys) < 3:
        return px * len(ys), 1.0
    cov = np.cov(np.stack([xs, ys]).astype(float))
    l1, l2 = sorted(np.linalg.eigvalsh(cov), reverse=True)
    major = 4 * math.sqrt(max(l1, 0)) + 1
    minor = 4 * math.sqrt(max(l2, 0)) + 1
    return major * px, major / minor


def _category(code: int, linear: bool) -> str:
    if code == NEW_BUILT:
        return "linear" if linear else "new_built"
    if code == WATER_TO_BUILT:
        return "bridge" if linear else "water_to_land"
    return {NEW_WATER: "new_water", GREENING: "greening", VEG_LOSS: "veg_loss",
            WATER_TO_LAND: "water_to_land"}[code]


def _model_maps(years, shape) -> list[np.ndarray | None]:
    """Trained-model built-up probability per year, upsampled from tiles to the grid."""
    out = []
    h, w = shape
    for y in years:
        tiles = getattr(y, "model_tiles", None)
        if tiles is None:
            out.append(None)
            continue
        rows, cols = tiles.shape
        ri = np.minimum((np.arange(h) * rows) // h, rows - 1)
        ci = np.minimum((np.arange(w) * cols) // w, cols - 1)
        out.append(tiles[ri][:, ci])
    return out


def find_events(years, grid, era: str, min_after: int, min_before: int = 1) -> tuple[list[dict], np.ndarray]:
    """Typed, dated change patches for one sensor family's sequence of years."""
    if len(years) < 3:
        return [], np.zeros((grid[3], grid[2]), np.int8)
    crs, transform, width, height = grid
    px = abs(transform.a)
    code, split = date_changes([y.classes for y in years], min_after, min_before)
    year_of = np.array([y.year for y in years])
    model = _model_maps(years, code.shape) if era == "sentinel2" else [None] * len(years)
    events: list[dict] = []
    cat_map = np.zeros(code.shape, np.int8)
    for c in range(1, 7):
        mask = code == c
        if not mask.any():
            continue
        lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
        for i, sl in enumerate(ndimage.find_objects(lab), start=1):
            if sl is None:
                continue
            local = lab[sl] == i
            size = int(local.sum())
            if size < MIN_PX:
                continue
            ys, xs = np.nonzero(local)
            ys, xs = ys + sl[0].start, xs + sl[1].start
            length_m, elong = _shape(ys, xs, px)
            linear = elong >= LINEAR_ELONGATION and length_m >= LINEAR_MIN_M
            cat = _category(c, linear)
            k = int(np.median(split[ys, xs]))
            cat_map[ys, xs] = ORDER.index(cat) + 1
            confirmed = None
            if cat in ("new_built", "linear") and model[k - 1] is not None and model[-1] is not None:
                before_p = float(model[k - 1][ys, xs].mean())
                after_p = float(model[-1][ys, xs].mean())
                confirmed = after_p >= 0.4 and before_p <= 0.3
            events.append({
                "category": cat, "label": CATEGORY_INFO[cat][0], "era": era,
                "year": int(year_of[k]), "before_year": int(year_of[k - 1]), "after_year": int(year_of[-1]),
                "area_ha": round(size * px * px / 10_000, 2),
                "length_m": round(length_m) if cat in ("linear", "bridge") else None,
                "px": (ys, xs), "model_confirmed": confirmed,
            })
    return events, cat_map


def _confidence(ev: dict) -> str:
    if ev["era"] == "landsat":
        return "low"
    if ev["model_confirmed"] or ev["area_ha"] >= 2 or ev["category"] in ("bridge", "linear"):
        return "high" if ev["model_confirmed"] is not False else "medium"
    return "medium"


def _to_lonlat(grid, rows, cols):
    from rasterio.warp import transform as warp

    crs, transform, _w, _h = grid
    px = abs(transform.a)
    xs = [transform.c + (c + 0.5) * px for c in cols]
    ys = [transform.f - (r + 0.5) * px for r in rows]
    lons, lats = warp(crs, "EPSG:4326", xs, ys)
    return lons, lats


def _chip_bounds(grid, ys, xs) -> tuple[float, float, float, float]:
    crs, transform, _w, _h = grid
    px = abs(transform.a)
    cx = transform.c + (xs.mean() + 0.5) * px
    cy = transform.f - (ys.mean() + 0.5) * px
    extent = max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1) * px
    half = min(1500.0, max(350.0, 0.65 * extent + 120))
    return cx - half, cy - half, cx + half, cy + half


def render_chip(year, crs, bounds, path: Path, res: float = 10.0) -> str | None:
    """True-colour chip of one year's scenes at full resolution (cloud gaps filled
    from the next scene). Returns the scene date used."""
    from rasterio.transform import from_origin

    from .live_imagery import _token
    from .timeseries import read_onto, true_colour

    items = getattr(year, "items", None) or []
    if not items:
        return None
    left, bottom, right, top = bounds
    size = int(round((right - left) / res))
    transform = from_origin(left, top, res, res)
    s2 = year.collection == "sentinel-2-l2a"
    names = ("B04", "B03", "B02") if s2 else ("red", "green", "blue")
    token = _token(year.collection)
    rgb = fallback = None
    used = None
    for item in items[:3]:
        assets = item["assets"]
        raw = [read_onto(assets[n]["href"], token, crs, transform, size, size) for n in names]
        if s2:
            qa = read_onto(assets["SCL"]["href"], token, crs, transform, size, size, nearest=True)
            valid = ~np.isin(qa, [0, 1, 3, 8, 9, 10, 11]) & (raw[0] > 0)
            off = -1000.0 if str(item.get("baseline", "00.00")) >= "04.00" else 0.0
            vals = [(b + off) / 10000.0 for b in raw]
        else:
            qa = read_onto(assets["qa_pixel"]["href"], token, crs, transform, size, size, nearest=True).astype(np.uint16)
            valid = (((qa & 0b11011) == 0)) & (raw[0] > 0)
            vals = [b * 0.0000275 - 0.2 for b in raw]
        layer = np.stack(vals, -1)
        if fallback is None:
            fallback = np.where((raw[0] > 0)[..., None], layer, np.nan)
        masked = np.where(valid[..., None], layer, np.nan)
        rgb = masked if rgb is None else np.where(np.isnan(rgb), masked, rgb)
        used = used or item.get("date")
        if np.isfinite(rgb[..., 0]).mean() > 0.98:
            break
    rgb = np.where(np.isnan(rgb), fallback, rgb)
    img = true_colour({"R": rgb[..., 0], "G": rgb[..., 1], "B": rgb[..., 2]})
    Image.fromarray(img).resize((400, 400), Image.Resampling.LANCZOS).save(path)
    return used


def _outline(grid, bounds, ys, xs, colour, path: Path, size: int = 400) -> None:
    """Transparent outline of the patch, aligned with the chip."""
    _crs, transform, _w, _h = grid
    px = abs(transform.a)
    left, bottom, right, top = bounds
    mask = np.zeros((size, size), bool)
    sx = (transform.c + (xs + 0.5) * px - left) / (right - left) * size
    sy = (top - (transform.f - (ys + 0.5) * px)) / (top - bottom) * size
    half = max(1, int(round(px / (right - left) * size / 2)))
    for x, y in zip(sx.astype(int), sy.astype(int)):
        mask[max(0, y - half):y + half + 1, max(0, x - half):x + half + 1] = True
    edge = mask & ~ndimage.binary_erosion(mask, iterations=2)
    rgba = np.zeros((size, size, 4), np.uint8)
    rgba[edge] = (*colour, 255)
    Image.fromarray(rgba, "RGBA").save(path)


def _select(events: list[dict], focus: list[str]) -> list[dict]:
    """Largest events, round-robin over categories, focus categories first."""
    by_cat: dict[str, list[dict]] = {}
    # Recent (Sentinel-2, 10 m, dated yearly) changes first, then the largest.
    for ev in sorted(events, key=lambda e: (e["era"] != "sentinel2",
                                            -e["area_ha"] - (5 if e["category"] in ("bridge", "linear") else 0))):
        by_cat.setdefault(ev["category"], []).append(ev)
    cats = [c for c in focus if c in by_cat] + [c for c in ORDER if c in by_cat and c not in focus]
    chosen: list[dict] = []
    taken: set[int] = set()  # by identity: events hold numpy arrays, so == is not usable
    # Focus categories get up to half the slots first.
    for c in [c for c in focus if c in by_cat]:
        for ev in by_cat[c][: max(2, MAX_CHIP_EVENTS // (2 * max(1, len(focus))))]:
            chosen.append(ev)
            taken.add(id(ev))
    depth = 0
    while len(chosen) < MAX_CHIP_EVENTS and any(len(by_cat[c]) > depth for c in cats):
        for c in cats:
            if depth < len(by_cat[c]) and id(by_cat[c][depth]) not in taken and len(chosen) < MAX_CHIP_EVENTS:
                chosen.append(by_cat[c][depth])
                taken.add(id(by_cat[c][depth]))
        depth += 1
    return chosen


def _summary(events: list[dict], focus: list[str], s2_span, ls_span) -> tuple[str, dict]:
    totals: dict[str, dict] = {}
    for ev in events:
        t = totals.setdefault(ev["era"], {}).setdefault(ev["category"], {"count": 0, "area_ha": 0.0, "years": []})
        t["count"] += 1
        t["sites_1ha"] = t.get("sites_1ha", 0) + (ev["area_ha"] >= 1)
        t["area_ha"] = round(t["area_ha"] + ev["area_ha"], 2)
        t["years"].append(ev["year"])

    def describe(cat: str, t: dict) -> str:
        yrs = sorted(t["years"])
        when = f"{yrs[0]}" if yrs[0] == yrs[-1] else f"{yrs[0]}–{yrs[-1]}"
        busiest = max(set(yrs), key=yrs.count)
        if cat in ("bridge", "linear"):
            noun = "bridge/embankment line" if cat == "bridge" else "road/rail line"
            plural = "s" if t["count"] != 1 else ""
            firsts = ", ".join(str(y) for y in yrs[:5])
            return f"{t['count']} new {noun}{plural} (first seen {firsts})"
        name = {"new_built": "new construction", "veg_loss": "vegetation cleared", "greening": "greening",
                "new_water": "new water", "water_to_land": "water turned to land"}[cat]
        n = t.get("sites_1ha", 0)
        sites = f", {n} site{'s' if n != 1 else ''} over 1 ha" if n else ""
        timing = when if yrs[0] == yrs[-1] else f"{when}, most in {busiest}"
        return f"{name}: {t['area_ha']:.0f} ha{sites} ({timing})"

    parts = []
    s2 = totals.get("sentinel2", {})
    for cat in focus:
        if cat in ("bridge", "linear") and cat not in s2:
            what = "bridges or embankments across water" if cat == "bridge" else "roads or rail lines"
            parts.append(f"No new {what} were detected since {s2_span[0] if s2_span else 2017} "
                         "(structures narrower than ~20 m, or bridges over land, are below this resolution).")
    if s2:
        cats = [c for c in focus if c in s2] + [c for c in ORDER if c in s2 and c not in focus]
        parts.append(f"What changed {s2_span[0]}–{s2_span[1]} (Sentinel-2): " +
                     "; ".join(describe(c, s2[c]) for c in cats) + ".")
    ls = totals.get("landsat", {})
    if ls:
        cats = [c for c in focus if c in ls] + [c for c in ORDER if c in ls and c not in focus]
        parts.append(f"Earlier, {ls_span[0]}–{ls_span[1]} (Landsat, lower confidence): " +
                     "; ".join(describe(c, ls[c]) for c in cats[:4]) + ".")
    return " ".join(parts), totals


def detect_changes(results, grid, out_dir: Path, focus: list[str] | None = None,
                   progress: Callable[[str], None] | None = None,
                   window: tuple[int, int] | None = None) -> dict:
    """Find, type, date and illustrate the changes. JSON-serialisable result."""
    focus = focus or []
    progress = progress or (lambda _m: None)
    crs = grid[0]
    out = out_dir / "changes"
    out.mkdir(parents=True, exist_ok=True)
    s2 = [r for r in results if r.collection == "sentinel-2-l2a"]
    ls = [r for r in results if r.collection == "landsat-c2-l2"]
    progress("Mapping what changed")
    # Two clear years on each side for Sentinel-2, so one odd scene cannot date a change.
    # A recent window needs changes seen in the newest year only (marked provisional).
    recent = bool(window and s2 and window[1] - window[0] <= 2)
    s2_events, s2_map = find_events(s2, grid, "sentinel2", min_after=1 if recent else 2, min_before=2)
    ls_events, ls_map = find_events(ls, grid, "landsat", min_after=1)
    s2_start = s2[0].year if s2 else 9999
    ls_events = [e for e in ls_events if e["year"] < s2_start]  # later ones are dated better by Sentinel-2
    events = s2_events + ls_events
    if window:
        events = [e for e in events if window[0] < e["year"] <= window[1]]
        keep = {(e["era"], e["category"]) for e in events}
        s2_map = s2_map * np.isin(s2_map, [ORDER.index(c) + 1 for era, c in keep if era == "sentinel2"])
        ls_map = ls_map * np.isin(ls_map, [ORDER.index(c) + 1 for era, c in keep if era == "landsat"])
    last_year = s2[-1].year if s2 else None
    for ev in events:
        ev["confidence"] = _confidence(ev)
        ev["provisional"] = ev["era"] == "sentinel2" and ev["year"] == last_year
        if ev["provisional"] and ev["confidence"] == "high":
            ev["confidence"] = "medium"  # seen in one year so far

    # Change-type map for the whole area (Sentinel-2 era on top).
    cat_map = np.where(s2_map > 0, s2_map, ls_map * (ls_map > 0))
    rgba = np.zeros((*cat_map.shape, 4), np.uint8)
    for i, cat in enumerate(ORDER, start=1):
        rgba[cat_map == i] = (*CATEGORY_INFO[cat][1], 220)
    Image.fromarray(rgba, "RGBA").save(out / "change-map.png")

    chosen = _select(events, focus)
    latest_s2 = s2[-1] if s2 else None
    by_year = {(r.year, r.collection): r for r in results}

    def illustrate(index_ev):
        index, ev = index_ev
        ys, xs = ev["px"]
        bounds = _chip_bounds(grid, ys, xs)
        coll = "sentinel-2-l2a" if ev["era"] == "sentinel2" else "landsat-c2-l2"
        before = by_year.get((ev["before_year"], coll))
        after = latest_s2 if latest_s2 is not None else by_year.get((ev["after_year"], coll))
        chips = {}
        for role, yr in (("before", before), ("after", after)):
            if yr is None:
                continue
            path = out / f"chg-{index}-{role}.png"
            date = None
            for _attempt in range(2):
                try:
                    date = render_chip(yr, crs, bounds, path)
                    break
                except Exception as exc:  # transient read error: retry once, then record it
                    chips[f"{role}_error"] = f"{type(exc).__name__}: {str(exc)[:120]}"
            if date:
                chips.pop(f"{role}_error", None)
                chips[role] = {"year": yr.year, "date": date, "sensor": yr.sensor,
                               "resolution_m": yr.resolution_m, "path": str(path)}
        outline = out / f"chg-{index}-outline.png"
        _outline(grid, bounds, ys, xs, CATEGORY_INFO[ev["category"]][1], outline)
        chips["outline"] = {"path": str(outline)}
        return index, bounds, chips

    progress(f"Rendering before/after images for {len(chosen)} changes")
    with ThreadPoolExecutor(max_workers=8) as pool:
        rendered = list(pool.map(illustrate, enumerate(chosen)))

    from rasterio.warp import transform_bounds

    public = []
    chip_of = {id(chosen[i]): (b, c) for i, b, c in rendered}
    ranked = chosen + sorted((e for e in events if id(e) not in chip_of), key=lambda e: -e["area_ha"])[:60]
    for n, ev in enumerate(ranked):
        ys, xs = ev["px"]
        lons, lats = _to_lonlat(grid, [ys.mean()], [xs.mean()])
        item = {k: v for k, v in ev.items() if k != "px"}
        item["id"] = n
        item["centroid"] = [float(lats[0]), float(lons[0])]
        if id(ev) in chip_of:
            bounds, chips = chip_of[id(ev)]
            item["bounds"] = list(transform_bounds(crs, "EPSG:4326", *bounds))
            item["chips"] = chips
        public.append(item)

    s2_span = (s2[0].year, s2[-1].year) if s2 else None
    if window and s2:
        s2_span = (max(window[0], s2[0].year), min(window[1], s2[-1].year))
    ls_span = None
    if ls:
        early = [r.year for r in ls if r.year < s2_start] or [ls[0].year]
        ls_span = (ls[0].year, max(early))
    statement, totals = _summary(events, focus, s2_span, ls_span)
    if window and not events:
        statement = (f"No significant land-cover change (patches of 0.4 ha or more) was detected between "
                     f"{window[0]} and {window[1]}.")
    elif window and s2_span and s2_span[1] - s2_span[0] <= 2 and statement:
        statement += (f" Compared dry-season scenes of {s2_span[0]} and {s2_span[1]}; changes seen only in "
                      f"{s2_span[1]} are provisional until the next year confirms them.")
    return {"statement": statement, "events": public, "totals": totals, "focus": focus,
            "categories": {c: {"label": CATEGORY_INFO[c][0], "colour": "#%02x%02x%02x" % CATEGORY_INFO[c][1]}
                           for c in ORDER},
            "map": str(out / "change-map.png")}
