# SatQuery AI

SatQuery AI is a web assistant for plain-language questions over optical, SAR, and bi-temporal satellite imagery. It includes raster validation, a mock VLM, rule-based routing, specialist baselines, cross-sensor verification, auditable traces, and downloadable reports.

## Requirements

- Python 3.11+
- Node.js 22+
- Windows PowerShell or a POSIX shell

## Setup in 5 commands

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .\backend[test]
.\.venv\Scripts\python.exe samples\generate_samples.py
cd frontend
npm.cmd install
```

Run the backend and frontend in separate terminals:

```powershell
.\.venv\Scripts\python.exe -m uvicorn satquery.app:app --app-dir backend --host 127.0.0.1 --port 8000
npm.cmd run dev -- --host 127.0.0.1
```

Open `http://127.0.0.1:5173`.

## Docker

```powershell
docker compose up --build
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests
```

## Generate samples

```powershell
.\.venv\Scripts\python.exe samples\generate_samples.py
```

## User interface

1. **Intro**: a 3D Earth (three.js) with dotted continents built from Natural Earth data, India
   highlighted, an atmosphere glow and stars. A satellite orbits with a fading trail and a scan beam.
2. **Explore**: search a place (geocoded through the backend `/api/geocode`) or click the satellite
   basemap. A 10 x 10 km analysis box is drawn. Pick or type a question and press *Analyse*.
   Uploads and offline samples are in the same panel.
3. **Analysing**: the globe turns to the chosen place and the satellite sweeps over it. The progress
   list shows the backend's real stages ("Finding imagery", "Building dry-season reference", ...).
4. **Result**: an animated confidence ring, chips for place, image dates and the dry-season
   reference, the answer, the models used, the evidence map on a satellite basemap, and tabs for
   steps, sources, raw trace and the PDF report.

Light and dark themes switch with a circular reveal (View Transitions API) and are remembered per
browser. All animations respect `prefers-reduced-motion`. Basemap tiles come from Esri World Imagery
and CARTO, and fonts from Google Fonts; the app still works without them, with blank tiles and
system fonts.

## Development over the years

Ask "How has this area developed over the years?" (or "...since 2005", "urbanisation trend")
with a place picked on the map. The router sends it to the `trend` task, which
(`backend/satquery/timeseries.py`):

1. Builds a 10 × 10 km UTM grid (20 m pixels) around the point.
2. Picks one dry-season scene per year, as close to mid-February as possible, so crops and
   monsoon do not masquerade as development: Landsat Collection 2 L2 for 1990, 1995 … 2015
   (plus a recent Landsat 8/9 "bridge" year) and Sentinel-2 L2A for every year from 2017.
   Clouds are masked (Landsat QA_PIXEL, Sentinel-2 SCL); striped Landsat 7 is avoided.
3. Classifies each year with NDVI / MNDWI / NDBI into water, vegetation, built-up/bare,
   other; on Sentinel-2 years the trained EuroSAT ResNet-18 also measures built-up share.
4. Fits a linear trend (one hazy year cannot become the headline). Long-term change is
   reported Landsat-to-Landsat only, never mixing 30 m and 10 m measurements.
5. Writes a true-colour frame per year and "new built-up" hotspot maps.

**What changed, where and when** (`backend/satquery/changes.py`): every pixel's yearly class
sequence is split where the class before and after is most stable (two clear years each side
for Sentinel-2), changed pixels are grouped into patches and typed: new construction, new
road/rail line (long thin built patch), bridge or embankment across water (long thin patch
that was water), vegetation cleared, greening, new water body, water turned to land. Each
patch is dated and the largest get before/after chips read at full resolution from the same
scenes, with the patch outlined. Words in the question ("bridges", "roads", "trees", "lake"…)
put that change type first. Limits: structures narrower than ~20 m (most flyovers, small
bridges) are below the 20 m analysis grid; bare soil and sand can look like built-up.

When a job for a picked place finishes, the globe turns and zooms to it and the result cards
(headline trend, before/after change cards, change breakdown) appear around it, linked to the
spot; "Full report" opens the detailed page. Results can be opened by link: `/?result=<job id>`.

The UI shows a trend chart (Landsat dashed = lower confidence), a time-lapse slider over
the satellite basemap with the hotspot overlay, and a per-year table.
API: `GET /api/results/{id}/timeseries`, `GET /api/results/{id}/frames/{name}.png`.
A full run takes about 2 minutes (17 scenes streamed from Planetary Computer).

## Trained models

Three models were trained for this project. Full numbers and how to reproduce them are in
[training/README.md](training/README.md).

| Model | Data | Test result | Used by |
|---|---|---|---|
| ResNet-18 land-cover classifier | EuroSAT (Sentinel-2) | **97.6% accuracy** (untuned baseline 91.5%) | VQA, captioning, grounding |
| U-Net SAR water segmenter | Sen1Floods11 (Sentinel-1) | **0.63 water IoU** (Otsu 0.21); 0.69 on held-out Bolivia | `sar_segment`, cross-sensor verifier |
| Qwen2-VL-2B + LoRA | BigEarthNet.txt (S1 + S2), Colab T4 | bench VQA **48.3%** (untuned 41.7%), yes/no **63.1%** (53.5%), caption CIDEr-D **0.249** (0.006) | `SATQUERY_VLM_BACKEND=qwen` |

The weights live in `models/` (`landcover_resnet18.pt`, `sar_water_unet.pt`). Install CPU PyTorch to use them:

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

## Model configuration

```text
SATQUERY_VLM_BACKEND=auto   # default: trained models if models/*.pt exist, else MockBackend
SATQUERY_VLM_BACKEND=mock   # force the deterministic demo backend
SATQUERY_VLM_BACKEND=qwen   # Qwen2-VL (optionally with the BigEarthNet.txt LoRA adapter)
SATQUERY_MODELS_DIR=...     # where the .pt files live (default: <repo>/models)
```

The Qwen2-VL-2B LoRA fine-tune on BigEarthNet.txt needs a GPU. The pipeline is in `training/qwen/`
(Kaggle/Colab notebooks included). To use the resulting adapter:

```text
SATQUERY_VLM_BACKEND=qwen
QWEN_MODEL=Qwen/Qwen2-VL-2B-Instruct
QWEN_LORA_PATH=models\qwen2vl-ben-lora
```

Anthropic routing can be enabled with `ANTHROPIC_API_KEY`. If it is absent or a request fails, deterministic rule-based routing is used.

The "Real scene" sample (`samples/real_mosaic_s2.tif`) is built from held-out EuroSAT test tiles and
shows the trained model on real imagery. The other five samples are synthetic.

## API

- `POST /api/validate`
- `POST /api/query`
- `GET /api/jobs/{id}`
- `GET /api/results/{id}`
- `GET /api/results/{id}/report.pdf`
- `GET /api/results/{id}/trace.json`
- `GET /api/history`

Additional evidence/history endpoints:

- `GET /api/results/{id}/layers`
- `GET /api/results/{id}/layers/{layer_id}.png`
- `GET /api/results/{id}/bbox`
- `DELETE /api/results/{id}`
- `DELETE /api/history`

## Phase 6 environment variables

- `SATQUERY_DATA_DIR`: persistent data directory (default `data`).
- `SATQUERY_LIVE_IMAGERY=0`: disable the recent-imagery lookup (on by default).
- `SATQUERY_LIVE_MAX_AGE_DAYS`: how recent fetched imagery must be (default `30`).
- `SATQUERY_CLOUD_THRESHOLD`: optical cloud fraction at which SAR is preferred (default `0.4`).
- `SATQUERY_MAX_UPLOAD_MB`: maximum per-upload ZIP/file size (default `25` MB).
- `SATQUERY_MAX_FILES`: maximum direct or extracted raster count (default `10`).

## Imagery resolver priority

`resolve_imagery` tries these sources in order:

1. **Attached files.**
2. **Recent Sentinel imagery of the named place** (on by default). The place comes from the built-in
   city list or from geocoding ("...in Patna", "...near Kochi"). The newest Sentinel-1 radar and/or
   Sentinel-2 optical image of the last 30 days is fetched free from Microsoft Planetary Computer.
   Only a ~10 km window is read (a few MB, about 10-50 s). The answer always states the image date
   and age, e.g. "Based on Sentinel-1 radar from 2026-11-23 (4 days old)...". Imagery is recent,
   not live: Sentinel revisits every ~5-12 days.
3. **Local library** (`data/library/index.json`). Used if no place is named, or if the fetch
   fails (offline, timeout, nothing recent).
4. **Saved default region** (`data/settings.json`).
5. **Ask the user** for imagery.

For flood questions, a dry-season Sentinel-1 reference of the same area is also fetched, to separate
new water from permanent rivers and lakes (layers: *Permanent water*, *Water beyond dry season*).
Change questions skip step 2 because they need two dates. The trace records which source was used
and why the others were skipped.

## Modality and LoRA

Raster modality is detected from explicit GeoTIFF tags, band descriptions, raster
statistics, and filename only as the final fallback. Users may override Optical/SAR/
Before/After for each file in the upload card.

To use a Qwen LoRA adapter:

```text
SATQUERY_VLM_BACKEND=qwen
QWEN_MODEL=Qwen/Qwen2-VL-2B-Instruct
QWEN_LORA_PATH=C:\path\to\adapter
```

## Honest limitations

- The trained land-cover and SAR models are 10 m Sentinel models trained mostly on European data; accuracy on sub-metre Cartosat-2S / RISAT imagery over India is unmeasured.
- The land-cover model answers through tile classification (10 EuroSAT classes), not free-form language; open-ended questions get the dominant land cover.
- The land-cover model has no cloud class, so cloudy pixels are detected with the brightness/whiteness heuristic: mostly-cloudy tiles are excluded, partly cloudy tiles are filled from their clear pixels, and answers state the cloud share. With a SAR image attached, the SAR water map fills the cloud gap; without one, the answer suggests adding SAR. Thin or dark cloud the heuristic misses can still bias results.
- `MockBackend` (used only when the weights are missing or `SATQUERY_VLM_BACKEND=mock`) produces deterministic demo responses.
- Change analysis is baseline pixel differencing.
- SAR water analysis uses the trained U-Net; the Otsu baseline is still computed and reported for comparison.
- Cloud/shadow analysis uses brightness and whiteness heuristics.
- The Qwen2-VL LoRA was a short run (12,368 samples, about 11% of the planned subset, with SAR images for 54% of patches). Multiple-choice accuracy barely improved and grounding was not trained.
- Flood vs permanent water: for flood questions on real (>= 128 px) SAR, the app builds a dry-season reference (median of up to 3 Sentinel-1 scenes, Jan-May by default, `SATQUERY_DRY_MONTHS`) on the same pixel grid and applies log-ratio change detection (flood = water now, land in the dry season, darkened >= 3 dB, after 5x5 speckle smoothing). It cannot tell a flood disaster from normal post-monsoon high water, so answers say "flooding or seasonal high water". Thresholds (3 dB, -15 dB) are standard defaults, not tuned on Indian flood events.
- Recent-imagery answers depend on network access and Planetary Computer availability; on failure the app silently falls back to local imagery, as described in the trace.
- Job state and history are in-memory. Uploads and trace JSON persist under `data/`.
- The frontend evidence viewer is a presentation placeholder; real GeoTIFF rendering and a before/after swipe require a raster tiling integration.
- The evidence viewer uses server-rendered PNG overlays and is real raster evidence, but it is not a tiled GIS viewer.
- Change detection and cloud checking are still heuristic baselines and are flagged as demo mode in results.
