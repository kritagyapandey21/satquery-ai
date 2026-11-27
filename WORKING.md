# SatQuery AI — Working and File-by-File Explanation

## 1. What the project does

SatQuery AI is a web application for asking plain-language questions about
satellite imagery. The user can upload one or more GeoTIFF/TIFF files, select an
offline sample, ask a question, and receive:

- a routed task (`vqa`, `caption`, `ground`, `change`, or `cross_modal`);
- a specialist result from a mock VLM or a simple raster-analysis baseline;
- a confidence score and, when possible, optical/SAR verification;
- an auditable execution trace in JSON; and
- a downloadable PDF report.

The current repository is a demo-oriented implementation. The project report
describes the intended future system, including fine-tuning and online imagery
resolution, but those parts are not implemented here.

## 2. End-to-end working

1. The React frontend collects a question and optional files.
2. `POST /api/validate` stores uploaded bytes under `data/uploads/`, assigns
   opaque file IDs, and validates raster readability, CRS, dimensions, type,
   dates, and pair overlap.
3. `POST /api/query` creates an in-memory background job.
4. A thread-pool worker resolves the file IDs and calls `run_pipeline`.
5. The router first tries Anthropic only when `ANTHROPIC_API_KEY` exists;
   otherwise it uses deterministic keyword rules.
6. The pipeline selects an optical file and/or SAR file based mainly on the
   filename, runs the task-specific tool, and records each timed step.
7. For an optical/SAR pair, the pipeline runs VQA, SAR segmentation, cloud
   checking, and the cross-sensor verifier.
8. The completed trace is persisted under `data/traces/{job_id}.json`; the
   result remains in memory.
9. The frontend polls `GET /api/jobs/{id}` every 700 ms and then fetches
   `GET /api/results/{id}`.
10. The result screen exposes the trace, a PDF endpoint, and the JSON trace
    download.

## 3. Backend files

### `backend/pyproject.toml`

Defines the `satquery-ai` Python package, Python `>=3.11`, runtime
dependencies, optional test dependencies, and pytest discovery. Runtime
dependencies cover FastAPI/Uvicorn, GeoTIFF access through Rasterio, numerical
and image processing, Pydantic models, PDF generation, and multipart uploads.

### `backend/Dockerfile`

Builds a Python 3.11 slim image, installs GDAL build support, copies the
backend package and dependency manifest, installs the package, and starts
Uvicorn on port 8000. It does not copy the repository's `data/` directory;
Docker Compose mounts that directory at runtime.

### `backend/satquery/__init__.py`

Marks `satquery` as a Python package. It intentionally contains no runtime
logic.

### `backend/satquery/models.py`

Contains the shared Pydantic schemas:

- `ToolResult`: structured tool data, human-readable statement, and demo flag.
- `RouterResult`: routing task, optional place/date information, normalized
  question, and optional clarification.
- `TraceStep`: tool name, parameters, structured result, and duration.
- `VerificationResult`: verdict, trusted source, reason, and confidence.
- `TraceRecord`: query, task, imagery metadata, steps, and final result.

These models are the contract between tools, orchestration, API responses, and
trace/PDF generation.

### `backend/satquery/app.py`

Creates the FastAPI application and enables CORS for the two local frontend
origins. It defines:

- `GET /api/health`: returns an `ok` status and phase number.
- `POST /api/validate`: saves uploaded files and validates them.
- `POST /api/query`: creates a background analysis job.
- `POST /api/samples/{kind}`: loads the bundled flood, change, or caption
  sample and creates a job.
- `GET /api/jobs/{job_id}`: returns safe job status and partial trace data.
- `GET /api/results/{job_id}`: returns the result or HTTP 202 while running.
- `GET /api/results/{job_id}/trace.json`: downloads a persisted trace.
- `GET /api/results/{job_id}/report.pdf`: builds and downloads a PDF.
- `GET /api/history`: returns completed in-memory jobs.

`QueryRequest` requires a non-empty question and accepts file IDs. Unknown jobs
return friendly 404 JSON responses.

### `backend/satquery/jobs.py`

Owns upload persistence and in-memory job orchestration. Uploads receive a UUID
file ID and a sanitized filename under `data/uploads/`. Jobs are stored in
`_jobs`, file records in `_files`, and work is submitted to a two-worker
`ThreadPoolExecutor`.

The worker transitions through queued/running/done or failed states, runs the
pipeline, publishes a partial trace, writes the final trace, and stores the
result. Locks protect shared dictionaries. Job and file indexes are not
reloaded after a process restart, so persisted uploads/traces outlive the
in-memory references but are not automatically discoverable.

### `backend/satquery/validation.py`

Reads raster metadata with Rasterio and returns structured validation issues.
Raster kind is inferred from filenames (`sar`, `vv`, `vh`, `before`, `after`)
or, as a fallback, from band count. Dates are extracted from eight-digit
filename tokens.

For pairs, it checks CRS consistency and calculates intersection-over-union
overlap, transforming bounds when CRS values differ. Less than 50% overlap is
red; overlap that cannot be checked is amber; otherwise the pair is green.
Unreadable files are reported as `UNREADABLE` rather than stopping validation
of the remaining files.

The estimated resolution is metres for projected CRS values and an approximate
degree-to-metre conversion for geographic CRS values.

### `backend/satquery/router.py`

Implements two routing paths. `rule_based_route` uses explicit keywords:
flood/SAR/both for cross-modal work, before/after/change terms for change,
location terms for grounding, and describe/caption terms for captioning.
Other non-empty questions become VQA. It also extracts year/date-like tokens and
asks for clarification when the question is shorter than eight characters.

`anthropic_route` sends a tool-calling request to Claude Haiku when an API key
is configured. HTTP, JSON, or value failures silently fall back to the local
rules. The local rules are therefore the safe offline behavior.

### `backend/satquery/pipeline.py`

`run_pipeline` is the central orchestration function. It creates a trace,
handles no-imagery and clarification cases, chooses optical/SAR paths by
filename, selects the configured model backend, and dispatches:

- `change`: before/after pixel-difference baseline;
- `caption`: VLM captioning;
- `ground`: VLM region grounding;
- optical + SAR: VQA, SAR water segmentation, cloud check, then verification;
- `cross_modal` with one file: SAR segmentation when SAR exists, otherwise VQA;
- ordinary optical questions: VQA.

Every tool call uses `timed_step`. The final response always includes an
answer, confidence, demo flag, and either a verifier result or a
single-sensor explanation.

### `backend/satquery/backends.py`

Defines the `ModelBackend` interface for VQA, captioning, and grounding.

`MockBackend` is the default deterministic offline implementation. It profiles
basic raster means, returns canned answers, and uses a fixed central bounding
box for grounding. All mock responses are marked `demo_mode`.

`QwenVLBackend` is an optional Hugging Face Qwen2-VL integration. It lazily
loads the model and processor, optionally applies a LoRA adapter, and sends
converted RGB images through the chat template. It requires optional
`transformers`, `peft`, and model-runtime dependencies. `get_model_backend`
selects it only for Qwen-like backend names; every other value selects the
mock backend.

### `backend/satquery/tools.py`

Contains specialist analysis wrappers and baselines:

- `vlm_vqa`, `vlm_caption`, and `vlm_ground` normalize backend output into
  `ToolResult`.
- `change_analyse` reads both rasters, aligns channel count and approximate
  shape, thresholds the top 20% of absolute pixel differences, and returns a
  change fraction and mask.
- `sar_segment` treats values as dB unless the 99th percentile suggests linear
  values, applies Otsu thresholding, and estimates a dominant quadrant for dark
  likely-water pixels.
- `cloud_check` uses brightness and RGB channel spread for cloud/shadow
  heuristics, with a grayscale fallback.

These are deliberately simple demo baselines, not trained remote-sensing
models.

### `backend/satquery/verifier.py`

Compares optical text evidence with SAR water fraction. A SAR fraction of at
least 5% means SAR indicates water. If the sources agree, both are trusted. If
they disagree and cloud fraction is at least 20%, SAR is trusted. Otherwise,
the higher-confidence source is selected only when it leads by more than 0.1;
near ties produce a low-confidence disagreement verdict.

### `backend/satquery/trace.py`

Provides `timed_step`, which measures an operation, serializes Pydantic/dict
results, and creates a `TraceStep` with a minimum duration of 1 ms. `write_trace`
serializes a complete `TraceRecord` as indented UTF-8 JSON.

### `backend/satquery/report.py`

Builds a self-contained A4 PDF with ReportLab. It includes the query, task,
answer, confidence, verifier verdict/source/reason, demo warning, imagery
source/files, and a compact execution-trace table.

## 4. Frontend files

### `frontend/package.json`

Defines the Vite/React/TypeScript application. `npm run dev` starts the
development server, `npm run build` runs TypeScript build mode followed by the
Vite production build, and `npm run preview` serves the production output.

### `frontend/index.html`

Provides the browser document shell, viewport/theme metadata, page title, root
element, and the `/src/main.tsx` module entry point.

### `frontend/tsconfig.json`

Enables strict TypeScript checking, ES2022/DOM libraries, React JSX transform,
Bundler module resolution, and no emitted JavaScript. Only `src` is included.

### `frontend/src/main.tsx`

Bootstraps React into `#root`, imports global styles, and renders `App` inside
`React.StrictMode`.

### `frontend/src/App.tsx`

Implements the complete single-page interface and its state:

- light/dark theme toggle;
- question input and example chips;
- multi-file upload and validation display;
- flood/change/describe sample buttons;
- 700 ms job polling;
- progress stages and failure state;
- answer/confidence/verifier presentation;
- placeholder evidence viewer with opacity and layer controls;
- execution trace JSON copy;
- PDF/JSON download links; and
- browser-local history of the last eight completed queries.

The visual evidence map is intentionally a presentation placeholder. It does
not render the actual GeoTIFF or analysis masks.

### `frontend/src/styles.css`

Defines the responsive visual system: light/dark variables, layout cards,
upload and validation states, progress UI, result cards, placeholder map,
history panel, toast notifications, focus outlines, mobile layout, and reduced
motion behavior.

### `frontend/src/vite-env.d.ts`

Provides Vite's TypeScript client-environment declarations. It contains no
application behavior.

## 5. Sample generation and configuration

### `samples/generate_samples.py`

Creates five 64×64 synthetic GeoTIFFs in EPSG:4326:

- flood SAR: a low-backscatter dark region;
- flood optical: RGB scene with a bright/cloudy lower section;
- urban before/after: a changed rectangular area;
- cloudy optical: a bright cloudy rectangle.

It also creates small PNG previews under `frontend/public/samples`. The
GeoTIFFs use a shared transform and store `SATQUERY_KIND` tags.

### `.env.example`

Documents optional Anthropic routing, the disabled online STAC flag, the Qwen
model name, and an optional LoRA path. The file intentionally contains no
secret value.

### `docker-compose.yml`

Runs the backend on port 8000 and a Node 22 frontend on port 5173. The backend
receives `data/` and read-only `samples/` mounts plus model/router environment
variables. The frontend installs dependencies at container start and depends on
the backend service.

## 6. Tests

### `tests/test_validation.py`

Creates temporary GeoTIFFs and verifies readable single rasters, invalid-file
red status, CRS mismatch detection, and compatible pair overlap.

### `tests/test_phase2.py`

Tests the SAR Otsu water baseline, cloud detection, all verifier decision-table
branches, local router keyword rules, trace writing, and end-to-end caption,
grounding, change, cross-modal, and ordinary VQA pipeline cases.

### `tests/test_phase5.py`

Checks that generated reports are valid non-trivial PDFs, unknown report jobs
return a friendly 404, and history returns a list.

### `tests/test_api_jobs.py`

Exercises upload validation, job creation, polling to completion, result
retrieval, trace download, health/job lifecycle behavior, and unknown-job error
handling through FastAPI's `TestClient`.

## 7. Data and generated artifacts

### `data/library/index.json`

Is an empty local imagery-library index. It explicitly states that Phase 5 has
not connected it to the resolver.

### `data/traces/*.json`

There are 20 persisted trace examples. They cover caption, VQA, grounding,
change, and cross-modal requests. The cross-modal traces include the expected
`vlm_vqa`, `sar_segment`, `cloud_check`, and `cross_modal_verifier` sequence;
single-tool traces represent simpler or incomplete earlier runs. Each file
uses the `TraceRecord` JSON shape.

### `data/uploads/*.tif`

There are 20 persisted uploaded 64×64 GeoTIFFs. The uploaded set contains
single-band float32 SAR-like rasters and three-band uint8 optical-like rasters,
all observed with EPSG:4326 bounds covering approximately 78.000–78.064 east
and 22.936–23.000 north. Filenames with sample names preserve their source
meaning; UUID-only names are resolved through the in-memory file registry.

### `samples/*.tif`

These are the five generated demo rasters described above. They are the files
used by the sample endpoint and the end-to-end pipeline tests.

### `frontend/public/samples/*.png`

Five tiny generated preview images correspond to the sample rasters. They are
available as static assets but the current result viewer uses a CSS mock map
instead of loading them.

### `SatQuery AI — Project Report and Build Plan.pdf`

This is an 18-page project report and future build plan. It describes the
intended ISRO/SAC problem, BigEarthNet-based adaptation, Qwen2-VL LoRA
fine-tuning, specialist tools, five-stage architecture, cross-sensor
verification, benchmark evaluation, and limitations. Its own status statement
is that it is a plan with no trained model or measured result yet; the current
repository therefore implements the safe mock/baseline path rather than the
planned trained system.

## 8. Packaging metadata

The generated `backend/satquery_ai.egg-info/` files mirror package metadata:

- `PKG-INFO` records package name/version, Python requirement, and runtime
  dependencies.
- `requires.txt` lists runtime and test extras.
- `SOURCES.txt` lists the files included in the generated source distribution.
- `top_level.txt` identifies `satquery` as the top-level package.
- `dependency_links.txt` is empty because there are no custom dependency URLs.

## 9. Important current limitations

- Job state, file-ID mappings, and history are in memory.
- Uploaded files and traces persist, but their indexes are not restored on
  restart.
- The frontend evidence viewer does not render real geospatial imagery.
- Change analysis, cloud detection, SAR water detection, and mock VLM outputs
  are baselines/placeholders.
- Qwen is optional and has not been benchmarked or fine-tuned in this build.
- Online STAC/Nominatim imagery resolution is not implemented.
- `data/library/index.json` is not connected to an imagery resolver.
- The upload UI advertises ZIP/PNG/JPEG options, while backend validation is
  centered on Rasterio-readable GeoTIFF/TIFF inputs.

## 10. Normal local run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .\backend[test]
.\.venv\Scripts\python.exe samples\generate_samples.py
cd frontend
npm.cmd install
.\node_modules\.bin\vite.cmd
```

In another terminal, from the project root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn satquery.app:app `
  --app-dir backend --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:5173`. Run the backend tests with:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests
```
