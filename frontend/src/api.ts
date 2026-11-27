export const API = "http://127.0.0.1:8000";

export type Place = { lat: number; lon: number; label: string };

export type Validation = {
  status: "green" | "amber" | "red";
  pair_type: string;
  rasters: Array<{ kind: string; crs: string | null; resolution_m: number | null; date: string | null }>;
  compatible: boolean;
  issues: Array<{ level: string; code: string; message: string; fix?: string }>;
  profiles?: Array<{ kind: string; confidence: number; evidence: string }>;
};

export type Job = {
  id: string;
  status: "queued" | "running" | "done" | "failed";
  stage: string;
  question?: string;
  error?: string;
};

export type TraceStep = { tool: string; params: object; result: object; duration_ms: number };

export type Imagery = {
  source?: string;
  place?: string | null;
  acquired?: Record<string, string> | null;
  resolver_notes?: string[];
  files?: string[];
  profiles?: Array<{ file: string; detected_kind: string; evidence: string }>;
  dry_season_reference?: { season: string; dates: string[] };
  timeseries?: { bounds?: number[] };
};

export type Result = {
  answer: string;
  confidence: number;
  demo_mode: boolean;
  models?: string[];
  verifier: { verdict: string; trusted_source: string; reason: string };
  trace: { query?: string; task?: string; steps?: TraceStep[]; imagery?: Imagery };
  trace_url: string;
};

async function json<T>(response: Response, message: string): Promise<T> {
  if (!response.ok) throw new Error(message);
  return response.json() as Promise<T>;
}

export async function searchPlaces(q: string): Promise<Place[]> {
  const response = await fetch(`${API}/api/geocode?q=${encodeURIComponent(q)}`);
  const data = await json<{ results: Place[] }>(response, "Place search failed.");
  return data.results;
}

export async function reverseGeocode(lat: number, lon: number): Promise<string> {
  try {
    const response = await fetch(`${API}/api/reverse?lat=${lat}&lon=${lon}`);
    const data = await json<{ label: string }>(response, "");
    return data.label;
  } catch {
    return `${lat.toFixed(3)}, ${lon.toFixed(3)}`;
  }
}

export async function startQuery(question: string, fileIds: string[],
  overrides: Record<string, string>, place: Place | null): Promise<string> {
  const response = await fetch(`${API}/api/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question, file_ids: fileIds, overrides,
      location: place && !fileIds.length ? place : null,
    }),
  });
  const data = await json<{ job_id: string }>(response, "Could not start the analysis.");
  return data.job_id;
}

export async function startSample(kind: string): Promise<{ job_id: string; file_ids: string[] }> {
  const response = await fetch(`${API}/api/samples/${kind}`, { method: "POST" });
  return json(response, "Could not prepare the bundled sample.");
}

export async function uploadFiles(files: File[]): Promise<{ file_ids: string[]; validation: Validation }> {
  const body = new FormData();
  files.forEach((file) => body.append("files", file));
  const response = await fetch(`${API}/api/validate`, { method: "POST", body });
  return json(response, "The upload could not be checked.");
}

export async function getJob(id: string): Promise<Job | null> {
  const response = await fetch(`${API}/api/jobs/${id}`);
  return response.ok ? response.json() : null;
}

export async function getResult(id: string): Promise<Result | null> {
  const response = await fetch(`${API}/api/results/${id}`);
  return response.status === 200 ? response.json() : null;
}

export type TimeseriesYear = {
  year: number; sensor: string; collection: string; scene_dates: string[]; resolution_m: number;
  valid_fraction: number; shares: Record<string, number>; model_built_up: number | null;
  confidence: string; frame_url: string | null;
};
export type Timeseries = {
  statement: string; years: TimeseriesYear[]; skipped: Array<Record<string, unknown>>;
  stats: Record<string, Record<string, number | string>>;
  hotspots: Record<string, { from: number; to: number; fraction: number; url: string }>;
  bounds: [number, number, number, number]; method: string;
  changes?: Changes;
};
export type Chip = { year: number; date: string; sensor: string; resolution_m: number; url: string };
export type ChangeEvent = {
  id: number; category: string; label: string; era: "sentinel2" | "landsat"; year: number;
  before_year: number; after_year: number; area_ha: number; length_m: number | null;
  confidence: string; model_confirmed: boolean | null; centroid: [number, number];
  bounds?: [number, number, number, number];
  chips?: { before?: Chip; after?: Chip; outline?: { url: string } };
};
export type Changes = {
  statement: string; events: ChangeEvent[]; focus: string[]; map_url?: string;
  totals: Record<string, Record<string, { count: number; area_ha: number; years: number[]; sites_1ha?: number }>>;
  categories: Record<string, { label: string; colour: string }>;
};

export async function getTimeseries(id: string): Promise<Timeseries> {
  const response = await fetch(`${API}/api/results/${id}/timeseries`);
  return json(response, "Could not load the time series.");
}
