import { useCallback, useEffect, useRef, useState } from "react";
import { flushSync } from "react-dom";
import Globe from "./Globe";
import PlacePicker from "./PlacePicker";
import ResultView from "./ResultView";
import ResultCinema from "./ResultCinema";
import type { ProjectFn } from "./Globe";
import {
  getJob, getResult, Job, Place, Result, startQuery, startSample, uploadFiles, Validation,
} from "./api";
import {
  IconArrowRight, IconBuilding, IconCheck, IconClock, IconDatabase, IconHistory, IconLayers, IconMoon,
  IconPin, IconRadar, IconRiver, IconSatellite, IconShield, IconSun, IconUpload, IconWaves, IconX,
} from "./Icons";

type Screen = "intro" | "explore" | "analysing" | "result" | "failed" | "cinema";
type Theme = "light" | "dark";
type HistoryItem = { id: string; question: string; answer: string; place?: string };

const PHASES: Array<{ label: string; stages: string[] }> = [
  { label: "Job queued", stages: ["Queued", "Validating"] },
  { label: "Interpreting question", stages: ["Understanding question"] },
  { label: "Acquiring Sentinel imagery", stages: ["Finding imagery"] },
  { label: "Running models", stages: ["Running models", "Building multi-year time series", "Analysed"] },
  { label: "Verification", stages: ["Cross-checking sensors", "Building dry-season reference",
    "Separating flood from permanent water"] },
];

const QUESTIONS = [
  { Icon: IconWaves, text: "Which areas are flooded?", hint: "Radar vs dry-season reference" },
  { Icon: IconLayers, text: "Describe the land cover", hint: "Land-cover classification" },
  { Icon: IconRiver, text: "Is there a river here?", hint: "Water presence" },
  { Icon: IconBuilding, text: "Where is the built-up area?", hint: "Locate settlements" },
  { Icon: IconClock, text: "How has this area developed over the years?", hint: "Landsat 1990+ and Sentinel-2 2017+" },
];

const SAMPLES = [
  { kind: "real", title: "Sentinel-2 mosaic", sub: "Land cover · real imagery", question: "Where is the residential area?" },
  { kind: "flood", title: "Flood pair", sub: "Optical + SAR · synthetic", question: "Which areas are flooded?" },
  { kind: "change", title: "Urban change", sub: "Before / after · synthetic", question: "Has built-up area increased?" },
  { kind: "describe", title: "Cloudy scene", sub: "Cloud handling · synthetic", question: "Describe this image" },
];

const MIN_SCAN_MS = 3000;

function initialTheme(): Theme {
  try {
    const saved = localStorage.getItem("satquery-theme");
    if (saved === "light" || saved === "dark") return saved;
  } catch { /* private mode */ }
  return window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
}

/** Where the result's globe reveal should point: the picked place, or the analysed window. */
function targetFor(res: Result, picked: Place | null): Place | null {
  if (picked) return picked;
  const ts = res.trace.imagery?.timeseries as { bounds?: number[] } | undefined;
  const b = ts?.bounds;
  if (b && b.length === 4) {
    return { lat: (b[1] + b[3]) / 2, lon: (b[0] + b[2]) / 2, label: res.trace.imagery?.place || "Analysed area" };
  }
  return null;
}

function fmtTime(seconds: number) {
  return `${String(Math.floor(seconds / 60)).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}`;
}

export default function App() {
  const [theme, setTheme] = useState<Theme>(initialTheme);
  const [screen, setScreen] = useState<Screen>("intro");
  const [place, setPlace] = useState<Place | null>(null);
  const [question, setQuestion] = useState("");
  const [files, setFiles] = useState<File[]>([]);
  const [fileIds, setFileIds] = useState<string[]>([]);
  const [overrides, setOverrides] = useState<Record<string, string>>({});
  const [validation, setValidation] = useState<Validation | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [result, setResult] = useState<Result | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const [section, setSection] = useState<"none" | "upload" | "samples">("none");
  const [historyOpen, setHistoryOpen] = useState(false);
  const [toast, setToast] = useState("");
  const [cinemaTarget, setCinemaTarget] = useState<Place | null>(null);
  const projectRef = useRef<ProjectFn | null>(null);
  const registerProject = useCallback((fn: ProjectFn | null) => { projectRef.current = fn; }, []);
  const onProject = useCallback<ProjectFn>((x, y, v) => projectRef.current?.(x, y, v), []);
  const [history, setHistory] = useState<HistoryItem[]>(() => {
    try { return JSON.parse(localStorage.getItem("satquery-history") || "[]"); } catch { return []; }
  });
  const startedAt = useRef(0);
  const scanLabel = useRef("");

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem("satquery-theme", theme); } catch { /* ignore */ }
  }, [theme]);

  useEffect(() => {
    if (!toast) return;
    const t = window.setTimeout(() => setToast(""), 4500);
    return () => window.clearTimeout(t);
  }, [toast]);

  useEffect(() => {
    if (!jobId || screen !== "analysing") return;
    let cancelled = false;
    const timer = window.setInterval(async () => {
      setElapsed(Math.floor((Date.now() - startedAt.current) / 1000));
      const current = await getJob(jobId).catch(() => null);
      if (!current || cancelled) return;
      setJob(current);
      if (current.status === "failed") { window.clearInterval(timer); setScreen("failed"); }
      if (current.status === "done") {
        window.clearInterval(timer);
        const next = await getResult(jobId);
        const wait = Math.max(0, MIN_SCAN_MS - (Date.now() - startedAt.current));
        window.setTimeout(() => {
          if (cancelled || !next) return;
          setResult(next);
          const tgt = targetFor(next, place && !fileIds.length ? place : null);
          setCinemaTarget(tgt);
          setScreen(tgt ? "cinema" : "result");
          setHistory((items) => {
            const updated = [{ id: jobId, question: scanLabel.current, answer: next.answer,
              place: next.trace.imagery?.place || undefined }, ...items.filter((i) => i.id !== jobId)].slice(0, 12);
            try { localStorage.setItem("satquery-history", JSON.stringify(updated)); } catch { /* ignore */ }
            return updated;
          });
        }, wait);
      }
    }, 700);
    return () => { cancelled = true; window.clearInterval(timer); };
  }, [jobId, screen]); // eslint-disable-line react-hooks/exhaustive-deps

  function toggleTheme(event: React.MouseEvent) {
    const next: Theme = theme === "dark" ? "light" : "dark";
    const doc = document as Document & { startViewTransition?: (cb: () => void) => { ready: Promise<void> } };
    if (!doc.startViewTransition || window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      setTheme(next);
      return;
    }
    const x = event.clientX;
    const y = event.clientY;
    const radius = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y));
    doc.startViewTransition(() => { flushSync(() => setTheme(next)); }).ready.then(() => {
      document.documentElement.animate(
        { clipPath: [`circle(0px at ${x}px ${y}px)`, `circle(${radius}px at ${x}px ${y}px)`] },
        { duration: 500, easing: "cubic-bezier(.4,0,.2,1)", pseudoElement: "::view-transition-new(root)" },
      );
    });
  }

  function beginScan(id: string, label: string) {
    scanLabel.current = label;
    startedAt.current = Date.now();
    setElapsed(0);
    setJob(null);
    setResult(null);
    setJobId(id);
    setScreen("analysing");
    window.scrollTo({ top: 0 });
  }

  async function analyse(text = question) {
    if (!text.trim()) { setToast("Select or type a question first."); return; }
    if (!place && !fileIds.length) setToast("No location selected — using the local image library.");
    try {
      beginScan(await startQuery(text.trim(), fileIds, overrides, place), text.trim());
    } catch (error) {
      setToast(error instanceof Error ? error.message : "Could not start the analysis.");
    }
  }

  async function runSample(kind: string, sampleQuestion: string) {
    try {
      const data = await startSample(kind);
      setQuestion(sampleQuestion);
      setFiles([]); setFileIds([]); setValidation(null); setPlace(null);
      beginScan(data.job_id, sampleQuestion);
    } catch (error) {
      setToast(error instanceof Error ? error.message : "Could not start the sample.");
    }
  }

  async function onUpload(selected: File[]) {
    setFiles(selected); setOverrides({}); setValidation(null); setFileIds([]);
    if (!selected.length) return;
    try {
      const data = await uploadFiles(selected);
      setFileIds(data.file_ids);
      setValidation(data.validation);
    } catch (error) {
      setToast(error instanceof Error ? error.message : "Upload failed.");
    }
  }

  function reopen(item: HistoryItem) {
    setHistoryOpen(false);
    getResult(item.id).then((res) => {
      if (!res) { setToast("That result is no longer available."); return; }
      const tgt = targetFor(res, null);
      setJobId(item.id); setResult(res); setCinemaTarget(tgt); setScreen(tgt ? "cinema" : "result");
    });
  }

  // Shareable links: ?result=<job id> opens that result directly.
  useEffect(() => {
    const id = new URLSearchParams(window.location.search).get("result");
    if (id && /^[a-f0-9]{32}$/.test(id)) reopen({ id, question: "" } as HistoryItem);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  function goExplore(withSamples = false) {
    setSection(withSamples ? "samples" : section);
    setScreen("explore");
    window.scrollTo({ top: 0 });
  }

  const phaseIndex = Math.max(0, PHASES.findIndex((p) => p.stages.some((st) => (job?.stage || "Queued").startsWith(st))));
  const scanTarget = place && !fileIds.length ? place : null;
  const overlayNav = screen === "intro" || screen === "analysing" || screen === "cinema";
  const globeStage = screen === "analysing" || (screen === "cinema" && !!cinemaTarget);

  return (
    <div className={`app screen-${screen}`}>
      <header className={`nav ${overlayNav ? "nav-overlay" : ""}`}>
        <div className="nav-inner">
          <button className="wordmark" onClick={() => setScreen("intro")}>
            <IconSatellite size={20} /><span>SatQuery</span><em>AI</em>
          </button>
          <nav aria-label="Primary">
            <button className={screen === "explore" ? "current" : ""} onClick={() => goExplore()}>Analyse</button>
            <button onClick={() => setHistoryOpen(!historyOpen)}>
              History{history.length > 0 && <span className="badge">{history.length}</span>}
            </button>
            <a href="#capabilities" onClick={() => setScreen("intro")}>Capabilities</a>
          </nav>
          <button className="icon-btn" onClick={toggleTheme} title={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
            aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}>
            {theme === "dark" ? <IconSun /> : <IconMoon />}
          </button>
        </div>
      </header>

      {screen === "intro" && (
        <>
          <section className="hero">
            <Globe mode="hero" className="hero-globe" />
            <div className="hero-shade" />
            <div className="hero-content">
              <p className="overline">Earth observation · Sentinel-1 SAR · Sentinel-2 optical</p>
              <h1>Satellite answers for any place on Earth.</h1>
              <p className="lede">
                Select a location and ask a question in plain language. SatQuery retrieves the most recent
                Copernicus imagery, runs trained remote-sensing models and verifies the result across
                radar and optical sensors.
              </p>
              <div className="hero-actions">
                <button className="btn btn-primary btn-lg" onClick={() => goExplore()}>
                  Start an analysis <IconArrowRight size={18} />
                </button>
                <button className="btn btn-outline-light btn-lg" onClick={() => goExplore(true)}>Explore sample data</button>
              </div>
            </div>
            <dl className="hero-stats">
              <div><dt>Revisit</dt><dd>5–12 days</dd></div>
              <div><dt>Resolution</dt><dd>10 m</dd></div>
              <div><dt>Sensors</dt><dd>SAR + optical</dd></div>
              <div><dt>Models</dt><dd>3 trained</dd></div>
            </dl>
            <p className="hero-caption">Sentinel-1 · C-band SAR · sun-synchronous orbit</p>
          </section>

          <section className="section">
            <div className="container">
              <p className="overline">How it works</p>
              <h2 className="section-title">From a question to a verified answer.</h2>
              <div className="steps-grid">
                {[
                  { Icon: IconPin, title: "Select a location", text: "Search for a place or click the map. Analysis covers a 10 × 10 km window." },
                  { Icon: IconSatellite, title: "Imagery is acquired", text: "The newest Sentinel-1 and Sentinel-2 scenes are fetched; only the window is read." },
                  { Icon: IconRadar, title: "Models run", text: "Land-cover classification, SAR water segmentation and change detection." },
                  { Icon: IconShield, title: "Sensors are cross-checked", text: "Optical and radar evidence are compared; cloud and disagreement are explained." },
                ].map(({ Icon, title, text }, i) => (
                  <article key={title} className="step-card">
                    <span className="step-index">0{i + 1}</span>
                    <Icon size={22} />
                    <h3>{title}</h3>
                    <p>{text}</p>
                  </article>
                ))}
              </div>
            </div>
          </section>

          <section className="section section-alt" id="capabilities">
            <div className="container two-col">
              <div>
                <p className="overline">Capabilities</p>
                <h2 className="section-title">Built for analysts, not GIS specialists.</h2>
                <p className="muted">Every answer states its data source, acquisition date, models used and
                  confidence, with a full execution trace and a downloadable report.</p>
              </div>
              <ul className="capability-list">
                <li><IconWaves /><div><strong>Flood mapping</strong><span>Radar water compared with a dry-season reference to separate flooding from permanent rivers.</span></div></li>
                <li><IconLayers /><div><strong>Land cover</strong><span>ResNet-18 fine-tuned on EuroSAT · 97.6% test accuracy.</span></div></li>
                <li><IconRiver /><div><strong>SAR water segmentation</strong><span>U-Net trained on Sen1Floods11 · water IoU 0.63 (Otsu baseline 0.21).</span></div></li>
                <li><IconShield /><div><strong>Cross-sensor verification</strong><span>Radar sees through cloud; disagreements are diagnosed, not hidden.</span></div></li>
              </ul>
            </div>
          </section>

          <footer className="footer">
            <div className="container footer-inner">
              <span>SatQuery AI · Capstone project</span>
              <span>Imagery: Copernicus Sentinel data (ESA) via Microsoft Planetary Computer.
                Earth textures: NASA Blue Marble / Solar System Scope (CC BY 4.0). Basemap: Esri.</span>
            </div>
          </footer>
        </>
      )}

      {screen === "explore" && (
        <main className="workspace">
          <aside className="sidebar">
            <div className="sidebar-block">
              <div className="block-head"><span className="block-num">01</span><h3>Location</h3></div>
              {place ? (
                <div className="location-card">
                  <IconPin size={16} />
                  <div><strong>{place.label}</strong><span className="mono">{place.lat.toFixed(4)}, {place.lon.toFixed(4)} · 10 × 10 km</span></div>
                  <button className="icon-btn sm" aria-label="Clear location" onClick={() => setPlace(null)}><IconX size={14} /></button>
                </div>
              ) : (
                <p className="muted small">{fileIds.length ? "Using your uploaded imagery." : "Search or click on the map to set the analysis window."}</p>
              )}
            </div>

            <div className="sidebar-block">
              <div className="block-head"><span className="block-num">02</span><h3>Question</h3></div>
              <input className="field" value={question} onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && analyse()} placeholder="Type a question…" aria-label="Your question" />
              <ul className="preset-list">
                {QUESTIONS.map(({ Icon, text, hint }) => (
                  <li key={text}>
                    <button className={question === text ? "active" : ""} onClick={() => setQuestion(text)}>
                      <Icon size={16} /><span><strong>{text}</strong><small>{hint}</small></span>
                      {question === text && <IconCheck size={16} />}
                    </button>
                  </li>
                ))}
              </ul>
            </div>

            <div className="sidebar-block">
              <div className="block-head"><span className="block-num">03</span><h3>Run</h3></div>
              <button className="btn btn-primary btn-block" disabled={!question.trim()} onClick={() => analyse()}>
                Run analysis{place ? ` · ${place.label.split(",")[0]}` : ""} <IconArrowRight size={16} />
              </button>
              <p className="note"><IconClock size={14} /> Imagery is typically 2–12 days old. Flood queries take about a minute.</p>
            </div>

            <div className="sidebar-block collapsible">
              <button className="collapse-head" aria-expanded={section === "upload"} onClick={() => setSection(section === "upload" ? "none" : "upload")}>
                <IconUpload size={16} /> Use your own imagery {files.length > 0 && <span className="badge">{files.length}</span>}
              </button>
              {section === "upload" && (
                <div className="collapse-body">
                  <label className="dropzone">
                    <input type="file" multiple accept=".tif,.tiff,.zip" onChange={(e) => onUpload(Array.from(e.target.files || []))} />
                    <IconUpload size={20} /><strong>Drop GeoTIFF files</strong><small>Optical, SAR or a before/after pair · ZIP supported</small>
                  </label>
                  {files.map((file, index) => (
                    <label className="file-row" key={`${file.name}-${index}`}>
                      <span>{file.name}</span>
                      <select aria-label={`Type of ${file.name}`} value={overrides[fileIds[index]] || ""}
                        onChange={(e) => setOverrides((c) => ({ ...c, [fileIds[index]]: e.target.value }))}>
                        <option value="">Auto-detect</option><option value="Optical">Optical</option>
                        <option value="SAR">SAR</option><option value="Before">Before</option><option value="After">After</option>
                      </select>
                    </label>
                  ))}
                  {validation && (
                    <div className={`status-line ${validation.status}`}>
                      <strong>{validation.status === "green" ? "Input check passed" : validation.status === "amber" ? "Review recommended" : "Input rejected"}</strong>
                      {validation.issues.map((issue) => <span key={issue.code}>{issue.message}</span>)}
                    </div>
                  )}
                  {files.length > 0 && <button className="btn btn-ghost btn-sm" onClick={() => onUpload([])}>Remove files</button>}
                </div>
              )}
            </div>

            <div className="sidebar-block collapsible">
              <button className="collapse-head" aria-expanded={section === "samples"} onClick={() => setSection(section === "samples" ? "none" : "samples")}>
                <IconDatabase size={16} /> Sample datasets
              </button>
              {section === "samples" && (
                <ul className="sample-list collapse-body">
                  {SAMPLES.map((s) => (
                    <li key={s.kind}>
                      <button onClick={() => runSample(s.kind, s.question)}>
                        <span className={`sample-thumb t-${s.kind}`} />
                        <span><strong>{s.title}</strong><small>{s.sub}</small></span>
                        <IconArrowRight size={14} />
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </aside>
          <section className="map-pane">
            <PlacePicker theme={theme} place={place} onChange={setPlace} />
          </section>
        </main>
      )}

      {globeStage && (
        <section className={`scan ${screen === "cinema" ? "is-cinema" : ""}`}>
          <Globe mode={screen === "cinema" ? "focus" : scanTarget ? "scan" : "hero"}
            target={screen === "cinema" ? cinemaTarget : scanTarget} className="scan-globe" onProject={onProject} />
          {screen === "cinema" && result && jobId && cinemaTarget && (
            <ResultCinema result={result} jobId={jobId} target={cinemaTarget} registerProject={registerProject}
              onReport={() => { setScreen("result"); window.scrollTo({ top: 0 }); }} onNew={() => setScreen("explore")} />
          )}
          {screen === "analysing" && <>
          <div className="scan-status mono"><span className="live-dot" /> Processing · {fmtTime(elapsed)}</div>
          <div className="scan-panel">
            <p className="overline">Analysis in progress</p>
            <h2>{scanTarget ? scanTarget.label : fileIds.length ? "Uploaded imagery" : "Place named in your question"}</h2>
            <p className="scan-q">{scanLabel.current}</p>
            <ol className="phase-list">
              {PHASES.map((phase, index) => {
                const state = index < phaseIndex ? "done" : index === phaseIndex ? "active" : "todo";
                return (
                  <li key={phase.label} className={state}>
                    <span className="phase-mark">{state === "done" && <IconCheck size={12} />}</span>
                    <span className="phase-label">{phase.label}</span>
                    <span className="phase-state mono">{state === "done" ? "done" : state === "active" ? (job?.stage && index > 0 ? job.stage.toLowerCase() : "running") : ""}</span>
                  </li>
                );
              })}
            </ol>
            <div className="progress"><span style={{ width: `${((phaseIndex + 0.5) / PHASES.length) * 100}%` }} /></div>
            {scanTarget && (
              <dl className="telemetry mono">
                <div><dt>LAT</dt><dd>{scanTarget.lat.toFixed(4)}</dd></div>
                <div><dt>LON</dt><dd>{scanTarget.lon.toFixed(4)}</dd></div>
                <div><dt>WINDOW</dt><dd>10 km</dd></div>
              </dl>
            )}
            <button className="btn btn-outline-light btn-sm" onClick={() => setScreen("explore")}>Back to map</button>
          </div>
          </>}
        </section>
      )}

      {screen === "result" && result && jobId && (
        <main className="page">
          <ResultView result={result} jobId={jobId} onNew={() => setScreen("explore")} onToast={setToast}
            onGlobe={cinemaTarget ? () => setScreen("cinema") : undefined} />
        </main>
      )}

      {screen === "failed" && (
        <main className="page">
          <section className="empty-state">
            <p className="overline">Analysis failed</p>
            <h1>The analysis could not be completed</h1>
            <p className="muted">{job?.error || "Please try again or provide a readable image."}</p>
            <button className="btn btn-primary" onClick={() => setScreen("explore")}>Back to map</button>
          </section>
        </main>
      )}

      {historyOpen && (
        <>
          <div className="scrim" onClick={() => setHistoryOpen(false)} />
          <aside className="drawer" aria-label="History">
            <div className="drawer-head">
              <h3><IconHistory size={18} /> Recent analyses</h3>
              <button className="icon-btn sm" aria-label="Close" onClick={() => setHistoryOpen(false)}><IconX size={16} /></button>
            </div>
            {history.length === 0 ? <p className="muted small">No analyses yet.</p> : (
              <ul className="history-list">
                {history.map((item) => (
                  <li key={item.id}>
                    <button onClick={() => reopen(item)}>
                      <strong>{item.question}</strong>
                      {item.place && <span className="mono small muted">{item.place}</span>}
                      <span className="small muted clamp">{item.answer}</span>
                    </button>
                  </li>
                ))}
              </ul>
            )}
            {history.length > 0 && (
              <button className="btn btn-ghost btn-sm" onClick={() => {
                setHistory([]);
                try { localStorage.removeItem("satquery-history"); } catch { /* ignore */ }
              }}>Clear history</button>
            )}
          </aside>
        </>
      )}

      {toast && <div className="toast" role="status">{toast}<button className="icon-btn sm" aria-label="Dismiss" onClick={() => setToast("")}><IconX size={14} /></button></div>}
    </div>
  );
}
