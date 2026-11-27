import { useEffect, useState } from "react";
import EvidenceViewer from "./EvidenceViewer";
import TrendView from "./TrendView";
import { API, Result } from "./api";
import { IconArrowLeft, IconCheck, IconClock, IconFile, IconPin, IconSatellite, IconShield } from "./Icons";

function useCountUp(target: number, ms = 900) {
  const [value, setValue] = useState(0);
  useEffect(() => {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) { setValue(target); return; }
    let raf = 0;
    const start = performance.now();
    const step = (now: number) => {
      const t = Math.min(1, (now - start) / ms);
      setValue(target * (1 - Math.pow(1 - t, 3)));
      if (t < 1) raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [target, ms]);
  return value;
}

function Confidence({ value }: { value: number }) {
  const shown = useCountUp(value);
  const r = 34;
  const c = 2 * Math.PI * r;
  const level = value >= 0.75 ? "High" : value >= 0.5 ? "Moderate" : "Low";
  return (
    <div className={`confidence lvl-${level.toLowerCase()}`}>
      <svg viewBox="0 0 80 80" role="img" aria-label={`Confidence ${Math.round(value * 100)} percent`}>
        <circle className="track" cx="40" cy="40" r={r} />
        <circle className="value" cx="40" cy="40" r={r} strokeDasharray={c} strokeDashoffset={c * (1 - shown)} />
      </svg>
      <div>
        <strong>{Math.round(shown * 100)}%</strong>
        <span>{level} confidence</span>
      </div>
    </div>
  );
}

const TOOL_NAMES: Record<string, string> = {
  vlm_vqa: "Land-cover model — question answering",
  vlm_caption: "Land-cover model — scene description",
  vlm_ground: "Land-cover model — region localisation",
  sar_segment: "SAR U-Net — water segmentation",
  cloud_check: "Optical cloud screening",
  cross_modal_verifier: "Optical / SAR cross-check",
  change_analyse: "Before / after change detection",
  dry_season_reference: "Dry-season SAR reference",
  flood_change: "Flood vs permanent water",
  development_timeseries: "Multi-year Landsat + Sentinel-2 time series",
};

type Props = { result: Result; jobId: string; onNew: () => void; onToast: (text: string) => void; onGlobe?: () => void };

export default function ResultView({ result, jobId, onNew, onToast, onGlobe }: Props) {
  const [tab, setTab] = useState("Processing steps");
  const imagery = result.trace.imagery || {};
  const steps = result.trace.steps || [];
  const acquired = Object.entries(imagery.acquired || {});
  const isTrend = result.trace.task === "trend";
  const total = steps.reduce((sum, s) => sum + s.duration_ms, 0) / 1000;

  if (result.verifier.verdict === "No imagery supplied") {
    return (
      <section className="empty-state fade">
        <p className="overline">No imagery</p>
        <h1>No satellite image is available for this request</h1>
        <p className="muted">{result.answer && result.answer.length < 220 ? result.answer
          : "Select a location on the map, name a city in your question, upload a GeoTIFF, or use a sample dataset."}</p>
        <button className="btn btn-primary" onClick={onNew}>Select a location</button>
      </section>
    );
  }

  return (
    <section className="report fade">
      <div className="report-head">
        <div>
          <button className="link-back" onClick={onNew}><IconArrowLeft size={16} /> New analysis</button>
          <h1>{result.trace.query}</h1>
          <ul className="meta-row">
            {imagery.place && <li><IconPin size={14} /> {imagery.place}</li>}
            {acquired.map(([sensor, day]) => (
              <li key={sensor}><IconSatellite size={14} /> {sensor === "SAR" ? "Sentinel-1 SAR" : "Sentinel-2 MSI"} · {day}</li>
            ))}
            {imagery.dry_season_reference && <li><IconClock size={14} /> Reference · {imagery.dry_season_reference.season}</li>}
            {!acquired.length && imagery.source && <li><IconSatellite size={14} /> Source · {imagery.source}</li>}
          </ul>
        </div>
        <div className="report-actions">
          {onGlobe && <button className="btn btn-outline" onClick={onGlobe}><IconSatellite size={16} /> Globe view</button>}
          <a className="btn btn-outline" href={`${API}/api/results/${jobId}/report.pdf`} target="_blank" rel="noreferrer">
            <IconFile size={16} /> PDF report
          </a>
        </div>
      </div>

      {result.demo_mode && (
        <div className="notice">Part of this result relies on a baseline method rather than a trained model. See “Models”.</div>
      )}

      <div className={`report-grid ${isTrend ? "single" : ""}`}>
        <article className="card answer">
          <div className="card-label">Result</div>
          <p className="answer-text">{result.answer}</p>
          <div className="answer-foot">
            <Confidence value={result.confidence} />
            <div className="verdict">
              <span className="verdict-tag"><IconShield size={14} /> {result.verifier.verdict}</span>
              <p>{result.verifier.reason}</p>
            </div>
          </div>
          {result.models && result.models.length > 0 && (
            <div className="models">
              <div className="card-label">Models</div>
              <ul>{result.models.map((m) => <li key={m}><IconCheck size={14} /> {m}</li>)}</ul>
            </div>
          )}
        </article>
        {!isTrend && <EvidenceViewer api={API} jobId={jobId} />}
      </div>
      {isTrend && <TrendView jobId={jobId} />}

      <div className="tabs" role="tablist">
        {["Processing steps", "Data sources", "Raw trace"].map((name) => (
          <button role="tab" aria-selected={tab === name} key={name} onClick={() => setTab(name)}>{name}</button>
        ))}
      </div>
      <section className="card tab-panel">
        {tab === "Processing steps" && (
          <table className="steps-table">
            <thead><tr><th>#</th><th>Step</th><th>Tool</th><th className="num">Time</th></tr></thead>
            <tbody>
              {steps.map((step, i) => (
                <tr key={i}>
                  <td className="mono muted">{i + 1}</td>
                  <td>{TOOL_NAMES[step.tool] || step.tool}</td>
                  <td className="mono muted">{step.tool}</td>
                  <td className="num mono">{(step.duration_ms / 1000).toFixed(1)} s</td>
                </tr>
              ))}
            </tbody>
            <tfoot><tr><td /><td>Total</td><td /><td className="num mono">{total.toFixed(1)} s</td></tr></tfoot>
          </table>
        )}
        {tab === "Data sources" && (
          <div className="sources">
            <p><strong>Imagery source:</strong> {imagery.source || "Not recorded"}</p>
            <ul>{(imagery.resolver_notes || []).map((note) => <li key={note}>{note}</li>)}</ul>
            {(imagery.profiles || []).map((p) => (
              <p key={p.file} className="mono small muted">{p.file.split(/[\\/]/).pop()} — {p.detected_kind}: {p.evidence}</p>
            ))}
          </div>
        )}
        {tab === "Raw trace" && (
          <div>
            <div className="raw-actions">
              <button className="btn btn-ghost btn-sm" onClick={async () => {
                await navigator.clipboard.writeText(JSON.stringify(result.trace, null, 2));
                onToast("Execution trace copied to clipboard.");
              }}>Copy JSON</button>
              <a className="btn btn-ghost btn-sm" href={`${API}${result.trace_url}`} download>Download JSON</a>
            </div>
            <pre className="raw">{JSON.stringify(result.trace, null, 2)}</pre>
          </div>
        )}
      </section>
    </section>
  );
}
