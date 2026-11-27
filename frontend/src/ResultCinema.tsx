import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import type { ProjectFn } from "./Globe";
import { API, ChangeEvent, Place, Result, Timeseries, getTimeseries } from "./api";
import { IconArrowRight, IconFile } from "./Icons";

type Side = "left" | "right";
type CardSpec = { key: string; side: Side; node: React.ReactNode; wide?: boolean };

const pct = (v: number | null | undefined) => (v == null ? "–" : `${Math.round(v * 100)}%`);

function Sparkline({ values }: { values: number[] }) {
  if (values.length < 2) return null;
  const min = Math.min(...values), max = Math.max(...values);
  const span = Math.max(1e-6, max - min);
  const pts = values.map((v, i) => `${(i / (values.length - 1)) * 100},${28 - ((v - min) / span) * 24}`).join(" ");
  return (
    <svg className="cine-spark" viewBox="0 0 100 32" preserveAspectRatio="none" aria-hidden="true">
      <polyline points={pts} />
      <circle cx="100" cy={28 - ((values[values.length - 1] - min) / span) * 24} r="2.4" />
    </svg>
  );
}

function BeforeAfter({ event, colour }: { event: ChangeEvent; colour: string }) {
  const before = event.chips?.before;
  const after = event.chips?.after;
  const outline = event.chips?.outline;
  if (!before || !after) return null;
  return (
    <div className="cine-ba">
      <img className="ba-before" src={`${API}${before.url}`} alt={`${event.label}, ${before.year}`} />
      <img className="ba-after" src={`${API}${after.url}`} alt={`${event.label}, ${after.year}`} />
      {outline && <img className="ba-outline" src={`${API}${outline.url}`} alt="" />}
      <span className="ba-tag ba-tag-before mono">BEFORE · {before.year}</span>
      <span className="ba-tag ba-tag-after mono" style={{ borderColor: colour }}>AFTER · {after.year}</span>
    </div>
  );
}

function eventCard(ev: ChangeEvent, index: number, colour: string) {
  const size = ev.length_m ? `${(ev.length_m / 1000).toFixed(1)} km long` : `${ev.area_ha.toFixed(1)} ha`;
  return (
    <>
      <header className="cine-head mono">
        <span>CHG-{String(index + 1).padStart(2, "0")}</span>
        <span className="cine-conf">{ev.confidence.toUpperCase()}</span>
      </header>
      <h3><span className="cine-dot" style={{ background: colour }} />{ev.label}</h3>
      <BeforeAfter event={ev} colour={colour} />
      <p className="cine-foot mono">First seen {ev.year} · {size}{ev.era === "landsat" ? " · Landsat" : ""}</p>
    </>
  );
}

function trendCards(ts: Timeseries): CardSpec[] {
  const cards: CardSpec[] = [];
  const s2 = ts.years.filter((y) => y.collection === "sentinel-2-l2a");
  const model = ts.stats.built_up_model as Record<string, number> | undefined;
  const series = s2.map((y) => y.model_built_up).filter((v): v is number => v != null);
  if (model) {
    cards.push({ key: "headline", side: "left", node: (
      <>
        <header className="cine-head mono"><span>BUILT-UP AREA</span><span>{model.from_year}–{model.to_year}</span></header>
        <div className="cine-big">{pct(model.from)} <IconArrowRight size={20} /> {pct(model.to)}</div>
        <Sparkline values={series} />
        <p className="cine-foot mono">{(model.slope_pp_per_year * 100).toFixed(1)} pts / yr · Sentinel-2 · trained model</p>
      </>
    ) });
  }
  const changes = ts.changes;
  const colours = Object.fromEntries(Object.entries(changes?.categories || {}).map(([k, v]) => [k, v.colour]));
  const illustrated = (changes?.events || []).filter((e) => e.chips?.before && e.chips?.after);
  // Sentinel-2 era first (better dated), focus categories already lead the list.
  const lt = ts.stats.long_term as Record<string, number> | undefined;
  // Six cards at most: headline, events, breakdown (+ long-term when there is room).
  const room = 6 - (model ? 1 : 0) - 1 - (lt ? 1 : 0);
  const picks = [...illustrated.filter((e) => e.era === "sentinel2"), ...illustrated.filter((e) => e.era !== "sentinel2")]
    .slice(0, Math.max(2, room));
  picks.forEach((ev, i) => cards.push({ key: `ev${ev.id}`, side: i % 2 === 0 ? "right" : "left",
    node: eventCard(ev, i, colours[ev.category] || "#ff7020") }));

  const totals = changes?.totals?.sentinel2;
  if (totals && Object.keys(totals).length) {
    const rows = Object.entries(totals).sort((a, b) => b[1].area_ha - a[1].area_ha).slice(0, 4);
    const max = Math.max(...rows.map(([, t]) => t.area_ha));
    cards.push({ key: "breakdown", side: "right", node: (
      <>
        <header className="cine-head mono"><span>WHAT CHANGED</span><span>{s2[0]?.year}–{s2[s2.length - 1]?.year}</span></header>
        <ul className="cine-bars">
          {rows.map(([cat, t]) => (
            <li key={cat}>
              <span className="bar-label">{changes!.categories[cat]?.label.split(" (")[0]}</span>
              <span className="bar-track"><span style={{ width: `${(t.area_ha / max) * 100}%`, background: colours[cat] }} /></span>
              <span className="bar-val mono">{cat === "bridge" || cat === "linear" ? `${t.count}×` : `${Math.round(t.area_ha)} ha`}</span>
            </li>
          ))}
        </ul>
      </>
    ) });
  }
  if (lt && cards.length < 6) {
    cards.push({ key: "longterm", side: "left", node: (
      <>
        <header className="cine-head mono"><span>LONG TERM · LANDSAT</span><span>{lt.from_year}–{lt.to_year}</span></header>
        <div className="cine-pair">
          <div><small>Built-up / bare</small><strong>{pct(lt.built_bare_from)} → {pct(lt.built_bare_to)}</strong></div>
          <div><small>Vegetation</small><strong>{pct(lt.vegetation_from)} → {pct(lt.vegetation_to)}</strong></div>
        </div>
        <p className="cine-foot mono">30 m · lower confidence</p>
      </>
    ) });
  }
  return cards;
}

function genericCards(result: Result, jobId: string): CardSpec[] {
  const imagery = result.trace.imagery || {};
  const acquired = Object.entries(imagery.acquired || {});
  return [
    { key: "answer", side: "left", wide: true, node: (
      <>
        <header className="cine-head mono"><span>FINDING</span><span>{Math.round(result.confidence * 100)}% CONF</span></header>
        <p className="cine-text">{result.answer}</p>
      </>
    ) },
    { key: "image", side: "right", node: (
      <>
        <header className="cine-head mono"><span>EVIDENCE</span><span>{acquired.map(([, d]) => d).join(" · ")}</span></header>
        <div className="cine-ba single"><img src={`${API}/api/results/${jobId}/thumbnail.png`} alt="Analysed scene" /></div>
      </>
    ) },
    { key: "verify", side: "left", node: (
      <>
        <header className="cine-head mono"><span>VERIFICATION</span></header>
        <h3>{result.verifier.verdict}</h3>
        <p className="cine-small">{result.verifier.reason}</p>
      </>
    ) },
    ...(result.models?.length ? [{ key: "models", side: "right" as Side, node: (
      <>
        <header className="cine-head mono"><span>MODELS</span></header>
        <ul className="cine-list">{result.models.map((m) => <li key={m}>{m}</li>)}</ul>
      </>
    ) }] : []),
  ];
}

type Props = {
  result: Result; jobId: string; target: Place;
  registerProject: (fn: ProjectFn | null) => void;
  onReport: () => void; onNew: () => void;
};

export default function ResultCinema({ result, jobId, target, registerProject, onReport, onNew }: Props) {
  const isTrend = result.trace.task === "trend";
  const [ts, setTs] = useState<Timeseries | null>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const cardRefs = useRef<Record<string, HTMLDivElement | null>>({});
  const lineRefs = useRef<Record<string, SVGPolylineElement | null>>({});
  const markerRef = useRef<HTMLDivElement>(null);
  const anchors = useRef<Record<string, { x: number; y: number; side: Side }>>({});

  useEffect(() => {
    if (isTrend) getTimeseries(jobId).then(setTs).catch(() => setTs(null));
  }, [isTrend, jobId]);

  const cards = isTrend ? (ts ? trendCards(ts) : []) : genericCards(result, jobId);
  const left = cards.filter((c) => c.side === "left");
  const right = cards.filter((c) => c.side === "right");

  const measure = useCallback(() => {
    const stage = stageRef.current?.getBoundingClientRect();
    if (!stage) return;
    for (const c of cards) {
      const el = cardRefs.current[c.key];
      if (!el) continue;
      const r = el.getBoundingClientRect();
      anchors.current[c.key] = { side: c.side, y: r.top - stage.top + Math.min(36, r.height / 2),
        x: c.side === "left" ? r.right - stage.left : r.left - stage.left };
    }
  }, [cards]);

  useLayoutEffect(() => {
    measure();
    window.addEventListener("resize", measure);
    const late = window.setTimeout(measure, 2600); // after images and entry animations settle
    return () => { window.removeEventListener("resize", measure); window.clearTimeout(late); };
  }, [measure]);

  useEffect(() => {
    registerProject((x, y, visible) => {
      if (markerRef.current) {
        markerRef.current.style.transform = `translate(${x}px, ${y}px)`;
        markerRef.current.style.opacity = visible ? "1" : "0";
      }
      for (const [key, a] of Object.entries(anchors.current)) {
        const line = lineRefs.current[key];
        if (!line) continue;
        const elbowX = a.side === "left" ? a.x + 28 : a.x - 28;
        line.setAttribute("points", `${x.toFixed(1)},${y.toFixed(1)} ${elbowX.toFixed(1)},${a.y.toFixed(1)} ${a.x.toFixed(1)},${a.y.toFixed(1)}`);
      }
    });
    return () => registerProject(null);
  }, [registerProject]);

  const years = ts?.years || [];
  const span = years.length ? `${years[0].year}–${years[years.length - 1].year}` : "";
  const summary = isTrend ? (ts?.changes?.statement || ts?.statement || result.answer) : "";

  const renderCard = (c: CardSpec, i: number) => (
    <div key={c.key} ref={(el) => { cardRefs.current[c.key] = el; }}
      className={`cine-card ${c.wide ? "wide" : ""}`} style={{ animationDelay: `${1.5 + i * 0.22}s` }}>
      {c.node}
    </div>
  );

  return (
    <div className="cinema" ref={stageRef}>
      <svg className="cine-lines" aria-hidden="true">
        {cards.map((c, i) => (
          <polyline key={c.key} ref={(el) => { lineRefs.current[c.key] = el; }} pathLength={1}
            style={{ animationDelay: `${1.35 + i * 0.22}s` }} />
        ))}
      </svg>
      <div className="cine-marker" ref={markerRef} aria-hidden="true">
        <span className="cine-marker-label mono">AOI · 10 × 10 KM</span>
      </div>

      <div className="cine-title">
        <p className="overline mono">{isTrend ? "Development analysis" : "Analysis complete"}</p>
        <h1>{target.label.split(",").slice(0, 2).join(",")}</h1>
        <p className="mono cine-coords">
          {target.lat.toFixed(4)}°, {target.lon.toFixed(4)}°{span && ` · ${span}`}
          {isTrend && years.length > 0 && ` · ${years.length} scenes`}
        </p>
      </div>

      <div className="cine-col left">{left.map((c) => renderCard(c, cards.indexOf(c)))}</div>
      <div className="cine-col right">{right.map((c) => renderCard(c, cards.indexOf(c)))}</div>
      {isTrend && !ts && <div className="cine-loading mono">Loading development data…</div>}

      <div className="cine-bottom" style={{ animationDelay: `${1.5 + cards.length * 0.22}s` }}>
        {summary && <p>{summary}</p>}
        <div className="cine-actions">
          <button className="btn btn-primary" onClick={onReport}><IconFile size={16} /> Full report</button>
          <button className="btn btn-outline-light" onClick={onNew}>New analysis</button>
        </div>
      </div>
    </div>
  );
}
