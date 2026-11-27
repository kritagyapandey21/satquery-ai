import { useEffect, useMemo, useRef, useState } from "react";
import { ImageOverlay, MapContainer, TileLayer } from "react-leaflet";
import "leaflet/dist/leaflet.css";
import { API, Timeseries, TimeseriesYear, getTimeseries } from "./api";

type SeriesKey = "model" | "built_bare" | "vegetation" | "water";

// Fixed categorical order (validated reference palette, slots 1-4).
const SERIES: Array<{ key: SeriesKey; label: string; slot: number }> = [
  { key: "model", label: "Built-up (trained model)", slot: 1 },
  { key: "built_bare", label: "Built-up / bare (index)", slot: 2 },
  { key: "vegetation", label: "Vegetation", slot: 3 },
  { key: "water", label: "Water", slot: 4 },
];

function value(y: TimeseriesYear, key: SeriesKey): number | null {
  if (key === "model") return y.model_built_up ?? null;
  return y.shares[key] ?? null;
}

const isLandsat = (y: TimeseriesYear) => y.collection === "landsat-c2-l2";
const pct = (v: number | null | undefined) => (v == null ? "–" : `${Math.round(v * 100)}%`);

function TrendChart({ years }: { years: TimeseriesYear[] }) {
  const [hover, setHover] = useState<number | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const W = 720, H = 300, L = 44, R = 132, T = 16, B = 34;
  const x0 = Math.min(...years.map((y) => y.year));
  const x1 = Math.max(...years.map((y) => y.year));
  const maxV = Math.max(0.2, ...years.flatMap((y) => SERIES.map((s) => value(y, s.key) ?? 0)));
  const yMax = Math.min(1, Math.ceil(maxV * 10) / 10);
  const sx = (yr: number) => L + ((yr - x0) / Math.max(1, x1 - x0)) * (W - L - R);
  const sy = (v: number) => T + (1 - v / yMax) * (H - T - B);
  const ticksY = Array.from({ length: Math.round(yMax * 10) / 2 + 1 }, (_, i) => i * 0.2).filter((v) => v <= yMax + 1e-9);
  const ticksX = Array.from(new Set(years.map((y) => y.year))).filter((yr, i, arr) =>
    arr.length <= 12 || yr % 5 === 0 || i === arr.length - 1);

  // Each sensor family is its own line: Landsat (30 m) and Sentinel-2 (10 m) are not joined.
  const groups = [years.filter(isLandsat), years.filter((y) => !isLandsat(y))];
  const lastS2 = groups[1][groups[1].length - 1] || groups[0][groups[0].length - 1];

  const columns = Array.from(new Set(years.map((y) => y.year)));
  function onMove(event: React.PointerEvent) {
    const box = svgRef.current?.getBoundingClientRect();
    if (!box) return;
    const px = ((event.clientX - box.left) / box.width) * W;
    let best = columns[0];
    for (const yr of columns) if (Math.abs(sx(yr) - px) < Math.abs(sx(best) - px)) best = yr;
    setHover(best);
  }
  const hovered = hover == null ? [] : years.filter((y) => y.year === hover);

  return (
    <div className="trend-chart">
      <ul className="trend-legend">
        {SERIES.map((s) => <li key={s.key}><span className={`sw s${s.slot}`} />{s.label}</li>)}
        <li><span className="sw-dash" />Landsat 30 m (lower confidence)</li>
      </ul>
      <div className="chart-wrap">
        <svg ref={svgRef} viewBox={`0 0 ${W} ${H}`} role="img"
          aria-label="Share of the area by land-cover class per year"
          onPointerMove={onMove} onPointerLeave={() => setHover(null)}>
          {ticksY.map((v) => (
            <g key={v}>
              <line className="grid" x1={L} x2={W - R} y1={sy(v)} y2={sy(v)} />
              <text className="axis" x={L - 8} y={sy(v) + 4} textAnchor="end">{Math.round(v * 100)}%</text>
            </g>
          ))}
          {ticksX.map((yr) => <text key={yr} className="axis" x={sx(yr)} y={H - 10} textAnchor="middle">{yr}</text>)}
          {groups[1].length > 0 && groups[0].length > 0 && (
            <text className="axis era" x={sx(groups[1][0].year) + 4} y={T + 10}>Sentinel-2 →</text>
          )}
          {hover != null && <line className="crosshair" x1={sx(hover)} x2={sx(hover)} y1={T} y2={H - B} />}
          {SERIES.map((s) => groups.map((g, gi) => {
            const pts = g.map((y) => [y.year, value(y, s.key)] as const).filter(([, v]) => v != null) as Array<[number, number]>;
            if (!pts.length) return null;
            const d = pts.map(([yr, v], i) => `${i ? "L" : "M"}${sx(yr).toFixed(1)},${sy(v).toFixed(1)}`).join("");
            return (
              <g key={`${s.key}${gi}`} className={`series s${s.slot}`}>
                <path d={d} className={gi === 0 ? "dashed" : ""} />
                {pts.map(([yr, v]) => (
                  <circle key={yr} cx={sx(yr)} cy={sy(v)} r={hover === yr ? 5 : 3.5} className={gi === 0 ? "hollow" : ""} />
                ))}
              </g>
            );
          }))}
          {lastS2 && SERIES.map((s, i) => {
            const v = value(lastS2, s.key);
            if (v == null) return null;
            // Stack end labels so they never collide.
            const ys = SERIES.map((q) => value(lastS2, q.key)).map((q) => (q == null ? null : sy(q)));
            let yy = sy(v);
            ys.slice(0, i).forEach((other) => { if (other != null && Math.abs(other - yy) < 13) yy = other + (yy >= other ? 13 : -13); });
            return <text key={s.key} className="end-label" x={sx(lastS2.year) + 8} y={yy + 4}>{s.label.split(" (")[0]} {pct(v)}</text>;
          })}
        </svg>
        {hovered.length > 0 && (
          <div className="chart-tip" style={{ left: `${(sx(hover!) / W) * 100}%` }}>
            <strong>{hover}</strong>
            {hovered.map((y) => (
              <div key={y.collection} className="tip-block">
                <span className="muted">{y.sensor} · {y.scene_dates[0]}</span>
                {SERIES.map((s) => value(y, s.key) != null && (
                  <div key={s.key} className="tip-row"><span className={`sw s${s.slot}`} />{s.label}<b>{pct(value(y, s.key))}</b></div>
                ))}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

function TimeLapse({ data }: { data: Timeseries }) {
  const frames = data.years.filter((y) => y.frame_url);
  const [index, setIndex] = useState(frames.length - 1);
  const [playing, setPlaying] = useState(false);
  const hotspotKeys = Object.keys(data.hotspots);
  const [hotspot, setHotspot] = useState<string | null>(null);
  const [w, s, e, n] = data.bounds;
  const bounds: [[number, number], [number, number]] = [[s, w], [n, e]];

  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => setIndex((i) => (i + 1) % frames.length), 900);
    return () => window.clearInterval(id);
  }, [playing, frames.length]);

  // Preload every frame so playback does not flicker.
  useEffect(() => { frames.forEach((f) => { const img = new Image(); img.src = `${API}${f.frame_url}`; }); }, [frames]);

  const frame = frames[index];
  if (!frame) return null;
  const hs = hotspot ? data.hotspots[hotspot] : null;
  return (
    <div className="card timelapse">
      <div className="card-label">Time-lapse · true colour, dry season</div>
      <div className="timelapse-map">
        <MapContainer bounds={bounds} scrollWheelZoom={false} className="timelapse-leaflet" attributionControl>
          <TileLayer url="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
            attribution="Basemap © Esri · Frames: Landsat (USGS), Sentinel-2 (ESA Copernicus) via Planetary Computer" maxZoom={17} />
          <ImageOverlay key={frame.frame_url} url={`${API}${frame.frame_url}`} bounds={bounds} opacity={1} />
          {hs && <ImageOverlay key={hs.url} url={`${API}${hs.url}`} bounds={bounds} opacity={0.85} />}
        </MapContainer>
        <div className="frame-badge mono">
          <strong>{frame.year}</strong> {frame.sensor} · {frame.resolution_m} m{isLandsat(frame) ? " · lower confidence" : ""}
        </div>
      </div>
      <div className="timelapse-controls">
        <button className="btn btn-outline btn-sm" onClick={() => setPlaying((p) => !p)} aria-pressed={playing}>
          {playing ? "Pause" : "Play"}
        </button>
        <input type="range" min={0} max={frames.length - 1} value={index} aria-label="Year"
          onChange={(event) => { setPlaying(false); setIndex(Number(event.target.value)); }} />
        <span className="mono small">{frame.scene_dates[0]}</span>
      </div>
      {hotspotKeys.length > 0 && (
        <div className="hotspot-toggle" role="group" aria-label="New built-up overlay">
          <span className="small muted">Highlight new built-up:</span>
          <button className={`chip ${hotspot == null ? "on" : ""}`} onClick={() => setHotspot(null)}>Off</button>
          {hotspotKeys.map((key) => {
            const h = data.hotspots[key];
            return (
              <button key={key} className={`chip ${hotspot === key ? "on" : ""}`} onClick={() => setHotspot(key)}>
                <span className="sw-hot" />{h.from}→{h.to} · {pct(h.fraction)} of area
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}

export default function TrendView({ jobId }: { jobId: string }) {
  const [data, setData] = useState<Timeseries | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    getTimeseries(jobId).then(setData).catch(() => setError("The time series could not be loaded."));
  }, [jobId]);

  const s2 = useMemo(() => data?.stats?.built_up_model as Record<string, number> | undefined, [data]);
  if (error) return <div className="notice">{error}</div>;
  if (!data) return <div className="card trend-loading muted">Loading time series…</div>;
  if (!data.years.length) return <div className="notice">No cloud-free scenes were found for this area.</div>;

  const lt = data.stats?.long_term as Record<string, number> | undefined;
  return (
    <section className="trend fade">
      <div className="trend-tiles">
        {s2 && s2.from != null && (
          <div className="tile">
            <span className="tile-label">Built-up, {s2.from_year}–{s2.to_year}</span>
            <strong>{pct(s2.from)} → {pct(s2.to)}</strong>
            <span className="tile-sub">Sentinel-2, trained model, fitted trend</span>
          </div>
        )}
        {lt && (
          <div className="tile">
            <span className="tile-label">Built-up / bare, {lt.from_year}–{lt.to_year}</span>
            <strong>{pct(lt.built_bare_from)} → {pct(lt.built_bare_to)}</strong>
            <span className="tile-sub">Landsat only · lower confidence</span>
          </div>
        )}
        {lt && (
          <div className="tile">
            <span className="tile-label">Vegetation, {lt.from_year}–{lt.to_year}</span>
            <strong>{pct(lt.vegetation_from)} → {pct(lt.vegetation_to)}</strong>
            <span className="tile-sub">Landsat only · lower confidence</span>
          </div>
        )}
        <div className="tile">
          <span className="tile-label">Years analysed</span>
          <strong>{new Set(data.years.map((y) => y.year)).size}</strong>
          <span className="tile-sub">{data.skipped.length ? `${data.skipped.length} skipped (no clear scene)` : "no gaps"}</span>
        </div>
      </div>

      <div className="trend-grid">
        <article className="card">
          <div className="card-label">Land cover over time · share of the 10 × 10 km area</div>
          <TrendChart years={data.years} />
        </article>
        <TimeLapse data={data} />
      </div>

      {data.changes && data.changes.events.some((e) => e.chips?.before && e.chips?.after) && (
        <article className="card">
          <div className="card-label">What changed, and when · before → after</div>
          {data.changes.statement && <p className="changes-statement">{data.changes.statement}</p>}
          <div className="change-gallery">
            {data.changes.events.filter((e) => e.chips?.before && e.chips?.after).map((ev) => {
              const colour = data.changes!.categories[ev.category]?.colour || "#ff7020";
              return (
                <figure key={ev.id} className="change-item">
                  <div className="change-pair">
                    {(["before", "after"] as const).map((role) => (
                      <div key={role} className="change-img">
                        <img src={`${API}${ev.chips![role]!.url}`} alt={`${ev.label} ${role}, ${ev.chips![role]!.year}`} loading="lazy" />
                        {ev.chips?.outline && <img className="ba-outline" src={`${API}${ev.chips.outline.url}`} alt="" />}
                        <span className="mono">{ev.chips![role]!.year}</span>
                      </div>
                    ))}
                  </div>
                  <figcaption>
                    <strong><span className="sw" style={{ background: colour }} />{ev.label}</strong>
                    <span className="small muted">First seen {ev.year} · {ev.length_m ? `${(ev.length_m / 1000).toFixed(1)} km` : `${ev.area_ha.toFixed(1)} ha`} · {ev.confidence} confidence{ev.model_confirmed ? " · confirmed by trained model" : ""}</span>
                  </figcaption>
                </figure>
              );
            })}
          </div>
        </article>
      )}

      <details className="card trend-table">
        <summary>Per-year data ({data.years.length} scenes)</summary>
        <table className="steps-table">
          <thead><tr><th>Year</th><th>Sensor</th><th>Scene date</th><th className="num">Clear</th>
            <th className="num">Built-up (model)</th><th className="num">Built/bare</th><th className="num">Vegetation</th><th className="num">Water</th></tr></thead>
          <tbody>
            {data.years.map((y) => (
              <tr key={`${y.year}${y.collection}`}>
                <td className="mono">{y.year}</td><td>{y.sensor}</td><td className="mono muted">{y.scene_dates.join(", ")}</td>
                <td className="num mono">{pct(y.valid_fraction)}</td><td className="num mono">{pct(y.model_built_up)}</td>
                <td className="num mono">{pct(y.shares.built_bare)}</td><td className="num mono">{pct(y.shares.vegetation)}</td>
                <td className="num mono">{pct(y.shares.water)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="small muted">{data.method}</p>
      </details>
    </section>
  );
}
