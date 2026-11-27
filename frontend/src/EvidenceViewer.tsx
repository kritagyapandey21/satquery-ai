import { useEffect, useMemo, useRef, useState } from "react";
import { ImageOverlay, MapContainer, Rectangle, TileLayer, useMap } from "react-leaflet";
import L from "leaflet";
import "leaflet/dist/leaflet.css";

type EvidenceLayer = {
  id: string;
  label: string;
  kind: "optical" | "sar" | "mask" | "box" | "before" | "after";
  url: string;
  bounds: [number, number, number, number];
  default_visible: boolean;
};

function FitBounds({ bounds }: { bounds: L.LatLngBoundsExpression }) {
  const map = useMap();
  useEffect(() => {
    map.fitBounds(bounds, { padding: [20, 20] });
  }, [map, bounds]);
  return null;
}

export default function EvidenceViewer({ api, jobId }: { api: string; jobId: string }) {
  const [layers, setLayers] = useState<EvidenceLayer[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [visible, setVisible] = useState<Record<string, boolean>>({});
  const [opacity, setOpacity] = useState<Record<string, number>>({});
  const [swipe, setSwipe] = useState(50);
  const afterRef = useRef<L.ImageOverlay | null>(null);

  useEffect(() => {
    setLoading(true);
    fetch(`${api}/api/results/${jobId}/layers`)
      .then((response) => {
        if (!response.ok) throw new Error("Evidence layers could not be loaded.");
        return response.json();
      })
      .then((data: { layers: EvidenceLayer[] }) => {
        setLayers(data.layers);
        setVisible(Object.fromEntries(data.layers.map((layer) => [layer.id, layer.default_visible])));
        setOpacity(Object.fromEntries(data.layers.map((layer) => [layer.id, 100])));
        setError("");
      })
      .catch((caught) => setError(caught instanceof Error ? caught.message : "Evidence layers could not be loaded"))
      .finally(() => setLoading(false));
  }, [api, jobId]);

  useEffect(() => {
    const element = afterRef.current?.getElement();
    if (element) element.style.clipPath = `inset(0 ${100 - swipe}% 0 0)`;
  }, [swipe, visible]);

  const bounds = useMemo(() => {
    if (!layers.length) return null;
    return L.latLngBounds(layers.map((layer) => [
      [layer.bounds[1], layer.bounds[0]],
      [layer.bounds[3], layer.bounds[2]],
    ]).flat() as unknown as L.LatLngExpression[]);
  }, [layers]);

  if (loading) return <div className="evidence-skeleton" role="status">Loading real evidence layers…</div>;
  if (error) return <div className="evidence-empty" role="alert">{error}</div>;
  if (!layers.length) return <div className="evidence-empty" role="status">No imagery layers were produced for this job.</div>;

  const hasBeforeAfter = layers.some((layer) => layer.kind === "before") &&
    layers.some((layer) => layer.kind === "after");
  const before = layers.find((layer) => layer.kind === "before");
  const after = layers.find((layer) => layer.kind === "after");
  const optical = layers.find((layer) => layer.kind === "optical");
  const sar = layers.find((layer) => layer.kind === "sar");

  function quickSwitch(kind: "optical" | "sar") {
    setVisible((current) => ({
      ...current,
      optical: kind === "optical",
      sar: kind === "sar",
    }));
  }

  return (
    <article className="card evidence">
      <div className="viewer-toolbar">
        <div className="card-label">Evidence</div>
        {optical && sar && (
          <div className="sensor-switch" aria-label="Sensor quick switch">
            <button type="button" onClick={() => quickSwitch("optical")}>Optical</button>
            <button type="button" onClick={() => quickSwitch("sar")}>SAR</button>
          </div>
        )}
      </div>
      <div className="evidence-layout">
        <div className="layer-controls" aria-label="Evidence layers">
          {layers.map((layer) => (
            <div className="layer-control" key={layer.id}>
              <label>
                <input
                  type="checkbox"
                  checked={visible[layer.id] ?? layer.default_visible}
                  onChange={(event) => setVisible((current) => ({
                    ...current,
                    [layer.id]: event.target.checked,
                  }))}
                />
                {layer.label}
              </label>
              {layer.kind !== "box" && (
                <input
                  aria-label={`${layer.label} opacity`}
                  type="range"
                  min="0"
                  max="100"
                  value={opacity[layer.id] ?? 100}
                  onChange={(event) => setOpacity((current) => ({
                    ...current,
                    [layer.id]: Number(event.target.value),
                  }))}
                />
              )}
            </div>
          ))}
        </div>
        <div className="leaflet-frame">
          <MapContainer
            bounds={bounds || undefined}
            scrollWheelZoom
            keyboard
            aria-label="Interactive satellite evidence map"
          >
            <TileLayer
              url="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
              attribution="Basemap © Esri, Maxar"
              opacity={0.55}
              maxZoom={18}
            />
            {bounds && <FitBounds bounds={bounds} />}
            {layers.map((layer) => {
              if (!visible[layer.id] || layer.kind === "box") return null;
              const latLngBounds: L.LatLngBoundsExpression = [
                [layer.bounds[1], layer.bounds[0]],
                [layer.bounds[3], layer.bounds[2]],
              ];
              if (hasBeforeAfter && layer.kind === "after" && after) {
                return (
                  <ImageOverlay
                    key={layer.id}
                    ref={afterRef}
                    url={`${api}${after.url}`}
                    bounds={latLngBounds}
                    opacity={(opacity[layer.id] ?? 100) / 100}
                  />
                );
              }
              return (
                <ImageOverlay
                  key={layer.id}
                  url={`${api}${layer.url}`}
                  bounds={latLngBounds}
                  opacity={(opacity[layer.id] ?? 100) / 100}
                />
              );
            })}
            {layers.filter((layer) => visible[layer.id] && layer.kind === "box").map((layer) => (
              <Rectangle
                key={layer.id}
                bounds={[
                  [layer.bounds[1], layer.bounds[0]],
                  [layer.bounds[3], layer.bounds[2]],
                ]}
                pathOptions={{ color: "#ffffff", weight: 2, fillColor: "#3b82f6", fillOpacity: 0.15, dashArray: "5 4" }}
              />
            ))}
          </MapContainer>
          {hasBeforeAfter && (
            <div className="swipe-control">
              <label htmlFor="before-after-swipe">Before / after</label>
              <input
                id="before-after-swipe"
                type="range"
                min="0"
                max="100"
                value={swipe}
                onChange={(event) => setSwipe(Number(event.target.value))}
              />
            </div>
          )}
        </div>
      </div>
      <div className="legend" aria-label="Evidence legend">
        {layers.map((layer) => (
          <span key={layer.id}>
            <i className={`legend-${layer.kind} legend-id-${layer.id}`} /> {layer.label}
          </span>
        ))}
      </div>
    </article>
  );
}
