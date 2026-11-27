import { useEffect, useRef, useState } from "react";
import { MapContainer, Marker, Rectangle, TileLayer, useMap, useMapEvents } from "react-leaflet";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import { Place, reverseGeocode, searchPlaces } from "./api";
import { IconSearch } from "./Icons";

const HALF = 0.045; // ~10 km analysis window, same as the backend fetch

const BASEMAPS = {
  satellite: {
    url: "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    attribution: "Imagery © Esri, Maxar, Earthstar Geographics",
  },
  light: {
    url: "https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png",
    attribution: "© OpenStreetMap contributors © CARTO",
  },
  dark: {
    url: "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
    attribution: "© OpenStreetMap contributors © CARTO",
  },
};

const pinIcon = L.divIcon({
  className: "sq-pin",
  html: '<span class="sq-pin-core"></span><span class="sq-pin-ring"></span>',
  iconSize: [22, 22],
  iconAnchor: [11, 11],
});

function ClickToPick({ onPick }: { onPick: (lat: number, lon: number) => void }) {
  useMapEvents({ click: (event) => onPick(event.latlng.lat, event.latlng.lng) });
  return null;
}

function FlyTo({ place }: { place: Place | null }) {
  const map = useMap();
  const last = useRef<string>("");
  useEffect(() => {
    if (!place) return;
    const key = `${place.lat.toFixed(4)},${place.lon.toFixed(4)}`;
    if (key === last.current) return;
    last.current = key;
    map.flyTo([place.lat, place.lon], Math.max(map.getZoom(), 11), { duration: 1.4 });
  }, [map, place]);
  return null;
}

type Props = {
  theme: "light" | "dark";
  place: Place | null;
  onChange: (place: Place | null) => void;
};

export default function PlacePicker({ theme, place, onChange }: Props) {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<Place[]>([]);
  const [searching, setSearching] = useState(false);
  const [style, setStyle] = useState<"satellite" | "map">("satellite");
  const [message, setMessage] = useState("");

  async function runSearch(event?: React.FormEvent) {
    event?.preventDefault();
    if (query.trim().length < 2) return;
    setSearching(true);
    setMessage("");
    try {
      const found = await searchPlaces(query);
      setResults(found);
      if (!found.length) setMessage("No places found. Try a city or district name.");
    } catch {
      setMessage("Place search is unavailable. Click the map instead.");
    } finally {
      setSearching(false);
    }
  }

  async function pick(lat: number, lon: number, label?: string) {
    setResults([]);
    const provisional = { lat, lon, label: label ?? `${lat.toFixed(3)}, ${lon.toFixed(3)}` };
    onChange(provisional);
    if (!label) {
      const name = await reverseGeocode(lat, lon);
      onChange({ lat, lon, label: name });
    }
  }

  const basemap = style === "satellite" ? BASEMAPS.satellite : BASEMAPS[theme];

  return (
    <div className="picker">
      <form className="picker-search" onSubmit={runSearch} role="search">
        <IconSearch size={16} className="search-icon" />
        <input value={query} onChange={(event) => setQuery(event.target.value)}
          placeholder="Search a city, district or region" aria-label="Search a place" />
        <button type="submit" className="btn btn-primary btn-sm" disabled={searching}>{searching ? "Searching" : "Search"}</button>
        {results.length > 0 && (
          <ul className="search-results" role="listbox">
            {results.map((item) => (
              <li key={`${item.lat}${item.lon}`}>
                <button type="button" onClick={() => pick(item.lat, item.lon, item.label.split(",").slice(0, 2).join(","))}>
                  {item.label}
                </button>
              </li>
            ))}
          </ul>
        )}
      </form>
      {message && <p className="picker-message">{message}</p>}
      <div className="picker-map">
        <MapContainer center={[22.6, 80.5]} zoom={5} minZoom={3} worldCopyJump
          scrollWheelZoom className="picker-leaflet" aria-label="Pick a place on the map">
          <TileLayer key={basemap.url} url={basemap.url} attribution={basemap.attribution} maxZoom={18} />
          <ClickToPick onPick={(lat, lon) => pick(lat, lon)} />
          <FlyTo place={place} />
          {place && (
            <>
              <Rectangle bounds={[[place.lat - HALF, place.lon - HALF], [place.lat + HALF, place.lon + HALF]]}
                pathOptions={{ color: "#ffffff", weight: 1.5, dashArray: "5 4", fillColor: "#3b82f6", fillOpacity: 0.12, className: "aoi-box" }} />
              <Marker position={[place.lat, place.lon]} icon={pinIcon} />
            </>
          )}
        </MapContainer>
        <div className="map-style" role="group" aria-label="Basemap">
          <button type="button" aria-pressed={style === "satellite"} onClick={() => setStyle("satellite")}>Satellite</button>
          <button type="button" aria-pressed={style === "map"} onClick={() => setStyle("map")}>Map</button>
        </div>
        {!place && <div className="map-hint">Click on the map to set the analysis window</div>}
        {place && (
          <div className="aoi-label mono">AOI · {place.lat.toFixed(3)}°, {place.lon.toFixed(3)}° · 10 × 10 km</div>
        )}
      </div>
    </div>
  );
}
