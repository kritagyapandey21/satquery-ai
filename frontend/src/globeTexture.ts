import { geoEquirectangular, geoGraticule10, geoPath } from "d3-geo";
import { feature } from "topojson-client";
import type { GeometryCollection, Topology } from "topojson-specification";
import countriesTopo from "world-atlas/countries-110m.json";

export type GlobePalette = {
  oceanTop: string;
  oceanBottom: string;
  land: string;
  highlight: string;
  grid: string;
};

export const PALETTES: Record<"dark" | "light", GlobePalette> = {
  dark: { oceanTop: "#06182c", oceanBottom: "#020a14", land: "#5eead4", highlight: "#fbbf24", grid: "rgba(94,234,212,0.07)" },
  light: { oceanTop: "#123d63", oceanBottom: "#0a2742", land: "#a7f3d0", highlight: "#fcd34d", grid: "rgba(167,243,208,0.10)" },
};

const INDIA_ID = "356";

/** Equirectangular texture: dotted continents (India highlighted) on a deep ocean. */
export function buildGlobeTexture(palette: GlobePalette, width = 4096): HTMLCanvasElement {
  const height = width / 2;
  const topo = countriesTopo as unknown as Topology<{ countries: GeometryCollection }>;
  const countries = feature(topo, topo.objects.countries) as unknown as GeoJSON.FeatureCollection;

  // 1) Low-res land mask (0 ocean, 1 land, 2 India) used to place dots.
  const maskW = 1440;
  const maskH = 720;
  const mask = document.createElement("canvas");
  mask.width = maskW;
  mask.height = maskH;
  const m = mask.getContext("2d", { willReadFrequently: true })!;
  const maskProjection = geoEquirectangular().scale(maskW / (2 * Math.PI)).translate([maskW / 2, maskH / 2]);
  const maskPath = geoPath(maskProjection, m);
  m.fillStyle = "#000";
  m.fillRect(0, 0, maskW, maskH);
  for (const country of countries.features) {
    m.beginPath();
    maskPath(country);
    m.fillStyle = String(country.id) === INDIA_ID ? "#f00" : "#0f0";
    m.fill();
  }
  const pixels = m.getImageData(0, 0, maskW, maskH).data;

  // 2) Final texture.
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d")!;
  const gradient = ctx.createLinearGradient(0, 0, 0, height);
  gradient.addColorStop(0, palette.oceanTop);
  gradient.addColorStop(0.5, palette.oceanBottom);
  gradient.addColorStop(1, palette.oceanTop);
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, width, height);

  const projection = geoEquirectangular().scale(width / (2 * Math.PI)).translate([width / 2, height / 2]);
  const path = geoPath(projection, ctx);
  ctx.strokeStyle = palette.grid;
  ctx.lineWidth = 2;
  ctx.beginPath();
  path(geoGraticule10());
  ctx.stroke();

  // Dots evenly spaced on the sphere: fewer per row towards the poles.
  const rows = 230;
  const dot = width / 1400;
  for (let r = 0; r < rows; r++) {
    const lat = 90 - (r + 0.5) * (180 / rows);
    const perRow = Math.max(1, Math.round(rows * 2 * Math.cos((lat * Math.PI) / 180)));
    for (let c = 0; c < perRow; c++) {
      const lon = -180 + (c + 0.5) * (360 / perRow);
      const mx = Math.min(maskW - 1, Math.floor(((lon + 180) / 360) * maskW));
      const my = Math.min(maskH - 1, Math.floor(((90 - lat) / 180) * maskH));
      const i = (my * maskW + mx) * 4;
      const india = pixels[i] > 128;
      const land = india || pixels[i + 1] > 128;
      if (!land) continue;
      const x = ((lon + 180) / 360) * width;
      const y = ((90 - lat) / 180) * height;
      ctx.fillStyle = india ? palette.highlight : palette.land;
      ctx.globalAlpha = india ? 1 : 0.85;
      ctx.beginPath();
      // Stretch dots horizontally near the poles so they look round on the sphere.
      const stretch = 1 / Math.max(0.25, Math.cos((lat * Math.PI) / 180));
      ctx.ellipse(x, y, dot * 1.6 * stretch, dot * 1.6, 0, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  ctx.globalAlpha = 1;
  return canvas;
}
