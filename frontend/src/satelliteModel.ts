import * as THREE from "three";

/**
 * Procedural Sentinel-1-style spacecraft with physically based materials:
 * MLI-foil bus, 12-tile C-band SAR antenna on one side, segmented solar wing on the
 * other, X-band dish and star trackers. Built in metres-ish units (~10 m wingspan),
 * then scaled by the caller. Local axes: -Y points to Earth (nadir), +Z along track.
 */

function canvas(w: number, h: number, draw: (g: CanvasRenderingContext2D) => void): HTMLCanvasElement {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  draw(c.getContext("2d")!);
  return c;
}

function seeded(seed: number) {
  let s = seed;
  return () => { s = (s * 16807) % 2147483647; return (s - 1) / 2147483646; };
}

/** Crinkled multi-layer insulation: a noisy height field turned into a normal map. */
function foilNormalMap(): THREE.Texture {
  const size = 256;
  const rand = seeded(7);
  const height = new Float32Array(size * size);
  for (let k = 0; k < 140; k++) {
    const cx = rand() * size, cy = rand() * size, r = 6 + rand() * 30, a = (rand() - 0.5) * 0.9;
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
      const d = Math.hypot(x - cx, y - cy);
      if (d < r) height[y * size + x] += a * (1 - d / r);
    }
  }
  const c = canvas(size, size, (g) => {
    const img = g.createImageData(size, size);
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
      const h = (xx: number, yy: number) => height[((yy + size) % size) * size + ((xx + size) % size)];
      const dx = h(x + 1, y) - h(x - 1, y);
      const dy = h(x, y + 1) - h(x, y - 1);
      const n = new THREE.Vector3(-dx * 2.2, -dy * 2.2, 1).normalize();
      const i = (y * size + x) * 4;
      img.data[i] = (n.x * 0.5 + 0.5) * 255;
      img.data[i + 1] = (n.y * 0.5 + 0.5) * 255;
      img.data[i + 2] = (n.z * 0.5 + 0.5) * 255;
      img.data[i + 3] = 255;
    }
    g.putImageData(img, 0, 0);
  });
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  return t;
}

function solarCells(): THREE.Texture {
  const c = canvas(512, 256, (g) => {
    g.fillStyle = "#c9ccd1"; // substrate between cells
    g.fillRect(0, 0, 512, 256);
    const cols = 16, rows = 8, gap = 2;
    const cw = 512 / cols, ch = 256 / rows;
    for (let r = 0; r < rows; r++) for (let q = 0; q < cols; q++) {
      const x = q * cw + gap, y = r * ch + gap, w = cw - gap * 2, h = ch - gap * 2;
      const grad = g.createLinearGradient(x, y, x + w, y + h);
      grad.addColorStop(0, "#0d1b3a");
      grad.addColorStop(1, "#16285a");
      g.fillStyle = grad;
      g.fillRect(x, y, w, h);
      g.strokeStyle = "rgba(200,210,225,0.55)"; // busbars
      g.lineWidth = 0.8;
      for (let k = 1; k < 4; k++) { g.beginPath(); g.moveTo(x + (w * k) / 4, y); g.lineTo(x + (w * k) / 4, y + h); g.stroke(); }
    }
  });
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}

function sarTiles(): THREE.Texture {
  const c = canvas(1024, 128, (g) => {
    g.fillStyle = "#2a2e35";
    g.fillRect(0, 0, 1024, 128);
    const tiles = 12;
    const tw = 1024 / tiles;
    for (let t = 0; t < tiles; t++) {
      g.fillStyle = t % 2 ? "#3a3f47" : "#353a42";
      g.fillRect(t * tw + 2, 2, tw - 4, 124);
      g.fillStyle = "rgba(255,255,255,0.06)"; // radiating sub-arrays
      for (let k = 0; k < 10; k++) g.fillRect(t * tw + 8 + k * ((tw - 16) / 10), 10, 3, 108);
    }
  });
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}

export function buildSatellite(): THREE.Group {
  const sat = new THREE.Group();
  const foil = foilNormalMap();

  const gold = new THREE.MeshPhysicalMaterial({ color: 0xb8862b, metalness: 1, roughness: 0.32,
    normalMap: foil, normalScale: new THREE.Vector2(0.9, 0.9), clearcoat: 0.4, clearcoatRoughness: 0.4 });
  const silverFoil = new THREE.MeshPhysicalMaterial({ color: 0xc9ced6, metalness: 1, roughness: 0.28,
    normalMap: foil, normalScale: new THREE.Vector2(0.7, 0.7) });
  const radiator = new THREE.MeshStandardMaterial({ color: 0xe9ebee, metalness: 0.05, roughness: 0.55 });
  const darkMetal = new THREE.MeshStandardMaterial({ color: 0x2b2f36, metalness: 0.7, roughness: 0.45 });
  const aluminium = new THREE.MeshStandardMaterial({ color: 0xb9bec6, metalness: 0.95, roughness: 0.3 });

  // Bus: gold MLI on four sides, white radiators on ±X.
  const bus = new THREE.Mesh(new THREE.BoxGeometry(2.2, 2.0, 3.2),
    [radiator, radiator, gold, silverFoil, gold, gold]);
  sat.add(bus);
  const busTop = new THREE.Mesh(new THREE.BoxGeometry(2.25, 0.08, 3.25), darkMetal);
  busTop.position.y = 1.04;
  sat.add(busTop);

  // C-band SAR antenna (≈12 m × 0.8 m) on +X side, tilted towards nadir.
  const sar = new THREE.Group();
  const sarPanel = new THREE.Mesh(new THREE.BoxGeometry(0.12, 0.9, 12.0), [
    new THREE.MeshStandardMaterial({ map: sarTiles(), metalness: 0.35, roughness: 0.6 }),
    radiator, radiator, radiator, radiator, radiator,
  ]);
  sar.add(sarPanel);
  for (const z of [-2.5, 2.5]) {
    const strut = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, 1.1), aluminium);
    strut.rotation.z = Math.PI / 2;
    strut.position.set(-0.55, 0, z);
    sar.add(strut);
  }
  sar.position.set(1.75, -0.2, 0);
  sar.rotation.z = -0.35;
  sat.add(sar);

  // Solar wing on −X: boom, yoke, then four hinged panels.
  const wing = new THREE.Group();
  const boom = new THREE.Mesh(new THREE.CylinderGeometry(0.07, 0.07, 1.6), aluminium);
  boom.rotation.z = Math.PI / 2;
  boom.position.x = -0.8;
  wing.add(boom);
  const cells = solarCells();
  const cellMat = new THREE.MeshPhysicalMaterial({ map: cells, metalness: 0.55, roughness: 0.22,
    clearcoat: 1, clearcoatRoughness: 0.08, envMapIntensity: 1.2 });
  const backMat = new THREE.MeshStandardMaterial({ color: 0x8a8f96, metalness: 0.4, roughness: 0.6 });
  for (let i = 0; i < 4; i++) {
    const panel = new THREE.Mesh(new THREE.BoxGeometry(2.4, 0.05, 2.6),
      [backMat, backMat, cellMat, backMat, backMat, backMat]);
    panel.position.x = -1.6 - 1.25 - i * 2.48;
    wing.add(panel);
    const hinge = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.07, 2.6), darkMetal);
    hinge.position.x = -1.6 - i * 2.48;
    wing.add(hinge);
  }
  wing.position.set(-1.1, 0.2, 0);
  wing.rotation.x = 0.35; // sun-tracking tilt
  sat.add(wing);

  // X-band data downlink dish facing nadir.
  const dishProfile = Array.from({ length: 12 }, (_, i) => new THREE.Vector2(i * 0.06, (i * 0.06) ** 2 * 0.9));
  const dish = new THREE.Mesh(new THREE.LatheGeometry(dishProfile, 32),
    new THREE.MeshStandardMaterial({ color: 0xe5e7ea, metalness: 0.6, roughness: 0.35, side: THREE.DoubleSide }));
  dish.rotation.x = Math.PI;
  dish.position.set(0.3, -1.45, 0.6);
  sat.add(dish);
  const feed = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 0.45), aluminium);
  feed.position.set(0.3, -1.25, 0.6);
  sat.add(feed);

  // Star trackers and thrusters.
  for (const [x, z] of [[0.6, -1.2], [-0.6, -1.2]]) {
    const tracker = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.18, 0.4, 20), darkMetal);
    tracker.position.set(x, 1.25, z);
    sat.add(tracker);
    const baffle = new THREE.Mesh(new THREE.CylinderGeometry(0.1, 0.1, 0.05, 20),
      new THREE.MeshStandardMaterial({ color: 0x050608, roughness: 0.2 }));
    baffle.position.set(x, 1.46, z);
    sat.add(baffle);
  }
  for (const [x, z] of [[0.8, 1.62], [-0.8, 1.62], [0.8, -1.62], [-0.8, -1.62]]) {
    const nozzle = new THREE.Mesh(new THREE.ConeGeometry(0.09, 0.22, 16, 1, true), aluminium);
    nozzle.rotation.x = z > 0 ? Math.PI / 2 : -Math.PI / 2;
    nozzle.position.set(x, -0.8, z);
    sat.add(nozzle);
  }

  sat.traverse((obj) => { obj.castShadow = false; obj.receiveShadow = false; });
  return sat;
}
