import { useEffect, useRef } from "react";
import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { buildGlobeTexture, PALETTES } from "./globeTexture";
import { buildSatellite } from "./satelliteModel";

type Target = { lat: number; lon: number } | null;
/** Screen position of the target in host pixels, called every frame in focus mode. */
export type ProjectFn = (x: number, y: number, visible: boolean) => void;
type Props = { mode: "hero" | "scan" | "focus"; target?: Target; className?: string; onProject?: ProjectFn };

// Earth textures (NASA Blue Marble derived, Solar System Scope, CC BY 4.0) served via jsDelivr
// from the three.js repository. Channels of the "brc" map: R = bump, G = roughness (low on
// oceans), B = clouds.
const TEX = "https://cdn.jsdelivr.net/gh/mrdoob/three.js@r170/examples/textures/planets/";
const DAY = `${TEX}earth_day_4096.jpg`;
const NIGHT = `${TEX}earth_night_4096.jpg`;
const BRC = `${TEX}earth_bump_roughness_clouds_4096.jpg`;

const ORBIT_R = 1.16;

function latLonToVec(lat: number, lon: number, r = 1): THREE.Vector3 {
  const phi = THREE.MathUtils.degToRad(90 - lat);
  const theta = THREE.MathUtils.degToRad(lon + 180);
  return new THREE.Vector3(-r * Math.sin(phi) * Math.cos(theta), r * Math.cos(phi),
    r * Math.sin(phi) * Math.sin(theta));
}

const earthVertex = /* glsl */ `
  varying vec2 vUv; varying vec3 vNormalW; varying vec3 vPosW;
  void main() {
    vUv = uv;
    vNormalW = normalize(mat3(modelMatrix) * normal);
    vec4 world = modelMatrix * vec4(position, 1.0);
    vPosW = world.xyz;
    gl_Position = projectionMatrix * viewMatrix * world;
  }`;

const earthFragment = /* glsl */ `
  uniform sampler2D dayMap; uniform sampler2D nightMap; uniform sampler2D brcMap;
  uniform vec3 sunDir; uniform float hasNight; uniform vec2 texel;
  varying vec2 vUv; varying vec3 vNormalW; varying vec3 vPosW;
  void main() {
    vec3 n0 = normalize(vNormalW);
    // Terrain relief from the bump channel (finite differences in a local east/north frame).
    float h = texture2D(brcMap, vUv).r;
    float hu = texture2D(brcMap, vUv + vec2(texel.x, 0.0)).r;
    float hv = texture2D(brcMap, vUv + vec2(0.0, texel.y)).r;
    vec3 east = normalize(cross(vec3(0.0, 1.0, 0.0), n0) + vec3(1e-4));
    vec3 north = normalize(cross(n0, east));
    vec3 n = normalize(n0 - (east * (hu - h) + north * (hv - h)) * 5.0);

    vec3 viewDir = normalize(cameraPosition - vPosW);
    float sunDot = dot(n, sunDir);
    float daylight = smoothstep(-0.18, 0.28, dot(n0, sunDir));
    vec3 day = texture2D(dayMap, vUv).rgb;
    vec3 night = texture2D(nightMap, vUv).rgb * hasNight;
    vec4 brc = texture2D(brcMap, vUv);
    float ocean = 1.0 - smoothstep(0.3, 0.6, brc.g);

    vec3 lit = day * (max(sunDot, 0.0) * 1.15 + 0.02);
    vec3 halfV = normalize(sunDir + viewDir);
    float spec = pow(max(dot(n, halfV), 0.0), 60.0) * ocean * 0.55;
    lit += vec3(1.0, 0.95, 0.85) * spec * daylight;
    lit *= 1.0 - brc.b * 0.35 * daylight; // soft cloud shadow
    vec3 color = mix(night * 1.6 * (1.0 - brc.b), lit, daylight);

    // Atmospheric scattering towards the limb, strongest on the day side.
    float fres = pow(1.0 - max(dot(viewDir, n0), 0.0), 3.0);
    color += vec3(0.30, 0.55, 1.0) * fres * (daylight * 0.9 + 0.05);
    gl_FragColor = vec4(color, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }`;

const cloudFragment = /* glsl */ `
  uniform sampler2D brcMap; uniform vec3 sunDir;
  varying vec2 vUv; varying vec3 vNormalW; varying vec3 vPosW;
  void main() {
    float c = texture2D(brcMap, vUv).b;
    float light = smoothstep(-0.15, 0.35, dot(normalize(vNormalW), sunDir));
    gl_FragColor = vec4(vec3(1.0) * (0.05 + light * 0.95), smoothstep(0.15, 0.85, c) * 0.85);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }`;

const haloVertex = /* glsl */ `
  varying vec3 vNormalW; varying vec3 vPosW;
  void main() {
    vNormalW = normalize(mat3(modelMatrix) * normal);
    vec4 world = modelMatrix * vec4(position, 1.0); vPosW = world.xyz;
    gl_Position = projectionMatrix * viewMatrix * world;
  }`;

const haloFragment = /* glsl */ `
  uniform vec3 sunDir; varying vec3 vNormalW; varying vec3 vPosW;
  void main() {
    vec3 viewDir = normalize(cameraPosition - vPosW);
    float rim = 1.0 - abs(dot(viewDir, normalize(vNormalW)));
    float glow = pow(rim, 7.0);
    float sun = smoothstep(-0.35, 0.5, dot(normalize(vNormalW), sunDir));
    gl_FragColor = vec4(vec3(0.35, 0.62, 1.0) * glow * (sun * 1.4 + 0.05), glow * sun);
  }`;

export default function Globe({ mode, target = null, className, onProject }: Props) {
  const hostRef = useRef<HTMLDivElement>(null);
  const stateRef = useRef({ mode, target, onProject });
  stateRef.current = { mode, target, onProject };

  useEffect(() => {
    const host = hostRef.current!;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    host.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(32, 1, 0.001, 200);
    const pmrem = new THREE.PMREMGenerator(renderer);
    const envMap = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environment = envMap;

    const sunDir = new THREE.Vector3(-0.55, 0.35, 0.75).normalize();
    const sun = new THREE.DirectionalLight(0xfff4e6, 3.2);
    sun.position.copy(sunDir).multiplyScalar(10);
    scene.add(sun);
    scene.add(new THREE.AmbientLight(0x1a2233, 0.35));

    // ── Earth ──
    const loader = new THREE.TextureLoader();
    loader.setCrossOrigin("anonymous");
    const fallback = new THREE.CanvasTexture(buildGlobeTexture(PALETTES.dark, 2048));
    fallback.colorSpace = THREE.SRGBColorSpace;
    const blank = new THREE.DataTexture(new Uint8Array([0, 128, 0, 255]), 1, 1);
    blank.needsUpdate = true;
    const uniforms = {
      dayMap: { value: fallback as THREE.Texture },
      nightMap: { value: blank as THREE.Texture },
      brcMap: { value: blank as THREE.Texture },
      sunDir: { value: sunDir },
      hasNight: { value: 0 },
      texel: { value: new THREE.Vector2(1 / 4096, 1 / 2048) },
    };
    const cloudUniforms = { brcMap: { value: blank as THREE.Texture }, sunDir: { value: sunDir } };
    const anisotropy = renderer.capabilities.getMaxAnisotropy();

    const earthGroup = new THREE.Group();
    scene.add(earthGroup);
    const earth = new THREE.Mesh(new THREE.SphereGeometry(1, 192, 192),
      new THREE.ShaderMaterial({ uniforms, vertexShader: earthVertex, fragmentShader: earthFragment }));
    earthGroup.add(earth);
    const clouds = new THREE.Mesh(new THREE.SphereGeometry(1.008, 128, 128), new THREE.ShaderMaterial({
      uniforms: cloudUniforms, vertexShader: earthVertex, fragmentShader: cloudFragment,
      transparent: true, depthWrite: false }));
    clouds.visible = false;
    earthGroup.add(clouds);
    const halo = new THREE.Mesh(new THREE.SphereGeometry(1.045, 128, 128), new THREE.ShaderMaterial({
      uniforms: { sunDir: { value: sunDir } }, vertexShader: haloVertex, fragmentShader: haloFragment,
      side: THREE.BackSide, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }));
    scene.add(halo);

    const load = (url: string, srgb: boolean, apply: (t: THREE.Texture) => void) => loader.load(url, (t) => {
      t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
      t.anisotropy = anisotropy;
      apply(t);
    }, undefined, () => { /* offline: keep the procedural fallback */ });
    load(DAY, true, (t) => { uniforms.dayMap.value = t; });
    load(NIGHT, true, (t) => { uniforms.nightMap.value = t; uniforms.hasNight.value = 1; });
    load(BRC, false, (t) => { uniforms.brcMap.value = t; cloudUniforms.brcMap.value = t; clouds.visible = true; });

    // ── Stars: faint and varied ──
    const starCount = 3500;
    const starGeo = new THREE.BufferGeometry();
    const sp = new Float32Array(starCount * 3);
    const sc = new Float32Array(starCount * 3);
    for (let i = 0; i < starCount; i++) {
      const p = new THREE.Vector3().randomDirection().multiplyScalar(80);
      sp.set([p.x, p.y, p.z], i * 3);
      const b = Math.pow(Math.random(), 3) * 0.9 + 0.1;
      const warm = Math.random() < 0.2;
      sc.set([b * (warm ? 1 : 0.85), b * 0.9, b * (warm ? 0.8 : 1)], i * 3);
    }
    starGeo.setAttribute("position", new THREE.BufferAttribute(sp, 3));
    starGeo.setAttribute("color", new THREE.BufferAttribute(sc, 3));
    scene.add(new THREE.Points(starGeo, new THREE.PointsMaterial({ size: 1.3, sizeAttenuation: false,
      vertexColors: true, transparent: true, depthWrite: false })));

    // ── Satellite ──
    const satellite = buildSatellite();
    scene.add(satellite);

    // ── Scan visuals: imaging swath on the ground + target reticle ──
    const swathSegments = 90;
    const swathGeo = new THREE.BufferGeometry();
    const swathPos = new Float32Array((swathSegments + 1) * 2 * 3);
    const swathAlpha = new Float32Array((swathSegments + 1) * 2);
    const idx: number[] = [];
    for (let i = 0; i < swathSegments; i++) {
      const a = i * 2;
      idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);
    }
    swathGeo.setIndex(idx);
    swathGeo.setAttribute("position", new THREE.BufferAttribute(swathPos, 3));
    swathGeo.setAttribute("alpha", new THREE.BufferAttribute(swathAlpha, 1));
    const swath = new THREE.Mesh(swathGeo, new THREE.ShaderMaterial({
      vertexShader: `attribute float alpha; varying float vA;
        void main() { vA = alpha; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
      fragmentShader: `varying float vA; void main() { gl_FragColor = vec4(0.42, 0.78, 1.0, vA * 0.42); }`,
      transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide }));
    swath.visible = false;
    scene.add(swath);

    const reticle = new THREE.Group();
    const reticleMat = new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.9,
      depthWrite: false, side: THREE.DoubleSide });
    reticle.add(new THREE.Mesh(new THREE.RingGeometry(0.018, 0.0205, 64), reticleMat));
    for (let k = 0; k < 4; k++) {
      const tickMark = new THREE.Mesh(new THREE.PlaneGeometry(0.0022, 0.012), reticleMat);
      const a = (k * Math.PI) / 2;
      tickMark.position.set(Math.cos(a) * 0.028, Math.sin(a) * 0.028, 0);
      tickMark.rotation.z = a + Math.PI / 2;
      reticle.add(tickMark);
    }
    const pulseMat = new THREE.MeshBasicMaterial({ color: 0x8fd3ff, transparent: true, depthWrite: false,
      side: THREE.DoubleSide });
    const pulse = new THREE.Mesh(new THREE.RingGeometry(0.019, 0.0205, 64), pulseMat);
    reticle.add(pulse);
    reticle.visible = false;
    earthGroup.add(reticle);

    function resize() {
      const w = host.clientWidth || 1;
      const h = host.clientHeight || 1;
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    }
    const observer = new ResizeObserver(resize);
    observer.observe(host);
    resize();

    // Orbit basis p(a) = R (cos a u + sin a v); the hero orbit is inclined and passes over India.
    const india = latLonToVec(20, 80);
    const heroU = india.clone().normalize();
    const heroV = new THREE.Vector3().crossVectors(new THREE.Vector3(0.35, 1, 0.1).normalize(), heroU).normalize();
    const u = heroU.clone();
    const v = heroV.clone();
    let angle = -0.25;
    earthGroup.rotation.y = Math.atan2(-india.x, india.z) + 0.45;
    const clock = new THREE.Clock();
    const camLook = new THREE.Vector3(0.25, 0, 0);
    camera.position.set(-0.15, 0.25, 4.4);
    let snapped = false;
    let raf = 0;

    const orbitPoint = (a: number, r = ORBIT_R) =>
      u.clone().multiplyScalar(Math.cos(a) * r).add(v.clone().multiplyScalar(Math.sin(a) * r));

    function tick() {
      const dt = Math.min(clock.getDelta(), 0.05);
      const t = clock.elapsedTime;
      const { mode: m, target: tgt, onProject: project } = stateRef.current;
      const speed = reduced ? 0 : 1;
      const goalPos = new THREE.Vector3();
      const goalLook = new THREE.Vector3();
      const scanning = m === "scan" && !!tgt;
      const focusing = m === "focus" && !!tgt;

      if (focusing && tgt) {
        // Result reveal: turn the target to face the camera and move in close.
        const local = latLonToVec(tgt.lat, tgt.lon);
        const goalRot = Math.atan2(-local.x, local.z);
        let d = goalRot - earthGroup.rotation.y;
        d = Math.atan2(Math.sin(d), Math.cos(d));
        earthGroup.rotation.y += d * Math.min(1, dt * 1.2) + dt * 0.002 * speed;
        const world = local.clone().applyEuler(earthGroup.rotation).normalize();
        const gv = new THREE.Vector3().crossVectors(
          new THREE.Vector3().crossVectors(world, new THREE.Vector3(0.2, 1, 0).normalize()).normalize(), world).normalize();
        if (!snapped) { u.copy(world); v.copy(gv); angle = -0.6; snapped = true; }
        u.lerp(world, Math.min(1, dt * 2)).normalize();
        v.lerp(gv, Math.min(1, dt * 2));
        v.sub(u.clone().multiplyScalar(v.dot(u))).normalize();
        goalPos.copy(world).multiplyScalar(2.15).add(gv.clone().multiplyScalar(-0.18));
        goalLook.copy(world).multiplyScalar(0.9);
        angle += dt * 0.05 * speed;
        if (angle > 0.7) angle = -0.7;
        reticle.visible = true;
        reticle.position.copy(local.clone().multiplyScalar(1.003));
        reticle.lookAt(local.clone().multiplyScalar(2));
        reticle.scale.setScalar(1.6);
        const phase = (t * 0.55) % 1;
        pulse.scale.setScalar(1 + phase * 3);
        pulseMat.opacity = (1 - phase) * 0.8;
        satellite.scale.setScalar(0.0032);
      } else if (scanning && tgt) {
        reticle.scale.setScalar(1);
        const local = latLonToVec(tgt.lat, tgt.lon);
        const goalRot = Math.atan2(-local.x, local.z);
        let d = goalRot - earthGroup.rotation.y;
        d = Math.atan2(Math.sin(d), Math.cos(d));
        earthGroup.rotation.y += d * Math.min(1, dt * 1.4);
        const world = local.clone().applyEuler(earthGroup.rotation).normalize();
        const n = new THREE.Vector3().crossVectors(world, new THREE.Vector3(0.2, 1, 0).normalize()).normalize();
        const gu = world.clone();
        const gv = new THREE.Vector3().crossVectors(n, world).normalize();
        if (!snapped) { u.copy(gu); v.copy(gv); angle = -0.9; snapped = true; }
        u.lerp(gu, Math.min(1, dt * 2)).normalize();
        v.lerp(gv, Math.min(1, dt * 2));
        v.sub(u.clone().multiplyScalar(v.dot(u))).normalize();
        goalPos.copy(world).multiplyScalar(3.0).add(new THREE.Vector3(0, 0.35, 0)).add(gv.clone().multiplyScalar(-0.4));
        goalLook.copy(world).multiplyScalar(0.35);
        angle += dt * 0.16 * speed; // sweep across the target so the pass is always visible
        if (angle > 0.9) angle = -0.9;
        reticle.visible = true;
        reticle.position.copy(local.clone().multiplyScalar(1.003));
        reticle.lookAt(local.clone().multiplyScalar(2));
        const phase = (t * 0.7) % 1;
        pulse.scale.setScalar(1 + phase * 2.4);
        pulseMat.opacity = (1 - phase) * 0.7;
        satellite.scale.setScalar(0.0045);
      } else {
        snapped = false;
        earthGroup.rotation.y += dt * 0.012 * speed;
        u.lerp(heroU, Math.min(1, dt)).normalize();
        v.lerp(heroV, Math.min(1, dt));
        v.sub(u.clone().multiplyScalar(v.dot(u))).normalize();
        angle += dt * 0.035 * speed;
        goalPos.set(-0.15 + Math.sin(t * 0.05) * 0.08, 0.25 + Math.sin(t * 0.07) * 0.04, 4.4);
        goalLook.set(0.25, 0, 0);
        reticle.visible = false;
        satellite.scale.setScalar(0.011);
      }
      camera.position.lerp(goalPos, Math.min(1, dt * 1.1));
      camLook.lerp(goalLook, Math.min(1, dt * 1.1));
      camera.lookAt(camLook);

      // Satellite: nadir pointing (-Y to Earth), +Z along the velocity.
      const pos = orbitPoint(angle);
      const ahead = orbitPoint(angle + 0.01).sub(pos).normalize();
      const up = pos.clone().normalize();
      const xAxis = new THREE.Vector3().crossVectors(up, ahead).normalize();
      satellite.position.copy(pos);
      satellite.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(xAxis, up, ahead));

      if (scanning) {
        swath.visible = true;
        const width = 0.03;
        for (let i = 0; i <= swathSegments; i++) {
          const a = angle - 0.55 + (i / swathSegments) * 0.55;
          const ground = orbitPoint(a, 1.004);
          const side = new THREE.Vector3().crossVectors(ground, orbitPoint(a + 0.01, 1.004).sub(ground))
            .normalize().multiplyScalar(width);
          const l = ground.clone().add(side);
          const r = ground.clone().sub(side);
          swathPos.set([l.x, l.y, l.z, r.x, r.y, r.z], i * 6);
          const fade = Math.pow(i / swathSegments, 1.5);
          swathAlpha[i * 2] = fade;
          swathAlpha[i * 2 + 1] = fade;
        }
        swathGeo.attributes.position.needsUpdate = true;
        swathGeo.attributes.alpha.needsUpdate = true;
        swathGeo.computeBoundingSphere();
      } else {
        swath.visible = false;
      }

      clouds.rotation.y += dt * 0.004 * speed;
      if (focusing && project) {
        const p = reticle.getWorldPosition(new THREE.Vector3());
        const facing = p.clone().normalize().dot(camera.position.clone().sub(p).normalize()) > 0.1;
        p.project(camera);
        project((p.x + 1) / 2 * host.clientWidth, (1 - p.y) / 2 * host.clientHeight, facing);
      }
      renderer.render(scene, camera);
      raf = requestAnimationFrame(tick);
    }
    raf = requestAnimationFrame(tick);

    return () => {
      cancelAnimationFrame(raf);
      observer.disconnect();
      scene.traverse((obj) => {
        const mesh = obj as THREE.Mesh;
        mesh.geometry?.dispose?.();
        const mat = mesh.material as THREE.Material | THREE.Material[] | undefined;
        (Array.isArray(mat) ? mat : mat ? [mat] : []).forEach((item) => item.dispose());
      });
      [uniforms.dayMap.value, uniforms.nightMap.value, uniforms.brcMap.value, envMap].forEach((tex) => tex?.dispose());
      pmrem.dispose();
      renderer.dispose();
      renderer.domElement.remove();
    };
  }, []);

  return <div ref={hostRef} className={`globe ${className ?? ""}`} aria-hidden="true" />;
}
