import { useEffect, useRef, type PointerEventHandler } from "react";
import type {
  CodingPermission,
  CodingSessionSummary,
  CoreState,
  GpuTelemetry,
  Mission,
  PeerTelemetry,
  RegistryModel,
} from "../types";
import { findModelTarget } from "../utils/targets";

export interface CoreSwarmNode {
  id: string;
  label: string;
  active: boolean;
  tone: "cyan" | "amber" | "emerald" | "crimson";
}

interface JarvisCoreProps {
  state: CoreState;
  getAudioLevel: () => number;
  getSpectrum: () => Uint8Array | null;
  gpus: GpuTelemetry[];
  swarmNodes?: CoreSwarmNode[];
  size?: number;
  title?: string;
  onClick?: () => void;
  onPointerDown?: PointerEventHandler<HTMLCanvasElement>;
  onPointerUp?: PointerEventHandler<HTMLCanvasElement>;
  onPointerCancel?: PointerEventHandler<HTMLCanvasElement>;
}

export function buildCoreSwarmNodes(
  missions: Mission[] = [],
  sessions: CodingSessionSummary[] = [],
  peers: PeerTelemetry[] = [],
  models: RegistryModel[] = [],
  permissions: CodingPermission[] = [],
): CoreSwarmNode[] {
  const nodes: CoreSwarmNode[] = [];
  const permSessionIds = new Set(permissions.map((p) => p.sessionID));
  // Hidden from the chat by the user: not drawn either.
  const activeMissions = missions.filter(
    (m) => !m.hidden_at && ["running", "reviewing", "awaiting_user"].includes(m.status),
  );
  const missionSessionIds = new Set(
    activeMissions.flatMap((m) => m.tasks.map((t) => t.opencode_session_id).filter(Boolean)),
  );
  const busyLabels = new Set<string>();

  for (const m of activeMissions) {
    for (const task of m.tasks) {
      if (task.status !== "running" && task.status !== "waiting_permission" && task.status !== "waiting_input") continue;
      const target = (task.target || findModelTarget(task.model_id, models) || "SYCL1").toUpperCase();
      const hasPerm =
        task.status === "waiting_permission" ||
        task.status === "waiting_input" ||
        Boolean(task.opencode_session_id && permSessionIds.has(task.opencode_session_id));
      const isPeer = target !== "SYCL1" && target !== "SYCL0" && target !== "ALL";
      busyLabels.add(target);
      nodes.push({
        id: `task:${task.id}`,
        label: target,
        active: true,
        tone: hasPerm ? "crimson" : isPeer ? "emerald" : "amber",
      });
    }
  }

  for (const s of sessions) {
    if (s.hidden_at) continue;
    if (missionSessionIds.has(s.id)) continue;
    if (!s.status?.type || s.status.type === "idle") continue;
    const target = (findModelTarget(s.model_id, models) || "SYCL1").toUpperCase();
    const hasPerm = permSessionIds.has(s.id);
    const isPeer = target !== "SYCL1" && target !== "SYCL0" && target !== "ALL";
    busyLabels.add(target);
    nodes.push({
      id: `sess:${s.id}`,
      label: target,
      active: true,
      tone: hasPerm ? "crimson" : isPeer ? "emerald" : "amber",
    });
  }

  for (const peer of peers) {
    if (!peer.up) continue;
    const label = peer.id.toUpperCase();
    if (busyLabels.has(label)) continue;
    nodes.push({
      id: `peer:${peer.id}`,
      label,
      active: false,
      tone: "emerald",
    });
  }

  return nodes.slice(0, 8);
}

// --- Palette & Color Math ----------------------------------------------------

type RGB = [number, number, number];

interface StateTheme {
  primary: RGB;
  secondary: RGB;
  accent: RGB;
  spin: number;
  pulseRate: number;
  energy: number;
}

const THEMES: Record<CoreState, StateTheme> = {
  idle: {
    primary: [56, 232, 255],
    secondary: [110, 200, 255],
    accent: [245, 178, 60],
    spin: 0.36,
    pulseRate: 0.72,
    energy: 0.28,
  },
  listening: {
    primary: [74, 248, 255],
    secondary: [46, 229, 157],
    accent: [185, 255, 232],
    spin: 0.88,
    pulseRate: 1.45,
    energy: 0.78,
  },
  loading: {
    primary: [245, 166, 35],
    secondary: [255, 212, 108],
    accent: [56, 232, 255],
    spin: 1.55,
    pulseRate: 1.9,
    energy: 0.85,
  },
  thinking: {
    primary: [255, 184, 68],
    secondary: [56, 232, 255],
    accent: [255, 236, 170],
    spin: 1.28,
    pulseRate: 2.15,
    energy: 0.94,
  },
  speaking: {
    primary: [56, 232, 255],
    secondary: [255, 186, 66],
    accent: [222, 252, 255],
    spin: 0.92,
    pulseRate: 1.65,
    energy: 0.9,
  },
  alert: {
    primary: [255, 77, 94],
    secondary: [255, 148, 64],
    accent: [255, 212, 218],
    spin: 1.85,
    pulseRate: 2.4,
    energy: 1.0,
  },
};

const TONE_RGB: Record<CoreSwarmNode["tone"], RGB> = {
  cyan: [56, 232, 255],
  amber: [245, 166, 35],
  emerald: [46, 229, 157],
  crimson: [255, 77, 94],
};

function rgba(c: RGB, a: number): string {
  return `rgba(${Math.round(c[0])},${Math.round(c[1])},${Math.round(c[2])},${Math.max(0, Math.min(1, a)).toFixed(3)})`;
}

function lerpRgb(cur: RGB, target: RGB, k: number): void {
  cur[0] += (target[0] - cur[0]) * k;
  cur[1] += (target[1] - cur[1]) * k;
  cur[2] += (target[2] - cur[2]) * k;
}

// --- Precomputed 3D Fibonacci Geodesic Neural Sphere -------------------------

interface Vec3 {
  x: number;
  y: number;
  z: number;
  phase: number;
}

interface SphereEdge {
  a: number;
  b: number;
}

const NODE_COUNT = 44;
const SPHERE_NODES: Vec3[] = [];
const SPHERE_EDGES: SphereEdge[] = [];
const NODE_ADJ: number[][] = Array.from({ length: NODE_COUNT }, () => []);

(() => {
  const goldenAngle = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < NODE_COUNT; i++) {
    const y = 1 - (i / (NODE_COUNT - 1)) * 2;
    const rad = Math.sqrt(Math.max(0, 1 - y * y));
    const theta = goldenAngle * i;
    SPHERE_NODES.push({
      x: Math.cos(theta) * rad,
      y,
      z: Math.sin(theta) * rad,
      phase: i * 1.6180339,
    });
  }
  const maxDistSq = 0.67 * 0.67;
  for (let i = 0; i < NODE_COUNT; i++) {
    for (let j = i + 1; j < NODE_COUNT; j++) {
      const dx = SPHERE_NODES[i].x - SPHERE_NODES[j].x;
      const dy = SPHERE_NODES[i].y - SPHERE_NODES[j].y;
      const dz = SPHERE_NODES[i].z - SPHERE_NODES[j].z;
      if (dx * dx + dy * dy + dz * dz <= maxDistSq) {
        const edgeIdx = SPHERE_EDGES.length;
        SPHERE_EDGES.push({ a: i, b: j });
        NODE_ADJ[i].push(edgeIdx);
        NODE_ADJ[j].push(edgeIdx);
      }
    }
  }
})();

interface ProjectedPoint {
  x: number;
  y: number;
  z: number;
  scale: number;
}

interface SynapticPulse {
  edgeIdx: number;
  u: number;
  dir: 1 | -1;
  speed: number;
  accent: boolean;
}

interface Shockwave {
  r: number;
  maxR: number;
  alpha: number;
  color: RGB;
}

function rotate3D(
  x: number,
  y: number,
  z: number,
  cosX: number,
  sinX: number,
  cosY: number,
  sinY: number,
  cosZ: number,
  sinZ: number,
): [number, number, number] {
  // Rotate around Y
  const x1 = x * cosY + z * sinY;
  const z1 = -x * sinY + z * cosY;
  // Rotate around X
  const y2 = y * cosX - z1 * sinX;
  const z2 = y * sinX + z1 * cosX;
  // Rotate around Z
  const x3 = x1 * cosZ - y2 * sinZ;
  const y3 = x1 * sinZ + y2 * cosZ;
  return [x3, y3, z2];
}

function drawRoundedPill(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
): void {
  const rad = Math.min(r, w * 0.5, h * 0.5);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.lineTo(x + w - rad, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + rad);
  ctx.lineTo(x + w, y + h - rad);
  ctx.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
  ctx.lineTo(x + rad, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - rad);
  ctx.lineTo(x, y + rad);
  ctx.quadraticCurveTo(x, y, x + rad, y);
  ctx.closePath();
}

// --- Component ---------------------------------------------------------------

export function JarvisCore({
  state,
  getAudioLevel,
  getSpectrum,
  gpus,
  swarmNodes = [],
  size = 188,
  title,
  onClick,
  onPointerDown,
  onPointerUp,
  onPointerCancel,
}: JarvisCoreProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const stateRef = useRef(state);
  const gpusRef = useRef(gpus);
  const swarmRef = useRef(swarmNodes);
  // Keep callback refs so parent re-renders NEVER tear down the rAF loop!
  const getAudioLevelRef = useRef(getAudioLevel);
  const getSpectrumRef = useRef(getSpectrum);
  const pointerRef = useRef({
    hover: false,
    pressed: false,
    nx: 0,
    ny: 0,
  });

  stateRef.current = state;
  gpusRef.current = gpus;
  swarmRef.current = swarmNodes;
  getAudioLevelRef.current = getAudioLevel;
  getSpectrumRef.current = getSpectrum;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(size * dpr);
    canvas.height = Math.round(size * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const reducedMotion =
      typeof window !== "undefined" &&
      window.matchMedia &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const motionMul = reducedMotion ? 0.25 : 1;

    // Interpolated animation state
    const initTheme = THEMES[stateRef.current];
    const curPrimary: RGB = [...initTheme.primary];
    const curSecondary: RGB = [...initTheme.secondary];
    const curAccent: RGB = [...initTheme.accent];
    let curSpin = initTheme.spin;
    let curEnergy = initTheme.energy;
    let curPulseRate = initTheme.pulseRate;

    let smoothLevel = 0;
    let prevAudioPeak = 0;
    let lastWaveAt = 0;
    let prevState: CoreState = stateRef.current;
    let prevActiveAgents = swarmRef.current.filter((n) => n.active).length;
    let swarmLoadSmooth = Math.min(1, prevActiveAgents / 3);
    let hoverAmt = 0;
    let pressAmt = 0;
    let tiltX = 0;
    let tiltY = 0;
    let rotY = 0;
    let rotX = 0.28;
    let rotZ = 0;
    let ringPhaseA = 0;
    let ringPhaseB = 0;
    let bezelPhase = 0;
    let swarmPhase = 0;
    let g0RatioSmooth = 0;
    let g1RatioSmooth = 0;

    // Reusable projected vertex buffer
    const projected: ProjectedPoint[] = Array.from({ length: NODE_COUNT }, () => ({
      x: 0,
      y: 0,
      z: 0,
      scale: 1,
    }));

    // Synaptic cascade pulses traveling across neural mesh edges (pool of 18, scaled by active swarm!)
    const MAX_PULSES = 18;
    const pulses: SynapticPulse[] = Array.from({ length: MAX_PULSES }, (_, i) => ({
      edgeIdx: (i * 7) % Math.max(1, SPHERE_EDGES.length),
      u: (i / MAX_PULSES) % 1,
      dir: i % 2 === 0 ? 1 : -1,
      speed: 0.72 + (i % 4) * 0.22,
      accent: i % 3 === 0,
    }));

    // Shockwave sonar rings
    const shockwaves: Shockwave[] = [];
    const emitShockwave = (color: RGB, maxMul = 1.04, startAlpha = 0.55) => {
      if (shockwaves.length >= 4) shockwaves.shift();
      shockwaves.push({
        r: size * 0.11,
        maxR: size * 0.4 * maxMul,
        alpha: startAlpha,
        color: [...color],
      });
    };

    // Preallocated wave sample points
    const WAVE_PTS = 56;
    const waveX = new Float32Array(WAVE_PTS);
    const waveY = new Float32Array(WAVE_PTS);

    // Preallocated 3D ring buffers
    const RING_SEGS = 48;
    const ringPtsA: ProjectedPoint[] = Array.from({ length: RING_SEGS }, () => ({
      x: 0,
      y: 0,
      z: 0,
      scale: 1,
    }));
    const ringPtsB: ProjectedPoint[] = Array.from({ length: RING_SEGS }, () => ({
      x: 0,
      y: 0,
      z: 0,
      scale: 1,
    }));
    const swarmTrackPts: ProjectedPoint[] = Array.from({ length: RING_SEGS }, () => ({
      x: 0,
      y: 0,
      z: 0,
      scale: 1,
    }));

    let raf = 0;
    let prevMs = performance.now();

    const drawRingHalf = (
      pts: ProjectedPoint[],
      front: boolean,
      color: RGB,
      lineWidth: number,
      baseAlpha: number,
      segmented: boolean,
      beacons: number[],
      beaconColor: RGB,
    ) => {
      const n = pts.length;
      ctx.lineWidth = lineWidth;
      ctx.lineCap = "round";

      for (let i = 0; i < n; i++) {
        if (segmented && i % 16 >= 11) continue;
        const p0 = pts[i];
        const p1 = pts[(i + 1) % n];
        const zMid = (p0.z + p1.z) * 0.5;
        if (front ? zMid < 0 : zMid >= 0) continue;

        const depthFactor = front
          ? 0.58 + Math.min(0.42, zMid * 0.015)
          : 0.22 + Math.max(0, 0.22 + zMid * 0.008);
        ctx.strokeStyle = rgba(color, baseAlpha * depthFactor);
        ctx.beginPath();
        ctx.moveTo(p0.x, p0.y);
        ctx.lineTo(p1.x, p1.y);
        ctx.stroke();
      }

      // Orbiting carrier beads on the ring
      for (const bIdx of beacons) {
        const p = pts[bIdx % n];
        if (front ? p.z < 0 : p.z >= 0) continue;
        const br = (front ? 2.1 : 1.35) * p.scale * (size / 188);
        ctx.fillStyle = rgba(beaconColor, front ? 0.92 : 0.35);
        ctx.beginPath();
        ctx.arc(p.x, p.y, Math.max(1.1, br), 0, Math.PI * 2);
        ctx.fill();
      }
    };

    const draw = (tMs: number) => {
      raf = requestAnimationFrame(draw);
      // Skip frames while the page or this canvas (e.g. in a hidden workspace tab) is not shown.
      if (document.hidden || canvas.getClientRects().length === 0) {
        prevMs = tMs;
        return;
      }

      const dt = Math.min(0.05, Math.max(0.001, (tMs - prevMs) * 0.001));
      prevMs = tMs;
      const t = tMs * 0.001;

      const st = stateRef.current;
      const swarm = swarmRef.current;
      const activeSwarm = swarm.filter((n) => n.active);
      const standbyPeers = swarm.filter((n) => !n.active);
      const activeCount = activeSwarm.length;
      const hasApprovalPending = activeSwarm.some((n) => n.tone === "crimson");

      // Smoothly ramp swarm orchestration intensity based on active agent count
      const targetSwarmLoad = Math.min(1, activeCount / 3);
      swarmLoadSmooth += (targetSwarmLoad - swarmLoadSmooth) * (1 - Math.exp(-dt * 4.5));

      if (activeCount > prevActiveAgents) {
        // New agent spun up — emit a crisp command shockwave!
        const newest = activeSwarm[activeSwarm.length - 1];
        emitShockwave(newest ? TONE_RGB[newest.tone] : [245, 166, 35], 1.08, 0.62);
      }
      prevActiveAgents = activeCount;

      const theme = THEMES[st];
      const lerpK = 1 - Math.exp(-dt * 6.5);

      // Blend subtle orchestration energy into secondary/accent when idle + controlling a swarm
      const targetPrimary: RGB =
        st === "idle" && activeCount >= 2
          ? [
              theme.primary[0] * (1 - swarmLoadSmooth * 0.22) + 245 * (swarmLoadSmooth * 0.22),
              theme.primary[1] * (1 - swarmLoadSmooth * 0.14) + 210 * (swarmLoadSmooth * 0.14),
              theme.primary[2] * (1 - swarmLoadSmooth * 0.22) + 120 * (swarmLoadSmooth * 0.22),
            ]
          : theme.primary;
      const targetSecondary: RGB =
        st === "idle" && activeCount >= 1
          ? activeSwarm.some((n) => n.tone === "emerald")
            ? [46, 229, 157]
            : [245, 166, 35]
          : theme.secondary;

      lerpRgb(curPrimary, targetPrimary, lerpK);
      lerpRgb(curSecondary, targetSecondary, lerpK);
      lerpRgb(curAccent, theme.accent, lerpK);
      curSpin += (theme.spin + swarmLoadSmooth * 0.38 - curSpin) * lerpK;
      curEnergy += (Math.min(1, theme.energy + swarmLoadSmooth * 0.28) - curEnergy) * lerpK;
      curPulseRate += (theme.pulseRate + swarmLoadSmooth * 0.65 - curPulseRate) * lerpK;

      if (st !== prevState) {
        emitShockwave(theme.primary, 1.06, 0.62);
        prevState = st;
      }

      const rawLevel = getAudioLevelRef.current();
      smoothLevel = smoothLevel * 0.76 + rawLevel * 0.24;

      // Audio spike shockwave during voice activity
      if (
        (st === "speaking" || st === "listening") &&
        rawLevel > 0.34 &&
        rawLevel - prevAudioPeak > 0.12 &&
        t - lastWaveAt > 0.36
      ) {
        emitShockwave(st === "listening" ? curSecondary : curPrimary, 0.96, 0.42);
        lastWaveAt = t;
      }
      prevAudioPeak = prevAudioPeak * 0.85 + rawLevel * 0.15;

      // Smooth pointer hover / press / magnetic parallax
      const ptr = pointerRef.current;
      hoverAmt += ((ptr.hover ? 1 : 0) - hoverAmt) * (1 - Math.exp(-dt * 9));
      pressAmt += ((ptr.pressed ? 1 : 0) - pressAmt) * (1 - Math.exp(-dt * 16));
      const targetTiltX = ptr.hover ? ptr.ny * 0.38 : 0;
      const targetTiltY = ptr.hover ? ptr.nx * 0.38 : 0;
      tiltX += (targetTiltX - tiltX) * (1 - Math.exp(-dt * 7));
      tiltY += (targetTiltY - tiltY) * (1 - Math.exp(-dt * 7));

      // Continuous phase accumulation (zero jumps across re-renders!)
      const activeSpeed = (curSpin + smoothLevel * 0.65 + hoverAmt * 0.22) * motionMul;
      rotY += dt * activeSpeed * 0.82;
      rotX = 0.26 + Math.sin(t * 0.45 * motionMul) * 0.18 + tiltX;
      rotZ += dt * activeSpeed * 0.22;
      ringPhaseA += dt * activeSpeed * 0.55;
      ringPhaseB -= dt * activeSpeed * 0.92;
      bezelPhase += dt * (0.14 + curEnergy * 0.26) * motionMul;
      swarmPhase += dt * (0.28 + Math.min(0.45, activeCount * 0.08)) * motionMul;

      const cx = size * 0.5;
      const cy = size * 0.5;
      const R = size * 0.4;
      const fov = R * 4.4;
      const uiScale = size / 188;
      const pressScale = 1 - pressAmt * 0.055;

      ctx.clearRect(0, 0, size, size);

      // -----------------------------------------------------------------------
      // 1. Volumetric Ambient Halo (richer when orchestrating active swarm)
      // -----------------------------------------------------------------------
      const haloR = R * (1.16 + smoothLevel * 0.16 + hoverAmt * 0.05 + swarmLoadSmooth * 0.06);
      const bgGrad = ctx.createRadialGradient(cx, cy, R * 0.04, cx, cy, haloR);
      bgGrad.addColorStop(0, rgba(curPrimary, 0.28 + curEnergy * 0.16 + smoothLevel * 0.14));
      bgGrad.addColorStop(0.4, rgba(curSecondary, 0.12 + curEnergy * 0.08 + swarmLoadSmooth * 0.06));
      bgGrad.addColorStop(0.75, rgba(curPrimary, 0.03));
      bgGrad.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = bgGrad;
      ctx.beginPath();
      ctx.arc(cx, cy, haloR, 0, Math.PI * 2);
      ctx.fill();

      // -----------------------------------------------------------------------
      // 2. Dual-GPU Outer Telemetry Arcs (SYCL0 left, SYCL1 right)
      // -----------------------------------------------------------------------
      const [g0, g1] = gpusRef.current;
      const g0Target = g0 ? Math.min(1, Math.max(0, g0.vram_used_est_gb / Math.max(1, g0.capacity_gb))) : 0;
      const g1Target = g1 ? Math.min(1, Math.max(0, g1.vram_used_est_gb / Math.max(1, g1.capacity_gb))) : 0;
      g0RatioSmooth += (g0Target - g0RatioSmooth) * (1 - Math.exp(-dt * 5));
      g1RatioSmooth += (g1Target - g1RatioSmooth) * (1 - Math.exp(-dt * 5));

      const drawGpuArc = (
        gpu: GpuTelemetry | undefined,
        ratio: number,
        startAngle: number,
        endAngle: number,
        rgb: RGB,
      ) => {
        if (!gpu) return;
        const arcR = R * 1.135;

        // Etched dark track
        ctx.strokeStyle = "rgba(132, 160, 181, 0.16)";
        ctx.lineWidth = Math.max(2, 2.5 * uiScale);
        ctx.lineCap = "butt";
        ctx.beginPath();
        ctx.arc(cx, cy, arcR, startAngle, endAngle);
        ctx.stroke();

        // Micro quarter tick markers along track
        ctx.strokeStyle = "rgba(132, 160, 181, 0.34)";
        ctx.lineWidth = 0.9;
        for (let k = 0; k <= 4; k++) {
          const a = startAngle + ((endAngle - startAngle) * k) / 4;
          const rIn = arcR - 2.5 * uiScale;
          const rOut = arcR + 2.5 * uiScale;
          ctx.beginPath();
          ctx.moveTo(cx + Math.cos(a) * rIn, cy + Math.sin(a) * rIn);
          ctx.lineTo(cx + Math.cos(a) * rOut, cy + Math.sin(a) * rOut);
          ctx.stroke();
        }

        if (ratio > 0.005) {
          const span = (endAngle - startAngle) * ratio;
          const activeRgb = gpu.model_id ? rgb : ([56, 232, 255] as RGB);

          // Soft bloom under-stroke
          ctx.save();
          ctx.globalCompositeOperation = "lighter";
          ctx.strokeStyle = rgba(activeRgb, gpu.model_id ? 0.32 : 0.14);
          ctx.lineWidth = Math.max(4, 6.0 * uiScale);
          ctx.lineCap = "round";
          ctx.beginPath();
          ctx.arc(cx, cy, arcR, startAngle, startAngle + span);
          ctx.stroke();
          ctx.restore();

          // Crisp telemetry bar
          ctx.strokeStyle = rgba(activeRgb, gpu.model_id ? 0.94 : 0.45);
          ctx.lineWidth = Math.max(2.1, 2.8 * uiScale);
          ctx.lineCap = "round";
          ctx.beginPath();
          ctx.arc(cx, cy, arcR, startAngle, startAngle + span);
          ctx.stroke();

          // Bright leading-edge tip pip
          const tipA = startAngle + span;
          ctx.fillStyle = "#ffffff";
          ctx.beginPath();
          ctx.arc(
            cx + Math.cos(tipA) * arcR,
            cy + Math.sin(tipA) * arcR,
            Math.max(1.3, 1.75 * uiScale),
            0,
            Math.PI * 2,
          );
          ctx.fill();
        }
      };

      drawGpuArc(g0, g0RatioSmooth, Math.PI * 0.65, Math.PI * 1.35, [56, 232, 255]);
      drawGpuArc(g1, g1RatioSmooth, -Math.PI * 0.35, Math.PI * 0.35, [245, 166, 35]);

      // -----------------------------------------------------------------------
      // 3. Stark Precision Outer Bezel & Calibration Reticle
      // -----------------------------------------------------------------------
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(bezelPhase);

      const bezelR = R * (1.02 + hoverAmt * 0.015);
      ctx.strokeStyle = rgba(curPrimary, 0.34 + hoverAmt * 0.24);
      ctx.lineWidth = Math.max(0.9, 1.15 * uiScale);
      ctx.setLineDash([12 * uiScale, 6 * uiScale, 3 * uiScale, 6 * uiScale]);
      ctx.beginPath();
      ctx.arc(0, 0, bezelR, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);

      // 48 fine radial calibration ticks
      const tickCount = 48;
      for (let i = 0; i < tickCount; i++) {
        const a = (i / tickCount) * Math.PI * 2;
        const isMajor = i % 6 === 0;
        const isMid = i % 3 === 0;
        const r1 = R * (isMajor ? 0.915 : isMid ? 0.942 : 0.96);
        const r2 = R * 0.985;
        ctx.strokeStyle = rgba(
          isMajor ? curAccent : curPrimary,
          isMajor ? 0.72 + hoverAmt * 0.2 : isMid ? 0.38 : 0.18,
        );
        ctx.lineWidth = isMajor ? 1.35 * uiScale : 0.75 * uiScale;
        ctx.beginPath();
        ctx.moveTo(Math.cos(a) * r1, Math.sin(a) * r1);
        ctx.lineTo(Math.cos(a) * r2, Math.sin(a) * r2);
        ctx.stroke();
      }

      // Rotating Stark scanner sweep arc (splits into N-arc tactical locks when orchestrating!)
      const sweepCount = activeCount >= 2 ? Math.min(activeCount, 4) : 1;
      const sweepSpan = activeCount >= 2 ? 0.48 : st === "loading" || st === "thinking" ? 0.95 : 0.45;
      const sweepStart = t * (1.4 + curEnergy * 1.2) * motionMul;
      ctx.strokeStyle = rgba(hasApprovalPending ? [255, 77, 94] : curSecondary, 0.5 + curEnergy * 0.32);
      ctx.lineWidth = Math.max(1.4, 2.0 * uiScale);
      ctx.lineCap = "round";
      for (let s = 0; s < sweepCount; s++) {
        const offset = (s / sweepCount) * Math.PI * 2;
        ctx.beginPath();
        ctx.arc(0, 0, R * 1.045, sweepStart + offset, sweepStart + offset + sweepSpan);
        ctx.stroke();
      }
      ctx.restore();

      // -----------------------------------------------------------------------
      // Project 3D Gyroscopic Gimbal Rings (A, B, and optional Swarm Command Track)
      // -----------------------------------------------------------------------
      const ringRadiusA = R * 0.87 * pressScale;
      const tiltAX = 1.08 + Math.sin(t * 0.38 * motionMul) * 0.2 + tiltX * 0.7;
      const tiltAY = 0.42 + Math.cos(t * 0.29 * motionMul) * 0.26 + tiltY * 0.7;
      const cAX = Math.cos(tiltAX), sAX = Math.sin(tiltAX);
      const cAY = Math.cos(tiltAY), sAY = Math.sin(tiltAY);
      const cAZ = Math.cos(ringPhaseA * 0.35), sAZ = Math.sin(ringPhaseA * 0.35);

      for (let i = 0; i < RING_SEGS; i++) {
        const a = (i / RING_SEGS) * Math.PI * 2 + ringPhaseA;
        const lx = Math.cos(a) * ringRadiusA;
        const ly = Math.sin(a) * ringRadiusA;
        const [rx, ry, rz] = rotate3D(lx, ly, 0, cAX, sAX, cAY, sAY, cAZ, sAZ);
        const sc = fov / (fov - rz);
        ringPtsA[i].x = cx + rx * sc;
        ringPtsA[i].y = cy + ry * sc;
        ringPtsA[i].z = rz;
        ringPtsA[i].scale = sc;
      }

      const ringRadiusB = R * 0.75 * pressScale;
      const tiltBX = -0.95 + Math.cos(t * 0.44 * motionMul) * 0.22 - tiltX * 0.6;
      const tiltBY = -0.58 + Math.sin(t * 0.33 * motionMul) * 0.25 + tiltY * 0.6;
      const cBX = Math.cos(tiltBX), sBX = Math.sin(tiltBX);
      const cBY = Math.cos(tiltBY), sBY = Math.sin(tiltBY);
      const cBZ = Math.cos(ringPhaseB * 0.4), sBZ = Math.sin(ringPhaseB * 0.4);

      for (let i = 0; i < RING_SEGS; i++) {
        const a = (i / RING_SEGS) * Math.PI * 2 + ringPhaseB;
        const lx = Math.cos(a) * ringRadiusB;
        const ly = Math.sin(a) * ringRadiusB;
        const [rx, ry, rz] = rotate3D(lx, ly, 0, cBX, sBX, cBY, sBY, cBZ, sBZ);
        const sc = fov / (fov - rz);
        ringPtsB[i].x = cx + rx * sc;
        ringPtsB[i].y = cy + ry * sc;
        ringPtsB[i].z = rz;
        ringPtsB[i].scale = sc;
      }

      // Dedicated 3D Swarm Orchestration Orbit Ring & Active Satellite Nodes
      interface ProjectedSat {
        node: CoreSwarmNode;
        x: number;
        y: number;
        z: number;
        scale: number;
        angle: number;
      }
      const projectedSats: ProjectedSat[] = [];
      const satOrbitR = R * 0.93;
      const satTiltX = 0.76 + Math.sin(t * 0.22 * motionMul) * 0.08 + tiltX * 0.45;
      const satTiltY = -0.22 + Math.cos(t * 0.19 * motionMul) * 0.08 + tiltY * 0.45;
      const csX = Math.cos(satTiltX), ssX = Math.sin(satTiltX);
      const csY = Math.cos(satTiltY), ssY = Math.sin(satTiltY);

      if (swarmLoadSmooth > 0.02) {
        for (let i = 0; i < RING_SEGS; i++) {
          const a = (i / RING_SEGS) * Math.PI * 2 + swarmPhase;
          const lx = Math.cos(a) * satOrbitR;
          const ly = Math.sin(a) * satOrbitR;
          const [rx, ry, rz] = rotate3D(lx, ly, 0, csX, ssX, csY, ssY, 1, 0);
          const sc = fov / (fov - rz);
          swarmTrackPts[i].x = cx + rx * sc;
          swarmTrackPts[i].y = cy + ry * sc;
          swarmTrackPts[i].z = rz;
          swarmTrackPts[i].scale = sc;
        }
      }

      if (activeCount > 0) {
        for (let i = 0; i < activeCount; i++) {
          const a = swarmPhase + (i / activeCount) * Math.PI * 2;
          const lx = Math.cos(a) * satOrbitR;
          const ly = Math.sin(a) * satOrbitR;
          const [rx, ry, rz] = rotate3D(lx, ly, 0, csX, ssX, csY, ssY, 1, 0);
          const sc = fov / (fov - rz);
          projectedSats.push({
            node: activeSwarm[i],
            x: cx + rx * sc,
            y: cy + ry * sc,
            z: rz,
            scale: sc,
            angle: a,
          });
        }
      }

      // 4. Back-half of 3D Gyroscopic Rings & Swarm Command Track
      drawRingHalf(ringPtsA, false, curPrimary, Math.max(1, 1.35 * uiScale), 0.78, true, [0, 24], curAccent);
      drawRingHalf(ringPtsB, false, curSecondary, Math.max(1.1, 1.55 * uiScale), 0.82, true, [8, 32], curPrimary);
      if (swarmLoadSmooth > 0.02) {
        const trackRgb: RGB = hasApprovalPending ? [255, 77, 94] : [245, 178, 60];
        drawRingHalf(
          swarmTrackPts,
          false,
          trackRgb,
          Math.max(1.0, 1.3 * uiScale),
          0.42 * swarmLoadSmooth,
          false,
          [],
          trackRgb,
        );
      }

      // Helper to render swarm constellation links, curved dual-packet tethers, and drone pods
      const drawSwarmConstellation = (front: boolean) => {
        if (projectedSats.length === 0) return;

        // Inter-agent constellation geometry (line for 2, triangle for 3, polygon for 4+)
        if (projectedSats.length >= 2) {
          ctx.save();
          ctx.globalCompositeOperation = "lighter";
          ctx.lineWidth = Math.max(0.75, 1.0 * uiScale);
          ctx.setLineDash([4 * uiScale, 4 * uiScale]);
          for (let i = 0; i < projectedSats.length; i++) {
            const sA = projectedSats[i];
            const sB = projectedSats[(i + 1) % projectedSats.length];
            if (projectedSats.length === 2 && i === 1) break;
            const zMid = (sA.z + sB.z) * 0.5;
            if (front ? zMid < 0 : zMid >= 0) continue;
            const linkRgb = TONE_RGB[sA.node.tone];
            ctx.strokeStyle = rgba(linkRgb, front ? 0.42 : 0.16);
            ctx.beginPath();
            ctx.moveTo(sA.x, sA.y);
            ctx.lineTo(sB.x, sB.y);
            ctx.stroke();
          }
          ctx.setLineDash([]);
          ctx.restore();
        }

        for (let idx = 0; idx < projectedSats.length; idx++) {
          const sat = projectedSats[idx];
          if (front ? sat.z < 0 : sat.z >= 0) continue;
          const rgb = TONE_RGB[sat.node.tone];
          const depthAlpha = front ? 0.98 : 0.46;

          // Curved holographic data tether linking agent satellite to J.A.R.V.I.S. core
          const bend = (idx % 2 === 0 ? 1 : -1) * 0.2;
          const midX = (cx + sat.x) * 0.5 + (sat.y - cy) * bend;
          const midY = (cy + sat.y) * 0.5 - (sat.x - cx) * bend;

          ctx.save();
          ctx.globalCompositeOperation = "lighter";
          ctx.strokeStyle = rgba(rgb, depthAlpha * 0.46);
          ctx.lineWidth = Math.max(0.95, 1.25 * uiScale);
          ctx.beginPath();
          ctx.moveTo(cx, cy);
          ctx.quadraticCurveTo(midX, midY, sat.x, sat.y);
          ctx.stroke();

          // Outbound command packet (Core -> Agent)
          const uOut = (t * 1.05 + idx * 0.37) % 1;
          const invOut = 1 - uOut;
          const ox = invOut * invOut * cx + 2 * invOut * uOut * midX + uOut * uOut * sat.x;
          const oy = invOut * invOut * cy + 2 * invOut * uOut * midY + uOut * uOut * sat.y;
          ctx.fillStyle = rgba([255, 255, 255], depthAlpha * 0.95);
          ctx.beginPath();
          ctx.arc(ox, oy, Math.max(1.3, 1.8 * uiScale), 0, Math.PI * 2);
          ctx.fill();

          // Inbound telemetry packet (Agent -> Core)
          const uIn = 1 - ((t * 0.82 + idx * 0.61) % 1);
          const invIn = 1 - uIn;
          const ix = invIn * invIn * cx + 2 * invIn * uIn * midX + uIn * uIn * sat.x;
          const iy = invIn * invIn * cy + 2 * invIn * uIn * midY + uIn * uIn * sat.y;
          ctx.fillStyle = rgba(rgb, depthAlpha * 0.92);
          ctx.beginPath();
          ctx.arc(ix, iy, Math.max(1.15, 1.55 * uiScale), 0, Math.PI * 2);
          ctx.fill();

          // Glowing satellite halo
          const satR = Math.max(3.1, 4.1 * uiScale * sat.scale);
          const pulseScale = 1 + 0.18 * Math.sin(t * (sat.node.tone === "crimson" ? 8 : 4) + idx * 1.7);
          const satGrad = ctx.createRadialGradient(sat.x, sat.y, 0.5, sat.x, sat.y, satR * 3.4 * pulseScale);
          satGrad.addColorStop(0, rgba(rgb, depthAlpha * 0.92));
          satGrad.addColorStop(0.42, rgba(rgb, depthAlpha * 0.34));
          satGrad.addColorStop(1, "rgba(0,0,0,0)");
          ctx.fillStyle = satGrad;
          ctx.beginPath();
          ctx.arc(sat.x, sat.y, satR * 3.4 * pulseScale, 0, Math.PI * 2);
          ctx.fill();

          // Outer tactical ring around active drone pod
          ctx.strokeStyle = rgba(rgb, depthAlpha * 0.85);
          ctx.lineWidth = Math.max(0.95, 1.2 * uiScale);
          ctx.beginPath();
          ctx.arc(sat.x, sat.y, satR * 1.42 * pulseScale, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();

          // Crisp diamond pod body
          ctx.fillStyle = "#ffffff";
          ctx.strokeStyle = rgba(rgb, depthAlpha);
          ctx.lineWidth = 1.3;
          ctx.beginPath();
          ctx.moveTo(sat.x, sat.y - satR);
          ctx.lineTo(sat.x + satR, sat.y);
          ctx.lineTo(sat.x, sat.y + satR);
          ctx.lineTo(sat.x - satR, sat.y);
          ctx.closePath();
          ctx.fill();
          ctx.stroke();

          // Compact machine callsign tag next to front-facing active satellite pods
          if (front && size >= 158 && projectedSats.length <= 5) {
            const label = sat.node.label.slice(0, 6);
            const fontSize = Math.max(7.5, Math.round(8.2 * uiScale));
            ctx.font = `700 ${fontSize}px "JetBrains Mono", monospace`;
            const tw = ctx.measureText(label).width;
            const padX = 3.5;
            const boxW = tw + padX * 2;
            const boxH = fontSize + 4;
            const rawX = sat.x - boxW * 0.5;
            const rawY = sat.y < cy ? sat.y - satR * 1.8 - boxH : sat.y + satR * 1.8;
            const lx = Math.max(4, Math.min(size - boxW - 4, rawX));
            const ly = Math.max(4, Math.min(size - boxH - 22, rawY));

            drawRoundedPill(ctx, lx, ly, boxW, boxH, 3);
            ctx.fillStyle = "rgba(4, 10, 18, 0.84)";
            ctx.fill();
            ctx.strokeStyle = rgba(rgb, 0.65);
            ctx.lineWidth = 0.85;
            ctx.stroke();

            ctx.fillStyle = rgba(rgb, 0.98);
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(label, lx + boxW * 0.5, ly + boxH * 0.5 + 0.5);
          }
        }
      };

      // Back-half swarm satellites
      drawSwarmConstellation(false);

      // Subtle standby online peer constellation pips along top bezel opening
      if (standbyPeers.length > 0) {
        const pipR = R * 1.135;
        for (let i = 0; i < standbyPeers.length; i++) {
          const spread = standbyPeers.length === 1 ? 0 : (i / (standbyPeers.length - 1) - 0.5) * 0.3;
          const a = -Math.PI * 0.5 + spread;
          const px = cx + Math.cos(a) * pipR;
          const py = cy + Math.sin(a) * pipR;
          const pulse = 0.52 + 0.34 * Math.sin(t * 2.2 + i * 1.3);
          ctx.fillStyle = rgba(TONE_RGB[standbyPeers[i].tone], pulse);
          ctx.beginPath();
          ctx.arc(px, py, Math.max(1.8, 2.2 * uiScale), 0, Math.PI * 2);
          ctx.fill();
        }
      }

      // -----------------------------------------------------------------------
      // 5. Dual-Layer Audio-Reactive Harmonic Corona & Radial Equalizer
      // -----------------------------------------------------------------------
      const spec = getSpectrumRef.current();
      const baseWaveR = R * (0.55 + smoothLevel * 0.04 + swarmLoadSmooth * 0.02) * pressScale;

      for (let i = 0; i < WAVE_PTS; i++) {
        const angle = (i / WAVE_PTS) * Math.PI * 2 - Math.PI / 2;
        let amp =
          Math.sin(t * 2.4 + i * 0.35) * (0.028 + swarmLoadSmooth * 0.015) +
          Math.cos(t * 1.7 - i * 0.55) * 0.022;

        if (spec && (st === "speaking" || st === "listening")) {
          const mirrorIdx = i < WAVE_PTS / 2 ? i : WAVE_PTS - 1 - i;
          const bin = Math.min(spec.length - 1, Math.floor((mirrorIdx / (WAVE_PTS / 2)) * spec.length * 0.55));
          const v = spec[bin] / 255;
          amp = Math.max(amp, v * 0.24 + smoothLevel * 0.06);
        } else if (st === "thinking" || st === "loading") {
          amp =
            0.052 +
            Math.abs(Math.sin(t * 4.2 + i * 0.38)) * 0.075 +
            Math.abs(Math.cos(t * 2.9 - i * 0.72)) * 0.042;
        } else if (st === "alert") {
          amp = 0.07 + Math.abs(Math.sin(t * 7.5 + i * 0.6)) * 0.1;
        } else if (activeCount >= 2) {
          // Subtle N-lobed standing harmonic matching active swarm count!
          amp += Math.abs(Math.sin(angle * activeCount - t * 2.1)) * (0.022 + swarmLoadSmooth * 0.028);
        }

        const rad = baseWaveR + R * amp;
        waveX[i] = cx + Math.cos(angle) * rad;
        waveY[i] = cy + Math.sin(angle) * rad;
      }

      ctx.save();
      ctx.globalCompositeOperation = "lighter";
      ctx.beginPath();
      const startMx = (waveX[WAVE_PTS - 1] + waveX[0]) * 0.5;
      const startMy = (waveY[WAVE_PTS - 1] + waveY[0]) * 0.5;
      ctx.moveTo(startMx, startMy);
      for (let i = 0; i < WAVE_PTS; i++) {
        const next = (i + 1) % WAVE_PTS;
        const mx = (waveX[i] + waveX[next]) * 0.5;
        const my = (waveY[i] + waveY[next]) * 0.5;
        ctx.quadraticCurveTo(waveX[i], waveY[i], mx, my);
      }
      ctx.closePath();

      ctx.fillStyle = rgba(curPrimary, 0.045 + smoothLevel * 0.09 + swarmLoadSmooth * 0.025);
      ctx.fill();

      ctx.strokeStyle = rgba(curPrimary, 0.22 + curEnergy * 0.18);
      ctx.lineWidth = Math.max(2.5, 3.6 * uiScale);
      ctx.stroke();

      ctx.strokeStyle = rgba(curSecondary, 0.62 + smoothLevel * 0.35);
      ctx.lineWidth = Math.max(0.95, 1.25 * uiScale);
      ctx.stroke();

      // Crisp radial micro-equalizer ticks
      const eqBars = 48;
      ctx.lineCap = "round";
      for (let i = 0; i < eqBars; i++) {
        const angle = (i / eqBars) * Math.PI * 2 - Math.PI / 2;
        let mag = 0.06 + Math.sin(t * 2.8 + i * 0.5) * 0.035;
        if (spec && (st === "speaking" || st === "listening")) {
          const mirror = i < eqBars / 2 ? i : eqBars - 1 - i;
          const bin = Math.min(spec.length - 1, Math.floor((mirror / (eqBars / 2)) * spec.length * 0.58));
          mag = Math.max(mag, (spec[bin] / 255) * 0.92);
        } else if (st === "thinking" || st === "loading") {
          mag = 0.12 + Math.abs(Math.sin(t * 5.2 + i * 0.42)) * 0.28;
        } else if (st === "alert") {
          mag = 0.18 + Math.abs(Math.sin(t * 8.0 + i * 0.65)) * 0.36;
        } else if (activeCount > 0) {
          mag = 0.09 + Math.abs(Math.sin(t * 3.1 + i * 0.35)) * (0.08 + swarmLoadSmooth * 0.12);
        }
        const innerR = R * 0.52 * pressScale;
        const outerR = innerR + R * (0.042 + mag * 0.2 + smoothLevel * 0.06);
        const col =
          i % 4 === 0 && (st === "speaking" || st === "thinking" || activeCount > 0) ? curAccent : curPrimary;
        ctx.strokeStyle = rgba(col, 0.22 + mag * 0.65);
        ctx.lineWidth = Math.max(1.0, 1.5 * uiScale);
        ctx.beginPath();
        ctx.moveTo(cx + Math.cos(angle) * innerR, cy + Math.sin(angle) * innerR);
        ctx.lineTo(cx + Math.cos(angle) * outerR, cy + Math.sin(angle) * outerR);
        ctx.stroke();
      }
      ctx.restore();

      // -----------------------------------------------------------------------
      // 6. Expanding Holographic Shockwave Ripples
      // -----------------------------------------------------------------------
      for (let i = shockwaves.length - 1; i >= 0; i--) {
        const sw = shockwaves[i];
        sw.r += dt * R * 1.55;
        sw.alpha *= Math.exp(-dt * 3.1);
        if (sw.r >= sw.maxR || sw.alpha < 0.015) {
          shockwaves.splice(i, 1);
          continue;
        }
        ctx.strokeStyle = rgba(sw.color, sw.alpha);
        ctx.lineWidth = Math.max(1, 1.6 * uiScale);
        ctx.beginPath();
        ctx.arc(cx, cy, sw.r, 0, Math.PI * 2);
        ctx.stroke();
      }

      // -----------------------------------------------------------------------
      // 7. Project 3D Geodesic Neural Sphere
      // -----------------------------------------------------------------------
      const sphereBaseR = R * (0.43 + smoothLevel * 0.055 + hoverAmt * 0.018 + swarmLoadSmooth * 0.018) * pressScale;
      const cX = Math.cos(rotX), sX = Math.sin(rotX);
      const cY = Math.cos(rotY + tiltY * 0.8), sY = Math.sin(rotY + tiltY * 0.8);
      const cZ = Math.cos(rotZ), sZ = Math.sin(rotZ);

      for (let i = 0; i < NODE_COUNT; i++) {
        const n = SPHERE_NODES[i];
        let displace = 1 + Math.sin(t * (2.0 + curEnergy * 2.2) + n.phase) * (0.025 + curEnergy * 0.032);
        if (spec && (st === "speaking" || st === "listening")) {
          const bin = Math.min(spec.length - 1, (i * 3) % Math.max(1, Math.floor(spec.length * 0.5)));
          displace += (spec[bin] / 255) * 0.14;
        }
        const rad = sphereBaseR * displace;
        const [rx, ry, rz] = rotate3D(n.x * rad, n.y * rad, n.z * rad, cX, sX, cY, sY, cZ, sZ);
        const sc = fov / (fov - rz);
        projected[i].x = cx + rx * sc;
        projected[i].y = cy + ry * sc;
        projected[i].z = rz;
        projected[i].scale = sc;
      }

      const drawNeuralHalf = (front: boolean) => {
        ctx.save();
        if (front) ctx.globalCompositeOperation = "lighter";

        ctx.lineWidth = Math.max(0.65, (front ? 0.95 : 0.65) * uiScale);
        for (let i = 0; i < SPHERE_EDGES.length; i++) {
          const e = SPHERE_EDGES[i];
          const pA = projected[e.a];
          const pB = projected[e.b];
          const zMid = (pA.z + pB.z) * 0.5;
          if (front ? zMid < 0 : zMid >= 0) continue;

          const normZ = Math.max(-1, Math.min(1, zMid / Math.max(1, sphereBaseR)));
          const alpha = front
            ? 0.22 + normZ * 0.36 + curEnergy * 0.14
            : 0.07 + (normZ + 1) * 0.1;
          ctx.strokeStyle = rgba(i % 5 === 0 ? curSecondary : curPrimary, alpha);
          ctx.beginPath();
          ctx.moveTo(pA.x, pA.y);
          ctx.lineTo(pB.x, pB.y);
          ctx.stroke();
        }

        for (let i = 0; i < NODE_COUNT; i++) {
          const p = projected[i];
          if (front ? p.z < 0 : p.z >= 0) continue;
          const normZ = Math.max(-1, Math.min(1, p.z / Math.max(1, sphereBaseR)));
          const nodeR = Math.max(0.85, (front ? 1.45 + normZ * 1.05 : 1.05) * uiScale * p.scale);
          const isAccentNode = i % 7 === 0;
          const col = isAccentNode ? curAccent : curPrimary;

          ctx.fillStyle = rgba(col, front ? 0.58 + normZ * 0.42 : 0.22);
          ctx.beginPath();
          ctx.arc(p.x, p.y, nodeR, 0, Math.PI * 2);
          ctx.fill();

          if (front && normZ > 0.35) {
            ctx.fillStyle = rgba([255, 255, 255], (normZ - 0.35) * 0.95);
            ctx.beginPath();
            ctx.arc(p.x, p.y, nodeR * 0.48, 0, Math.PI * 2);
            ctx.fill();
          }
        }
        ctx.restore();
      };

      drawNeuralHalf(false);

      // -----------------------------------------------------------------------
      // 8. Inner Arc-Reactor Plasma Nucleus & Geometric Iris
      // -----------------------------------------------------------------------
      const nucleusR = R * (0.21 + smoothLevel * 0.045 + Math.sin(t * 2.8) * 0.01) * pressScale;

      ctx.fillStyle = "rgba(4, 12, 22, 0.72)";
      ctx.beginPath();
      ctx.arc(cx, cy, nucleusR * 0.96, 0, Math.PI * 2);
      ctx.fill();

      ctx.save();
      ctx.globalCompositeOperation = "lighter";
      const coreGlowR = nucleusR * (1.85 + smoothLevel * 0.55 + swarmLoadSmooth * 0.25);
      const coreGrad = ctx.createRadialGradient(cx, cy, 0, cx, cy, coreGlowR);
      coreGrad.addColorStop(0, "rgba(255,255,255,0.92)");
      coreGrad.addColorStop(0.18, rgba(curAccent, 0.78));
      coreGrad.addColorStop(0.46, rgba(curPrimary, 0.44 + curEnergy * 0.22));
      coreGrad.addColorStop(0.78, rgba(curSecondary, 0.14));
      coreGrad.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = coreGrad;
      ctx.beginPath();
      ctx.arc(cx, cy, coreGlowR, 0, Math.PI * 2);
      ctx.fill();

      // Rotating geometric micro-iris inside reactor (polygon sides reflect active swarm load!)
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(-t * (0.65 + curEnergy * 0.9) * motionMul);
      const hexR = nucleusR * (0.86 + smoothLevel * 0.08);
      ctx.strokeStyle = rgba(curPrimary, 0.72);
      ctx.lineWidth = Math.max(0.9, 1.2 * uiScale);
      ctx.beginPath();
      for (let s = 0; s < 6; s++) {
        const a = (s / 6) * Math.PI * 2;
        const hx = Math.cos(a) * hexR;
        const hy = Math.sin(a) * hexR;
        if (s === 0) ctx.moveTo(hx, hy);
        else ctx.lineTo(hx, hy);
      }
      ctx.closePath();
      ctx.stroke();

      // Counter-rotating inner reticle
      ctx.rotate(t * (1.55 + curEnergy * 1.4) * motionMul);
      const innerSides = activeCount >= 4 ? 4 : 3;
      const triR = nucleusR * 0.52;
      ctx.strokeStyle = rgba(curAccent, 0.68);
      ctx.lineWidth = Math.max(0.8, 1.0 * uiScale);
      ctx.beginPath();
      for (let s = 0; s < innerSides; s++) {
        const a = (s / innerSides) * Math.PI * 2;
        const tx = Math.cos(a) * triR;
        const ty = Math.sin(a) * triR;
        if (s === 0) ctx.moveTo(tx, ty);
        else ctx.lineTo(tx, ty);
      }
      ctx.closePath();
      ctx.stroke();
      ctx.restore();

      ctx.fillStyle = "rgba(255, 255, 255, 0.96)";
      ctx.beginPath();
      ctx.arc(cx, cy, Math.max(2.2, nucleusR * (0.28 + smoothLevel * 0.14)), 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      // -----------------------------------------------------------------------
      // 9. Front half of 3D Neural Sphere + Synaptic Cascade Sparks
      // -----------------------------------------------------------------------
      drawNeuralHalf(true);

      // Active synaptic pulses scale from 8 (solo) up to 18 (full multi-agent swarm!)
      const activePulseCount = Math.min(MAX_PULSES, 8 + activeCount * 3);
      ctx.save();
      ctx.globalCompositeOperation = "lighter";
      ctx.lineCap = "round";
      for (let i = 0; i < activePulseCount; i++) {
        const pulse = pulses[i];
        pulse.u += dt * pulse.speed * curPulseRate * motionMul;
        if (pulse.u >= 1) {
          pulse.u -= 1;
          const oldEdge = SPHERE_EDGES[pulse.edgeIdx];
          const destNode = pulse.dir === 1 ? oldEdge.b : oldEdge.a;
          const adj = NODE_ADJ[destNode];
          if (adj && adj.length > 0) {
            const pick = adj[(i + Math.floor(t * 17)) % adj.length];
            const nextEdge = SPHERE_EDGES[pick];
            pulse.edgeIdx = pick;
            pulse.dir = nextEdge.a === destNode ? 1 : -1;
          }
        }

        const edge = SPHERE_EDGES[pulse.edgeIdx];
        const p0 = pulse.dir === 1 ? projected[edge.a] : projected[edge.b];
        const p1 = pulse.dir === 1 ? projected[edge.b] : projected[edge.a];
        const zCur = p0.z + (p1.z - p0.z) * pulse.u;
        if (zCur < -sphereBaseR * 0.35) continue;

        const uTail = Math.max(0, pulse.u - 0.32);
        const sx = p0.x + (p1.x - p0.x) * uTail;
        const sy = p0.y + (p1.y - p0.y) * uTail;
        const ex = p0.x + (p1.x - p0.x) * pulse.u;
        const ey = p0.y + (p1.y - p0.y) * pulse.u;

        const frontBoost = zCur >= 0 ? 1 : 0.42;
        // Extra swarm pulses adopt active worker colors so you see multi-machine activity inside the cortex!
        const col =
          i >= 8 && activeCount > 0
            ? TONE_RGB[activeSwarm[i % activeCount].tone]
            : pulse.accent
              ? curAccent
              : curSecondary;

        ctx.strokeStyle = rgba(col, (0.55 + curEnergy * 0.4) * frontBoost);
        ctx.lineWidth = Math.max(1.2, 1.8 * uiScale);
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(ex, ey);
        ctx.stroke();

        ctx.fillStyle = rgba([255, 255, 255], 0.92 * frontBoost);
        ctx.beginPath();
        ctx.arc(ex, ey, Math.max(1.1, 1.65 * uiScale), 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();

      // -----------------------------------------------------------------------
      // 10. Front-half of 3D Gyroscopic Rings & Swarm Command Track
      // -----------------------------------------------------------------------
      ctx.save();
      ctx.globalCompositeOperation = "lighter";
      drawRingHalf(ringPtsA, true, curPrimary, Math.max(1.15, 1.6 * uiScale), 0.88, true, [0, 24], curAccent);
      drawRingHalf(ringPtsB, true, curSecondary, Math.max(1.25, 1.8 * uiScale), 0.92, true, [8, 32], curPrimary);
      if (swarmLoadSmooth > 0.02) {
        const trackRgb: RGB = hasApprovalPending ? [255, 77, 94] : [245, 178, 60];
        drawRingHalf(
          swarmTrackPts,
          true,
          trackRgb,
          Math.max(1.0, 1.4 * uiScale),
          0.62 * swarmLoadSmooth,
          false,
          [],
          trackRgb,
        );
      }
      ctx.restore();

      // -----------------------------------------------------------------------
      // 11. Front-half Swarm Constellation & Data Tethers
      // -----------------------------------------------------------------------
      drawSwarmConstellation(true);

      // -----------------------------------------------------------------------
      // 12. Bottom Swarm Command Counter Badge (shows exact active agent count & pips)
      // -----------------------------------------------------------------------
      if (activeCount > 0) {
        const badgeText = activeCount === 1 ? "1 AGENT" : `${activeCount} AGENTS`;
        const fontSize = Math.max(8, Math.round(9 * uiScale));
        ctx.font = `700 ${fontSize}px "JetBrains Mono", monospace`;
        const textW = ctx.measureText(badgeText).width;
        const pipDia = Math.max(3.4, 4.2 * uiScale);
        const pipGap = Math.max(2.4, 3.0 * uiScale);
        const pipCount = Math.min(activeCount, 6);
        const pipsW = pipCount * pipDia + Math.max(0, pipCount - 1) * pipGap;
        const padX = Math.max(6, 7.5 * uiScale);
        const gapBetween = Math.max(5, 6 * uiScale);
        const pillW = padX * 2 + pipsW + gapBetween + textW;
        const pillH = Math.max(14, Math.round(16 * uiScale));
        const pillX = cx - pillW * 0.5;
        const pillY = Math.min(size - pillH - 2, cy + R * 1.01);
        const borderRgb: RGB = hasApprovalPending
          ? [255, 77, 94]
          : activeCount >= 2
            ? [245, 178, 60]
            : TONE_RGB[activeSwarm[0].tone];

        drawRoundedPill(ctx, pillX, pillY, pillW, pillH, pillH * 0.5);
        ctx.fillStyle = "rgba(4, 11, 20, 0.9)";
        ctx.fill();
        ctx.strokeStyle = rgba(borderRgb, 0.78);
        ctx.lineWidth = 1;
        ctx.stroke();

        // One glowing pip per active agent
        let cursorX = pillX + padX + pipDia * 0.5;
        const midY = pillY + pillH * 0.5;
        for (let i = 0; i < pipCount; i++) {
          const pRgb = TONE_RGB[activeSwarm[i].tone];
          const blink = 0.72 + 0.28 * Math.sin(t * 5 + i * 1.4);
          ctx.fillStyle = rgba(pRgb, blink);
          ctx.beginPath();
          ctx.arc(cursorX, midY, pipDia * 0.5, 0, Math.PI * 2);
          ctx.fill();
          cursorX += pipDia + pipGap;
        }

        ctx.fillStyle = rgba(borderRgb, 0.98);
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(badgeText, pillX + padX + pipsW + gapBetween, midY + 0.5);
      }
    };

    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [size]);

  const handlePointerMove: PointerEventHandler<HTMLCanvasElement> = (e) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) {
      pointerRef.current.nx = ((e.clientX - rect.left) / rect.width - 0.5) * 2;
      pointerRef.current.ny = ((e.clientY - rect.top) / rect.height - 0.5) * 2;
    }
  };

  const handlePointerEnter: PointerEventHandler<HTMLCanvasElement> = () => {
    pointerRef.current.hover = true;
  };

  const handlePointerLeave: PointerEventHandler<HTMLCanvasElement> = () => {
    pointerRef.current.hover = false;
    pointerRef.current.pressed = false;
    pointerRef.current.nx = 0;
    pointerRef.current.ny = 0;
  };

  const handlePointerDownWrapped: PointerEventHandler<HTMLCanvasElement> = (e) => {
    pointerRef.current.pressed = true;
    onPointerDown?.(e);
  };

  const handlePointerUpWrapped: PointerEventHandler<HTMLCanvasElement> = (e) => {
    pointerRef.current.pressed = false;
    onPointerUp?.(e);
  };

  const handlePointerCancelWrapped: PointerEventHandler<HTMLCanvasElement> = (e) => {
    pointerRef.current.pressed = false;
    onPointerCancel?.(e);
  };

  const interactive = Boolean(onClick || onPointerDown);
  return (
    <canvas
      ref={canvasRef}
      style={{
        width: size,
        height: size,
        cursor: interactive ? "pointer" : "default",
        display: "block",
        touchAction: "none",
        userSelect: "none",
      }}
      onClick={onClick}
      onPointerMove={handlePointerMove}
      onPointerEnter={handlePointerEnter}
      onPointerLeave={handlePointerLeave}
      onPointerDown={handlePointerDownWrapped}
      onPointerUp={handlePointerUpWrapped}
      onPointerCancel={handlePointerCancelWrapped}
      title={title ?? (onPointerDown ? "Hold to speak (Push-to-Talk)" : "Click to toggle voice input")}
    />
  );
}
