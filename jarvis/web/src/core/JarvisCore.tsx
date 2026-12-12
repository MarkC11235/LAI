import { useEffect, useRef, type PointerEventHandler } from "react";
import type { CoreState, GpuTelemetry } from "../types";

interface JarvisCoreProps {
  state: CoreState;
  getAudioLevel: () => number;
  getSpectrum: () => Uint8Array | null;
  gpus: GpuTelemetry[];
  size?: number;
  title?: string;
  onClick?: () => void;
  onPointerDown?: PointerEventHandler<HTMLCanvasElement>;
  onPointerUp?: PointerEventHandler<HTMLCanvasElement>;
  onPointerCancel?: PointerEventHandler<HTMLCanvasElement>;
}

const PALETTE: Record<CoreState, { main: string; glow: string; sub: string }> = {
  idle: { main: "#38e8ff", glow: "rgba(56,232,255,0.45)", sub: "rgba(56,232,255,0.22)" },
  listening: { main: "#5ff5ff", glow: "rgba(95,245,255,0.75)", sub: "rgba(46,229,157,0.35)" },
  loading: { main: "#f5a623", glow: "rgba(245,166,35,0.65)", sub: "rgba(245,166,35,0.28)" },
  thinking: { main: "#ffb84d", glow: "rgba(255,184,77,0.65)", sub: "rgba(56,232,255,0.3)" },
  speaking: { main: "#38e8ff", glow: "rgba(56,232,255,0.8)", sub: "rgba(245,166,35,0.55)" },
  alert: { main: "#ff4d5e", glow: "rgba(255,77,94,0.75)", sub: "rgba(255,77,94,0.3)" },
};

export function JarvisCore({
  state,
  getAudioLevel,
  getSpectrum,
  gpus,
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
  stateRef.current = state;
  gpusRef.current = gpus;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = size * dpr;
    canvas.height = size * dpr;
    ctx.scale(dpr, dpr);

    let raf = 0;
    let smoothLevel = 0;

    const draw = (tMs: number) => {
      const t = tMs * 0.001;
      const st = stateRef.current;
      const pal = PALETTE[st];
      const rawLevel = getAudioLevel();
      smoothLevel = smoothLevel * 0.78 + rawLevel * 0.22;

      const cx = size / 2;
      const cy = size / 2;
      const r = size * 0.43;

      ctx.clearRect(0, 0, size, size);

      // Ambient radial core glow
      const glowRadius = r * (0.78 + smoothLevel * 0.35);
      const grad = ctx.createRadialGradient(cx, cy, r * 0.05, cx, cy, glowRadius);
      grad.addColorStop(0, pal.glow);
      grad.addColorStop(0.55, pal.sub);
      grad.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(cx, cy, glowRadius, 0, Math.PI * 2);
      ctx.fill();

      // Dual-GPU orbiting telemetry arcs (left = SYCL0, right = SYCL1)
      const [g0, g1] = gpusRef.current;
      const drawGpuArc = (gpu: GpuTelemetry | undefined, startAngle: number, endAngle: number) => {
        if (!gpu) return;
        const arcR = r * 1.07;
        ctx.strokeStyle = "rgba(132,160,181,0.16)";
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.arc(cx, cy, arcR, startAngle, endAngle);
        ctx.stroke();

        const ratio = Math.min(1, Math.max(0, gpu.vram_used_est_gb / Math.max(1, gpu.capacity_gb)));
        if (ratio > 0) {
          const span = (endAngle - startAngle) * ratio;
          ctx.strokeStyle = gpu.model_id ? (gpu.id === "SYCL0" ? "#38e8ff" : "#f5a623") : "rgba(56,232,255,0.35)";
          ctx.lineWidth = 3.2;
          ctx.beginPath();
          ctx.arc(cx, cy, arcR, startAngle, startAngle + span);
          ctx.stroke();
        }
      };
      drawGpuArc(g0, Math.PI * 0.65, Math.PI * 1.35);
      drawGpuArc(g1, -Math.PI * 0.35, Math.PI * 0.35);

      // Outer segmented calibration ring
      const outerSpeed = st === "thinking" || st === "loading" ? 0.65 : 0.16;
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(t * outerSpeed);
      ctx.strokeStyle = pal.main;
      ctx.lineWidth = 1.5;
      ctx.globalAlpha = 0.72;
      ctx.setLineDash([14, 7, 4, 7]);
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.92, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);

      // Calibration ticks
      for (let i = 0; i < 36; i++) {
        const a = (i / 36) * Math.PI * 2;
        const long = i % 3 === 0;
        const r1 = r * (long ? 0.79 : 0.83);
        const r2 = r * 0.87;
        ctx.beginPath();
        ctx.moveTo(Math.cos(a) * r1, Math.sin(a) * r1);
        ctx.lineTo(Math.cos(a) * r2, Math.sin(a) * r2);
        ctx.lineWidth = long ? 1.4 : 0.8;
        ctx.globalAlpha = long ? 0.65 : 0.3;
        ctx.stroke();
      }
      ctx.restore();

      // Counter-rotating mid geometric ring
      const midSpeed = st === "thinking" ? -1.4 : st === "loading" ? -1.8 : -0.35;
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(t * midSpeed);
      ctx.strokeStyle = st === "speaking" ? "#f5a623" : pal.main;
      ctx.lineWidth = 2;
      ctx.globalAlpha = 0.85;
      for (let s = 0; s < 3; s++) {
        const base = (s * Math.PI * 2) / 3;
        ctx.beginPath();
        ctx.arc(0, 0, r * 0.68, base, base + Math.PI * 0.42);
        ctx.stroke();
      }
      ctx.restore();

      // Radial FFT bars when listening or speaking
      const spec = getSpectrum();
      const bars = 40;
      ctx.save();
      ctx.translate(cx, cy);
      for (let i = 0; i < bars; i++) {
        const angle = (i / bars) * Math.PI * 2 - Math.PI / 2;
        let mag = 0.08 + Math.sin(t * 2.5 + i * 0.45) * 0.04;
        if (spec && (st === "speaking" || st === "listening")) {
          const bin = Math.min(spec.length - 1, Math.floor((i / bars) * spec.length * 0.6));
          mag = Math.max(mag, (spec[bin] / 255) * 0.95);
        } else if (st === "thinking" || st === "loading") {
          mag = 0.14 + Math.abs(Math.sin(t * 5 + i * 0.35)) * 0.32;
        }
        const inner = r * 0.4;
        const outer = inner + r * 0.24 * mag + smoothLevel * r * 0.1;
        ctx.strokeStyle = i % 4 === 0 && st === "speaking" ? "#f5a623" : pal.main;
        ctx.globalAlpha = 0.35 + mag * 0.65;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(Math.cos(angle) * inner, Math.sin(angle) * inner);
        ctx.lineTo(Math.cos(angle) * outer, Math.sin(angle) * outer);
        ctx.stroke();
      }
      ctx.restore();

      // Inner core sphere
      const coreR = r * (0.24 + smoothLevel * 0.08 + Math.sin(t * 2.2) * 0.015);
      ctx.fillStyle = "rgba(5, 13, 21, 0.9)";
      ctx.strokeStyle = pal.main;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(cx, cy, coreR, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = pal.main;
      ctx.globalAlpha = 0.9;
      ctx.beginPath();
      ctx.arc(cx, cy, coreR * 0.35, 0, Math.PI * 2);
      ctx.fill();
      ctx.globalAlpha = 1;

      raf = requestAnimationFrame(draw);
    };

    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [size, getAudioLevel, getSpectrum]);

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
      onPointerDown={onPointerDown}
      onPointerUp={onPointerUp}
      onPointerCancel={onPointerCancel}
      title={title ?? (onPointerDown ? "Hold to speak (Push-to-Talk)" : "Click to toggle voice input")}
    />
  );
}
