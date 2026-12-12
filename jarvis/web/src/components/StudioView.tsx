import { useCallback, useEffect, useMemo, useState } from "react";
import {
  ChevronDown,
  ChevronRight,
  Download,
  Film,
  Image as ImageIcon,
  Maximize2,
  Play,
  RefreshCw,
  RotateCcw,
  Sparkles,
  Square,
  Trash2,
  X,
} from "lucide-react";
import { api } from "../api";
import type { JarvisSettings, MediaJob, MediaKind, RegistryModel } from "../types";

interface StudioViewProps {
  syncVersion: number;
  settings: JarvisSettings;
  models: RegistryModel[];
  onNotify: (text: string, kind?: "info" | "ok" | "error") => void;
}

const IMAGE_PRESETS = [
  { label: "1024×1024", w: 1024, h: 1024 },
  { label: "1024×768", w: 1024, h: 768 },
  { label: "768×1024", w: 768, h: 1024 },
  { label: "1280×720", w: 1280, h: 720 },
  { label: "512×512", w: 512, h: 512 },
];

const VIDEO_PRESETS = [
  { label: "832×480", w: 832, h: 480 },
  { label: "480×832", w: 480, h: 832 },
  { label: "640×640", w: 640, h: 640 },
  { label: "512×320", w: 512, h: 320 },
];

function formatDuration(job: MediaJob): string {
  if (!job.completed_at) return "";
  const secs = Math.max(0.1, job.completed_at - job.created_at);
  return `${secs.toFixed(1)}s`;
}

export function StudioView({ syncVersion, settings, models, onNotify }: StudioViewProps) {
  const [kind, setKind] = useState<MediaKind>("image");
  const [filter, setFilter] = useState<"all" | MediaKind>("all");
  const [jobs, setJobs] = useState<MediaJob[]>([]);
  const [loading, setLoading] = useState(true);
  const [submitting, setSubmitting] = useState(false);

  const [prompt, setPrompt] = useState("");
  const [negativePrompt, setNegativePrompt] = useState("");
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [selectedModelId, setSelectedModelId] = useState("");
  const [width, setWidth] = useState(1024);
  const [height, setHeight] = useState(1024);
  const [steps, setSteps] = useState("");
  const [seed, setSeed] = useState("");
  const [videoFrames, setVideoFrames] = useState(33);
  const [fps, setFps] = useState(16);
  const [lightboxJob, setLightboxJob] = useState<MediaJob | null>(null);

  const imageModels = useMemo(
    () => models.filter((m) => m.engine === "sd.cpp" && m.modality === "image"),
    [models],
  );
  const videoModels = useMemo(
    () => models.filter((m) => m.engine === "sd.cpp" && m.modality === "video"),
    [models],
  );
  const activeModels = kind === "image" ? imageModels : videoModels;

  useEffect(() => {
    const preferred = kind === "image" ? settings.default_image_model : settings.default_video_model;
    if (activeModels.some((m) => m.id === selectedModelId)) return;
    if (preferred && activeModels.some((m) => m.id === preferred)) {
      setSelectedModelId(preferred);
    } else {
      setSelectedModelId(activeModels[0]?.id ?? "");
    }
  }, [kind, activeModels, selectedModelId, settings.default_image_model, settings.default_video_model]);

  const handleSwitchKind = (next: MediaKind) => {
    setKind(next);
    if (next === "video") {
      setWidth(832);
      setHeight(480);
    } else {
      setWidth(1024);
      setHeight(1024);
    }
  };

  const refresh = useCallback(async () => {
    try {
      const res = await api.listMedia({ limit: 80 });
      setJobs(res.jobs);
    } catch (err) {
      onNotify(`Failed to load media gallery: ${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setLoading(false);
    }
  }, [onNotify]);

  useEffect(() => {
    void refresh();
  }, [refresh, syncVersion]);

  useEffect(() => {
    if (!lightboxJob) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setLightboxJob(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [lightboxJob]);

  const handleGenerate = async () => {
    const clean = prompt.trim();
    if (!clean) {
      onNotify("Enter a prompt first", "error");
      return;
    }
    if (!selectedModelId) {
      onNotify(`No enabled ${kind} model in models.py`, "error");
      return;
    }
    setSubmitting(true);
    try {
      const parsedSteps = steps.trim() ? Number(steps) : undefined;
      const parsedSeed = seed.trim() ? Number(seed) : undefined;
      const job = await api.generateMedia({
        kind,
        prompt: clean,
        model_id: selectedModelId,
        negative_prompt: negativePrompt.trim() || undefined,
        width,
        height,
        steps: parsedSteps && Number.isFinite(parsedSteps) ? parsedSteps : undefined,
        seed: parsedSeed !== undefined && Number.isFinite(parsedSeed) ? parsedSeed : undefined,
        video_frames: kind === "video" ? videoFrames : undefined,
        fps: kind === "video" ? fps : undefined,
      });
      setJobs((prev) => [job, ...prev.filter((x) => x.id !== job.id)]);
      onNotify(
        kind === "video"
          ? `Queued video on ${selectedModelId} (SYCL1)`
          : `Generating image with ${selectedModelId} (SYCL1)...`,
        "info",
      );
    } catch (err) {
      onNotify(`Generation failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setSubmitting(false);
    }
  };

  const handleCancel = async (id: string) => {
    try {
      const updated = await api.cancelMediaJob(id);
      setJobs((prev) => prev.map((j) => (j.id === id ? updated : j)));
      onNotify("Cancelled media job", "info");
    } catch (err) {
      onNotify(`Cancel failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    }
  };

  const handleDelete = async (id: string) => {
    try {
      await api.deleteMediaJob(id);
      setJobs((prev) => prev.filter((j) => j.id !== id));
      if (lightboxJob?.id === id) setLightboxJob(null);
      onNotify("Deleted media item", "ok");
    } catch (err) {
      onNotify(`Delete failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    }
  };

  const reuseJob = (job: MediaJob) => {
    handleSwitchKind(job.kind);
    setPrompt(job.prompt);
    setNegativePrompt(job.negative_prompt || "");
    if (job.model_id) setSelectedModelId(job.model_id);
    const p = job.params || {};
    if (typeof p.width === "number") setWidth(p.width);
    if (typeof p.height === "number") setHeight(p.height);
    if (typeof p.steps === "number") setSteps(String(p.steps));
    if (typeof p.seed === "number") setSeed(String(p.seed));
    if (typeof p.video_frames === "number") setVideoFrames(p.video_frames);
    if (typeof p.fps === "number") setFps(p.fps);
  };

  const visibleJobs = useMemo(
    () => (filter === "all" ? jobs : jobs.filter((j) => j.kind === filter)),
    [jobs, filter],
  );

  const presets = kind === "image" ? IMAGE_PRESETS : VIDEO_PRESETS;

  return (
    <div style={{ height: "100%", overflowY: "auto", padding: "14px 16px 28px", display: "flex", flexDirection: "column", gap: 14 }}>
      {/* Header */}
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 10 }}>
        <div>
          <div style={{ fontFamily: "var(--font-mono)", fontSize: 13, letterSpacing: "0.16em", color: "var(--cyan)", display: "flex", alignItems: "center", gap: 8 }}>
            <Sparkles size={15} />
            MEDIA STUDIO // SYCL1
          </div>
          <div style={{ fontSize: 12, color: "var(--text-muted)", marginTop: 2 }}>
            Local image &amp; video synthesis via <code>sd-server</code> behind <code>llama-swap</code> — J.A.R.V.I.S. stays resident on <code>SYCL0</code>.
          </div>
        </div>
        <button type="button" className="btn ghost sm" onClick={() => void refresh()}>
          <RefreshCw size={13} /> Refresh
        </button>
      </div>

      {/* Composer Card */}
      <div className="hud-card" style={{ padding: 14, display: "flex", flexDirection: "column", gap: 10 }}>
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
          <div style={{ display: "flex", gap: 6 }}>
            <button
              type="button"
              className={`btn sm ${kind === "image" ? "primary" : "ghost"}`}
              onClick={() => handleSwitchKind("image")}
            >
              <ImageIcon size={13} /> Image ({imageModels.length})
            </button>
            <button
              type="button"
              className={`btn sm ${kind === "video" ? "primary" : "ghost"}`}
              onClick={() => handleSwitchKind("video")}
            >
              <Film size={13} /> Video ({videoModels.length})
            </button>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 8, flex: "1 1 260px", maxWidth: 420 }}>
            <select
              className="select"
              value={selectedModelId}
              onChange={(e) => setSelectedModelId(e.target.value)}
              disabled={activeModels.length === 0}
            >
              {activeModels.length === 0 ? (
                <option value="">No enabled {kind} model in models.py</option>
              ) : (
                activeModels.map((m) => (
                  <option key={m.id} value={m.id}>
                    [{m.device}] {m.id} — {m.name}
                  </option>
                ))
              )}
            </select>
          </div>
        </div>

        <textarea
          className="input"
          rows={3}
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          onKeyDown={(e) => {
            if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
              e.preventDefault();
              void handleGenerate();
            }
          }}
          placeholder={
            kind === "image"
              ? "Describe the image to render (Ctrl+Enter to generate)..."
              : "Describe the scene and camera motion for Wan 2.2 video (Ctrl+Enter to generate)..."
          }
          style={{ resize: "vertical", minHeight: 72 }}
        />

        {/* Quick presets + generate row */}
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
            {presets.map((p) => (
              <button
                key={p.label}
                type="button"
                className={`btn sm ${width === p.w && height === p.h ? "amber" : "ghost"}`}
                onClick={() => {
                  setWidth(p.w);
                  setHeight(p.h);
                }}
              >
                {p.label}
              </button>
            ))}
            <button
              type="button"
              className="btn sm ghost"
              onClick={() => setShowAdvanced((v) => !v)}
            >
              {showAdvanced ? <ChevronDown size={13} /> : <ChevronRight size={13} />} Advanced
            </button>
          </div>

          <button
            type="button"
            className="btn primary"
            disabled={submitting || !prompt.trim() || !selectedModelId}
            onClick={() => void handleGenerate()}
          >
            <Sparkles size={14} /> {submitting ? "Dispatching..." : kind === "video" ? "Generate Video" : "Generate Image"}
          </button>
        </div>

        {showAdvanced && (
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(140px, 1fr))",
              gap: 10,
              paddingTop: 8,
              borderTop: "1px solid var(--border-subtle)",
            }}
          >
            <div style={{ gridColumn: "1 / -1" }}>
              <label className="hud-label" style={{ marginBottom: 4 }}>Negative Prompt</label>
              <input
                className="input"
                value={negativePrompt}
                onChange={(e) => setNegativePrompt(e.target.value)}
                placeholder="Optional elements to avoid..."
              />
            </div>
            <div>
              <label className="hud-label" style={{ marginBottom: 4 }}>Width</label>
              <input
                type="number"
                className="input"
                step={16}
                min={256}
                max={2048}
                value={width}
                onChange={(e) => setWidth(Number(e.target.value) || 512)}
              />
            </div>
            <div>
              <label className="hud-label" style={{ marginBottom: 4 }}>Height</label>
              <input
                type="number"
                className="input"
                step={16}
                min={256}
                max={2048}
                value={height}
                onChange={(e) => setHeight(Number(e.target.value) || 512)}
              />
            </div>
            <div>
              <label className="hud-label" style={{ marginBottom: 4 }}>Steps (blank = default)</label>
              <input
                type="number"
                className="input"
                min={1}
                max={100}
                value={steps}
                onChange={(e) => setSteps(e.target.value)}
                placeholder="model default"
              />
            </div>
            <div>
              <label className="hud-label" style={{ marginBottom: 4 }}>Seed (blank = random)</label>
              <input
                type="number"
                className="input"
                value={seed}
                onChange={(e) => setSeed(e.target.value)}
                placeholder="random"
              />
            </div>
            {kind === "video" && (
              <>
                <div>
                  <label className="hud-label" style={{ marginBottom: 4 }}>Frames</label>
                  <input
                    type="number"
                    className="input"
                    min={9}
                    max={161}
                    step={4}
                    value={videoFrames}
                    onChange={(e) => setVideoFrames(Number(e.target.value) || 33)}
                  />
                </div>
                <div>
                  <label className="hud-label" style={{ marginBottom: 4 }}>FPS</label>
                  <input
                    type="number"
                    className="input"
                    min={8}
                    max={60}
                    value={fps}
                    onChange={(e) => setFps(Number(e.target.value) || 16)}
                  />
                </div>
              </>
            )}
          </div>
        )}
      </div>

      {/* Gallery Filter Bar */}
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
        <div className="hud-label">
          <span>GALLERY ({visibleJobs.length})</span>
        </div>
        <div style={{ display: "flex", gap: 6 }}>
          {(["all", "image", "video"] as const).map((f) => (
            <button
              key={f}
              type="button"
              className={`btn sm ${filter === f ? "primary" : "ghost"}`}
              onClick={() => setFilter(f)}
            >
              {f === "all" ? "All" : f === "image" ? "Images" : "Videos"}
            </button>
          ))}
        </div>
      </div>

      {/* Gallery Grid */}
      {loading ? (
        <div style={{ color: "var(--text-muted)", fontSize: 13, padding: 24, textAlign: "center" }}>
          Loading gallery...
        </div>
      ) : visibleJobs.length === 0 ? (
        <div className="hud-card" style={{ padding: 28, textAlign: "center", color: "var(--text-muted)", fontSize: 13 }}>
          No creations yet. Type a prompt above or ask J.A.R.V.I.S. in Comms to generate an image or video.
        </div>
      ) : (
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fill, minmax(270px, 1fr))",
            gap: 12,
          }}
        >
          {visibleJobs.map((job) => {
            const active = job.status === "queued" || job.status === "running";
            const pct = Math.round((job.progress || 0) * 100);
            return (
              <div
                key={job.id}
                className="hud-card"
                style={{ padding: 10, display: "flex", flexDirection: "column", gap: 8 }}
              >
                {/* Media Preview */}
                <div
                  style={{
                    aspectRatio: "16 / 10",
                    background: "rgba(0, 0, 0, 0.35)",
                    borderRadius: 6,
                    overflow: "hidden",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    position: "relative",
                    border: "1px solid var(--border-subtle)",
                  }}
                >
                  {job.file_url && job.kind === "image" && (
                    <img
                      src={job.file_url}
                      alt={job.prompt}
                      onClick={() => setLightboxJob(job)}
                      style={{ width: "100%", height: "100%", objectFit: "cover", cursor: "pointer" }}
                    />
                  )}
                  {job.file_url && job.kind === "video" && (
                    <div
                      onClick={() => setLightboxJob(job)}
                      role="button"
                      tabIndex={0}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" || e.key === " ") {
                          e.preventDefault();
                          setLightboxJob(job);
                        }
                      }}
                      style={{
                        width: "100%",
                        height: "100%",
                        position: "relative",
                        cursor: "pointer",
                        background: "#000",
                      }}
                      title="Click to expand & play"
                    >
                      <video
                        src={job.file_url}
                        muted
                        playsInline
                        loop
                        preload="metadata"
                        onMouseEnter={(e) => void e.currentTarget.play().catch(() => {})}
                        onMouseLeave={(e) => {
                          e.currentTarget.pause();
                          e.currentTarget.currentTime = 0;
                        }}
                        style={{ width: "100%", height: "100%", objectFit: "cover", display: "block" }}
                      />
                      <div
                        style={{
                          position: "absolute",
                          inset: 0,
                          display: "flex",
                          alignItems: "center",
                          justifyContent: "center",
                          pointerEvents: "none",
                        }}
                      >
                        <div
                          style={{
                            width: 42,
                            height: 42,
                            borderRadius: "50%",
                            background: "rgba(4, 12, 20, 0.72)",
                            border: "1px solid var(--cyan)",
                            display: "flex",
                            alignItems: "center",
                            justifyContent: "center",
                            color: "var(--cyan)",
                            boxShadow: "0 0 18px rgba(56, 232, 255, 0.25)",
                          }}
                        >
                          <Play size={18} style={{ marginLeft: 2 }} />
                        </div>
                      </div>
                    </div>
                  )}
                  {!job.file_url && (
                    <div style={{ padding: 14, textAlign: "center", width: "100%" }}>
                      {active ? (
                        <>
                          <div style={{ fontFamily: "var(--font-mono)", fontSize: 11, color: "var(--cyan)", marginBottom: 8 }}>
                            {job.stage
                              ? `${job.stage.toUpperCase()} · ${pct}%`
                              : job.status === "queued"
                                ? "QUEUED ON SYCL1..."
                                : `RENDERING · ${pct}%`}
                          </div>
                          <div style={{ height: 4, background: "rgba(255,255,255,0.08)", borderRadius: 2, overflow: "hidden" }}>
                            <div
                              style={{
                                height: "100%",
                                width: `${Math.max(5, pct)}%`,
                                background: "var(--cyan)",
                                transition: "width 0.3s ease",
                              }}
                            />
                          </div>
                        </>
                      ) : (
                        <div style={{ color: "var(--crimson)", fontSize: 11.5 }}>
                          {job.error || job.status}
                        </div>
                      )}
                    </div>
                  )}
                  <span
                    className={`pill ${
                      job.status === "completed" ? "emerald" : active ? "amber" : "crimson"
                    }`}
                    style={{ position: "absolute", top: 6, left: 6 }}
                  >
                    {job.kind} · {job.status}
                  </span>
                </div>

                {/* Prompt & Meta */}
                <div
                  style={{
                    fontSize: 12.5,
                    lineHeight: 1.35,
                    display: "-webkit-box",
                    WebkitLineClamp: 2,
                    WebkitBoxOrient: "vertical",
                    overflow: "hidden",
                  }}
                  title={job.prompt}
                >
                  {job.prompt}
                </div>

                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6, marginTop: "auto" }}>
                  <span style={{ fontFamily: "var(--font-mono)", fontSize: 10, color: "var(--text-muted)" }}>
                    {job.model_id}
                    {formatDuration(job) ? ` · ${formatDuration(job)}` : ""}
                  </span>
                  <div style={{ display: "flex", gap: 4 }}>
                    {active ? (
                      <button type="button" className="btn ghost sm" onClick={() => void handleCancel(job.id)} title="Cancel">
                        <Square size={12} />
                      </button>
                    ) : (
                      <>
                        <button type="button" className="btn ghost sm" onClick={() => reuseJob(job)} title="Reuse prompt & settings">
                          <RotateCcw size={12} />
                        </button>
                        {job.file_url && (
                          <button type="button" className="btn ghost sm" onClick={() => setLightboxJob(job)} title="Expand">
                            <Maximize2 size={12} />
                          </button>
                        )}
                        {job.file_url && (
                          <a className="btn ghost sm" href={job.file_url} download title="Download">
                            <Download size={12} />
                          </a>
                        )}
                      </>
                    )}
                    <button type="button" className="btn ghost sm" onClick={() => void handleDelete(job.id)} title="Delete">
                      <Trash2 size={12} />
                    </button>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* Lightbox Modal */}
      {lightboxJob && lightboxJob.file_url && (
        <div className="modal-backdrop" onClick={() => setLightboxJob(null)}>
          <div
            className="modal-panel"
            style={{ maxWidth: 920, width: "92vw" }}
            onClick={(e) => e.stopPropagation()}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
              <span style={{ fontFamily: "var(--font-mono)", fontSize: 11.5, color: "var(--cyan)" }}>
                {lightboxJob.model_id} · #{lightboxJob.id}
              </span>
              <div style={{ display: "flex", gap: 6 }}>
                <a className="btn sm primary" href={lightboxJob.file_url} download>
                  <Download size={13} /> Download
                </a>
                <button type="button" className="btn ghost sm" onClick={() => setLightboxJob(null)}>
                  <X size={15} />
                </button>
              </div>
            </div>
            {lightboxJob.kind === "video" ? (
              <video
                key={lightboxJob.id}
                src={lightboxJob.file_url}
                controls
                autoPlay
                playsInline
                loop
                style={{
                  width: "100%",
                  maxHeight: "72vh",
                  objectFit: "contain",
                  borderRadius: 8,
                  display: "block",
                  background: "#000",
                }}
              />
            ) : (
              <img
                src={lightboxJob.file_url}
                alt={lightboxJob.prompt}
                style={{ width: "100%", maxHeight: "72vh", objectFit: "contain", borderRadius: 8, display: "block" }}
              />
            )}
            <div style={{ marginTop: 10, fontSize: 13, color: "var(--text-muted)" }}>
              {lightboxJob.prompt}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
