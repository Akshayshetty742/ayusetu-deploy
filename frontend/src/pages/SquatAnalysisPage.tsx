import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Camera,
  CameraOff,
  Loader2,
  Pause,
  Play,
  RotateCcw,
  Sparkles,
  UploadCloud,
  Volume2,
  VolumeX,
} from "lucide-react";
import { ApiError, buildLiveWebSocketUrl, uploadVideoWithProgress } from "../api";
import {
  drawHighlightedSkeleton,
  getPreferredVideoConstraints,
  LiveHudViewport,
} from "../components/HudFrame";
import { RepCard } from "../components/RepCard";
import { ResearchDisclaimerBadge } from "../components/ResearchBadge";
import type { AnalyzedRep, SessionSummary } from "../types";

const MODEL_OPTIONS = [
  { key: "soft_voting_svm_rf", label: "Soft-Voting (SVM + RF)", tag: "Primary" },
  { key: "random_forest_tuned", label: "Random Forest Tuned", tag: "Fallback" },
];

// MediaPipe BlazePose edges for skeleton overlay
const POSE_EDGES: Array<[number, number]> = [
  [11, 12],
  [11, 23],
  [12, 24],
  [23, 24],
  [23, 25],
  [25, 27],
  [24, 26],
  [26, 28],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
];

export function SquatAnalysisPage({ defaultVoice = true }: { defaultVoice?: boolean }) {
  const [tab, setTab] = useState<"upload" | "live">("upload");
  const [modelKey, setModelKey] = useState("soft_voting_svm_rf");

  // Upload state
  const [dragActive, setDragActive] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadPct, setUploadPct] = useState(0);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploadResult, setUploadResult] = useState<SessionSummary | null>(null);

  // Live webcam state
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const timerRef = useRef<number | null>(null);
  const startTsRef = useRef<number>(0);
  const lastCueRef = useRef<string>("");
  const frameInFlightRef = useRef<boolean>(false);
  const intentionalStopRef = useRef<boolean>(false);
  const pausedRef = useRef<boolean>(false);
  const pausedAccumRef = useRef<number>(0);
  const pauseStartRef = useRef<number>(0);

  const [liveActive, setLiveActive] = useState(false);
  const [paused, setPaused] = useState(false);
  const [voiceOn, setVoiceOn] = useState(defaultVoice);
  const [livePhase, setLivePhase] = useState("IDLE");
  const [liveRepCount, setLiveRepCount] = useState(0);
  const [liveKneeAngle, setLiveKneeAngle] = useState<number | null>(null);
  const [liveCues, setLiveCues] = useState<string[]>([]);
  const [liveReps, setLiveReps] = useState<AnalyzedRep[]>([]);
  const [liveError, setLiveError] = useState<string | null>(null);
  const [liveSummary, setLiveSummary] = useState<SessionSummary | null>(null);

  const speakCue = useCallback(
    (text: string) => {
      if (!voiceOn || typeof window === "undefined" || !("speechSynthesis" in window)) return;
      if (!text || text === lastCueRef.current) return;
      lastCueRef.current = text;
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(text);
      u.rate = 1.05;
      window.speechSynthesis.speak(u);
    },
    [voiceOn]
  );

  const clearCanvas = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);
  };

  const stopLive = useCallback((sendStop = true) => {
    intentionalStopRef.current = true;
    frameInFlightRef.current = false;
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      if (sendStop) wsRef.current.send(JSON.stringify({ type: "stop" }));
      else wsRef.current.close();
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    clearCanvas();
    setLiveActive(false);
  }, []);

  useEffect(() => () => stopLive(false), [stopLive]);

  const togglePause = () => {
    if (!liveActive) return;
    if (!pausedRef.current) {
      pausedRef.current = true;
      pauseStartRef.current = performance.now();
      setPaused(true);
    } else {
      pausedAccumRef.current += performance.now() - pauseStartRef.current;
      pausedRef.current = false;
      setPaused(false);
    }
  };

  const retryLive = () => {
    setLiveReps([]);
    setLiveRepCount(0);
    setLiveKneeAngle(null);
    setLiveCues([]);
    setLiveSummary(null);
    setLivePhase("STANDING");
    lastCueRef.current = "";
    pausedAccumRef.current = 0;
    pausedRef.current = false;
    setPaused(false);
    startTsRef.current = performance.now();
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: "reset" }));
    }
  };

  const drawOverlay = (landmarks: number[][] | null, cues: string[] = []) => {
    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;
    drawHighlightedSkeleton(canvas, video, landmarks, POSE_EDGES, cues, "#14b8a6", "#5eead4");
  };

  const startLive = async () => {
    setLiveError(null);
    setLiveSummary(null);
    setLiveReps([]);
    setLiveRepCount(0);
    setLivePhase("CONNECTING");
    lastCueRef.current = "";

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: getPreferredVideoConstraints(),
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }

      const ws = new WebSocket(buildLiveWebSocketUrl(modelKey));
      wsRef.current = ws;

      const offscreen = document.createElement("canvas");
      const octx = offscreen.getContext("2d");

      ws.onopen = () => {
        intentionalStopRef.current = false;
        frameInFlightRef.current = false;
        pausedRef.current = false;
        pausedAccumRef.current = 0;
        setPaused(false);
        setLiveActive(true);
        setLivePhase("STANDING");
        startTsRef.current = performance.now();
        timerRef.current = window.setInterval(() => {
          const video = videoRef.current;
          if (pausedRef.current) return;
          if (!video || !octx || ws.readyState !== WebSocket.OPEN || video.readyState < 2) return;
          if (frameInFlightRef.current || ws.bufferedAmount > 0) return;
          offscreen.width = 480;
          offscreen.height =
            Math.round((video.videoHeight / Math.max(video.videoWidth, 1)) * 480) || 360;
          octx.drawImage(video, 0, 0, offscreen.width, offscreen.height);
          const dataUrl = offscreen.toDataURL("image/jpeg", 0.7);
          const elapsed = (performance.now() - startTsRef.current - pausedAccumRef.current) / 1000;
          frameInFlightRef.current = true;
          ws.send(
            JSON.stringify({
              type: "frame",
              data: dataUrl,
              timestamp_s: elapsed,
            })
          );
        }, 125); // Max ~8 FPS; backpressure-gated by server response
      };

      ws.onmessage = (ev) => {
        let msg: Record<string, any>;
        try {
          msg = JSON.parse(ev.data);
        } catch {
          frameInFlightRef.current = false;
          setLiveError("Received malformed message from server.");
          return;
        }
        if (msg.type === "frame_result") {
          frameInFlightRef.current = false;
          setLivePhase(msg.phase);
          setLiveRepCount(msg.rep_count);
          setLiveKneeAngle(msg.knee_angle);
          setLiveCues(msg.cues || []);
          drawOverlay(msg.landmarks, msg.cues || []);
          if (msg.completed_rep) {
            setLiveReps((prev) => [...prev, msg.completed_rep]);
            speakCue(`Rep ${msg.completed_rep.rep_number} ${msg.completed_rep.depth_quality}`);
          } else if (msg.cues?.[0]) {
            const cue = String(msg.cues[0]);
            if (cue.includes("upright") || cue.includes("outward") || cue.includes("deeper")) {
              speakCue(cue);
            }
          }
        } else if (msg.type === "error") {
          frameInFlightRef.current = false;
          setLiveError(msg.detail || "Stream processing error.");
        } else if (msg.type === "session_complete") {
          frameInFlightRef.current = false;
          intentionalStopRef.current = true;
          if (msg.saved) setLiveSummary(msg.summary);
          ws.close();
        }
      };

      ws.onerror = () => {
        setLiveError("WebSocket connection error. Verify FastAPI backend is running.");
        stopLive(false);
      };

      ws.onclose = (ev) => {
        frameInFlightRef.current = false;
        if (!intentionalStopRef.current && ev.code !== 1000) {
          setLiveError(
            ev.code === 4401
              ? "Session expired. Please sign in again."
              : `Live connection closed unexpectedly (code ${ev.code}).`
          );
          if (timerRef.current !== null) {
            window.clearInterval(timerRef.current);
            timerRef.current = null;
          }
          if (streamRef.current) {
            streamRef.current.getTracks().forEach((t) => t.stop());
            streamRef.current = null;
          }
          clearCanvas();
          setLiveActive(false);
        }
      };
    } catch (err) {
      setLiveError(
        err instanceof Error ? err.message : "Camera permission denied or unavailable."
      );
      stopLive(false);
    }
  };

  const handleUpload = async () => {
    if (!selectedFile) return;
    setUploading(true);
    setUploadPct(0);
    setUploadError(null);
    setUploadResult(null);

    try {
      const url = `/api/analyze/upload?model_key=${encodeURIComponent(modelKey)}`;
      const res = await uploadVideoWithProgress<SessionSummary>(url, selectedFile, setUploadPct);
      setUploadResult(res);
    } catch (err) {
      setUploadError(err instanceof ApiError ? err.message : "Video analysis failed.");
    } finally {
      setUploading(false);
    }
  };

  return (
    <div className="space-y-6 animate-fade-in-up">
      {/* Header & Glowing Pill Model Selector */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="flex items-center gap-2.5">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-teal-500/12 ring-1 ring-teal-400/25">
              <Activity className="h-5 w-5 text-teal-300" />
            </div>
            <div>
              <h1 className="font-display text-2xl font-bold tracking-tight text-white">
                Squat Analysis
              </h1>
              <p className="text-sm text-slate-400">
                Real-time posture cues paired with Phase 6.5 clean-v2 ML scoring (front-view).
              </p>
            </div>
          </div>
        </div>

        <div className="flex flex-col items-start gap-1.5">
          <span className="text-[10px] font-semibold uppercase tracking-[0.14em] text-slate-500">
            ML Scoring Model
          </span>
          <div className="inline-flex flex-wrap gap-1.5 rounded-xl border border-white/[0.08] bg-surface-900/90 p-1 backdrop-blur-md">
            {MODEL_OPTIONS.map((m) => {
              const active = modelKey === m.key;
              return (
                <button
                  key={m.key}
                  type="button"
                  disabled={liveActive || uploading}
                  onClick={() => setModelKey(m.key)}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition duration-200 disabled:opacity-60 ${
                    active
                      ? "bg-teal-500/20 text-teal-200 ring-1 ring-teal-400/40 shadow-[0_0_16px_-6px_rgba(45,212,191,0.65)]"
                      : "text-slate-400 hover:text-white"
                  }`}
                >
                  {active && <Sparkles className="h-3 w-3 text-teal-300" />}
                  <span>{m.label}</span>
                  <span
                    className={`rounded-full px-1.5 py-0.5 text-[9px] font-bold uppercase ${
                      active ? "bg-teal-400/20 text-teal-200" : "bg-white/[0.06] text-slate-400"
                    }`}
                  >
                    {m.tag}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      </div>

      <ResearchDisclaimerBadge />

      {/* Glassmorphic Segmented Tabs */}
      <div className="inline-flex rounded-xl border border-white/[0.09] bg-surface-900/85 p-1 backdrop-blur-md">
        <button
          onClick={() => {
            if (liveActive) stopLive(true);
            setTab("upload");
          }}
          className={`flex items-center gap-2 rounded-lg px-4 py-2 text-xs font-semibold transition duration-200 ${
            tab === "upload"
              ? "bg-surface-800 text-teal-200 ring-1 ring-teal-400/30 shadow-[0_0_16px_-6px_rgba(45,212,191,0.5)]"
              : "text-slate-400 hover:text-white"
          }`}
        >
          <UploadCloud className="h-4 w-4" />
          Video Upload
        </button>
        <button
          onClick={() => setTab("live")}
          className={`flex items-center gap-2 rounded-lg px-4 py-2 text-xs font-semibold transition duration-200 ${
            tab === "live"
              ? "bg-surface-800 text-teal-200 ring-1 ring-teal-400/30 shadow-[0_0_16px_-6px_rgba(45,212,191,0.5)]"
              : "text-slate-400 hover:text-white"
          }`}
        >
          <Camera className="h-4 w-4" />
          Live Webcam
        </button>
      </div>

      {tab === "upload" ? (
        <div className="space-y-6">
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragActive(false);
              const f = e.dataTransfer.files?.[0];
              if (f) {
                setSelectedFile(f);
                setUploadResult(null);
                setUploadError(null);
              }
            }}
            className={`glass-card group relative flex flex-col items-center justify-center overflow-hidden rounded-3xl border-2 border-dashed p-12 text-center transition duration-200 ${
              dragActive
                ? "border-teal-400 bg-teal-500/10 shadow-[0_0_36px_-10px_rgba(45,212,191,0.45)]"
                : "border-white/15 hover:border-teal-400/45 hover:bg-surface-850/85"
            }`}
          >
            <div className="flex h-14 w-14 items-center justify-center rounded-2xl bg-teal-500/12 ring-1 ring-teal-400/25 shadow-[0_0_24px_-8px_rgba(45,212,191,0.5)] transition group-hover:scale-105">
              <UploadCloud className="h-7 w-7 text-teal-300" />
            </div>
            <p className="mt-4 font-display text-base font-bold text-white">
              {selectedFile ? selectedFile.name : "Drag & drop a front-view squat video"}
            </p>
            <p className="mt-1.5 max-w-md text-xs text-slate-400">
              Supports MP4, AVI, MOV, MKV, WEBM (max 100 MB). Uploaded files are deleted immediately
              after analysis.
            </p>

            <div className="mt-6 flex flex-wrap items-center justify-center gap-3">
              <label className="btn-secondary cursor-pointer">
                Choose File
                <input
                  type="file"
                  accept=".mp4,.avi,.mov,.mkv,.webm"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) {
                      setSelectedFile(f);
                      setUploadResult(null);
                      setUploadError(null);
                    }
                  }}
                />
              </label>
              <button
                onClick={handleUpload}
                disabled={!selectedFile || uploading}
                className="btn-primary px-5"
              >
                {uploading && <Loader2 className="h-4 w-4 animate-spin" />}
                {uploading ? `Analyzing (${uploadPct}%)` : "Run Analysis"}
              </button>
            </div>

            {uploading && (
              <div className="mt-6 w-full max-w-md">
                <div className="h-2 overflow-hidden rounded-full bg-white/[0.08]">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-teal-400 to-emerald-400 shadow-[0_0_12px_rgba(45,212,191,0.6)] transition-all duration-300"
                    style={{ width: `${uploadPct}%` }}
                  />
                </div>
                <p className="mt-2 font-mono text-[11px] text-slate-400">
                  {uploadPct < 100
                    ? `Uploading video: ${uploadPct}%`
                    : "Running MediaPipe + FSM + Phase 6.5 ML scoring..."}
                </p>
              </div>
            )}
          </div>

          {uploadError && (
            <div className="rounded-xl border border-rose-500/35 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
              {uploadError}
            </div>
          )}

          {uploadResult && <AnalysisResultsView summary={uploadResult} />}
        </div>
      ) : (
        <div className="space-y-6">
          <div className="glass-card rounded-3xl p-5 sm:p-6 space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2.5">
                {!liveActive ? (
                  <button onClick={startLive} className="btn-primary">
                    <Camera className="h-4 w-4" />
                    Start Live Webcam
                  </button>
                ) : (
                  <>
                    <button onClick={togglePause} className="btn-secondary">
                      {paused ? (
                        <Play className="h-4 w-4 text-emerald-400" />
                      ) : (
                        <Pause className="h-4 w-4 text-amber-400" />
                      )}
                      {paused ? "Resume" : "Pause"}
                    </button>
                    <button onClick={retryLive} className="btn-secondary">
                      <RotateCcw className="h-4 w-4" />
                      Retry
                    </button>
                    <button onClick={() => stopLive(true)} className="btn-danger">
                      <CameraOff className="h-4 w-4" />
                      Stop &amp; Save
                    </button>
                  </>
                )}

                <button
                  type="button"
                  onClick={() => setVoiceOn((v) => !v)}
                  className="btn-secondary"
                >
                  {voiceOn ? (
                    <Volume2 className="h-4 w-4 text-teal-400" />
                  ) : (
                    <VolumeX className="h-4 w-4 text-slate-500" />
                  )}
                  Voice: {voiceOn ? "On" : "Off"}
                </button>
              </div>

              <div className="flex flex-wrap items-center gap-3 text-xs">
                <span className="rounded-full border border-white/10 bg-surface-950/80 px-3 py-1 font-mono text-slate-300">
                  Knee:{" "}
                  <strong className="text-white tabular-nums">
                    {liveKneeAngle !== null ? `${liveKneeAngle.toFixed(1)}°` : "—"}
                  </strong>
                </span>
              </div>
            </div>

            {liveError && (
              <div className="rounded-xl border border-rose-500/35 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
                {liveError}
              </div>
            )}

            <LiveHudViewport
              active={liveActive}
              accent="teal"
              badgeLeft={
                <span className="inline-flex items-center gap-2 rounded-full border border-teal-400/35 bg-surface-950/80 px-3 py-1 text-xs font-semibold text-teal-200 backdrop-blur-md">
                  <span className="h-2 w-2 rounded-full bg-teal-400 animate-pulse" />
                  {livePhase}
                </span>
              }
              badgeRight={
                <div className="flex items-center gap-2">
                  <span className="rounded-full border border-white/15 bg-surface-950/80 px-3 py-1 font-mono text-xs font-bold text-white backdrop-blur-md tabular-nums">
                    REPS {liveRepCount}
                  </span>
                  {liveKneeAngle !== null && (
                    <span className="rounded-full border border-cyan-400/30 bg-surface-950/80 px-3 py-1 font-mono text-xs font-bold text-cyan-200 backdrop-blur-md tabular-nums">
                      {liveKneeAngle.toFixed(0)}°
                    </span>
                  )}
                </div>
              }
              cue={liveCues[0] ?? null}
              emptyState={
                <>
                  <div className="flex h-14 w-14 items-center justify-center rounded-2xl bg-teal-500/10 ring-1 ring-teal-400/25">
                    <Camera className="h-7 w-7 text-teal-300" />
                  </div>
                  <p className="mt-3 font-display text-sm font-semibold text-white">
                    Camera Ready
                  </p>
                  <p className="mt-1 max-w-sm text-xs text-slate-400">
                    Face the camera head-to-ankle with bright lighting before starting analysis.
                  </p>
                </>
              }
            >
              <video ref={videoRef} playsInline muted className="h-full w-full object-contain" />
              <canvas
                ref={canvasRef}
                className="pointer-events-none absolute inset-0 h-full w-full object-contain"
              />
            </LiveHudViewport>
          </div>

          {liveSummary && (
            <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-4 py-3 text-xs text-emerald-200">
              Session saved to history! ({liveSummary.total_reps} reps recorded)
            </div>
          )}

          {liveReps.length > 0 && (
            <div>
              <h2 className="mb-3 font-display text-sm font-bold text-white">
                Completed Live Reps
              </h2>
              <div className="grid gap-4 md:grid-cols-2">
                {liveReps.map((r) => (
                  <RepCard key={r.rep_number} rep={r} />
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function AnalysisResultsView({ summary }: { summary: SessionSummary }) {
  const reps = summary.reps ?? [];
  return (
    <div className="space-y-5">
      {Boolean(summary.fps_mismatch_warning) && (
        <div className="flex items-start gap-2.5 rounded-xl border border-amber-400/35 bg-amber-500/10 px-4 py-3 text-xs text-amber-200">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
          <p>
            <strong>FPS mismatch notice:</strong> Captured at{" "}
            <span className="font-mono">{summary.capture_fps} FPS</span>, while Phase 6.5 models
            were trained on <span className="font-mono">{summary.training_fps ?? 15.0} FPS</span>.
            Temporal/jerk features may experience domain shift.
          </p>
        </div>
      )}

      <div className="glass-card rounded-2xl p-5">
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
          <Stat label="Total Reps" value={String(summary.total_reps)} />
          <Stat label="FSM Valid Depth" value={String(summary.fsm_valid_reps)} />
          <Stat label="ML Scored" value={`${summary.ml_scored_reps}/${summary.total_reps}`} />
          <Stat
            label="Avg ML p_good"
            value={
              summary.avg_ml_prob_good !== null
                ? `${(summary.avg_ml_prob_good * 100).toFixed(1)}%`
                : "—"
            }
            accent
          />
          <Stat
            label="Frames Detected"
            value={
              summary.frames_seen
                ? `${summary.frames_detected}/${summary.frames_seen}`
                : "—"
            }
          />
        </div>
      </div>

      {reps.length === 0 ? (
        <div className="glass-card rounded-2xl p-8 text-center text-sm text-slate-400">
          No full squat repetitions were detected in this video. Ensure full body visibility facing
          the camera.
        </div>
      ) : (
        <div className="grid gap-4 md:grid-cols-2">
          {reps.map((r) => (
            <RepCard key={r.rep_number} rep={r} />
          ))}
        </div>
      )}
    </div>
  );
}

function Stat({ label, value, accent = false }: { label: string; value: string; accent?: boolean }) {
  return (
    <div className="rounded-xl border border-white/[0.06] bg-surface-950/60 p-3.5">
      <p className="text-[10px] font-semibold uppercase tracking-[0.12em] text-slate-500">
        {label}
      </p>
      <p
        className={`mt-1 font-mono text-2xl font-bold tabular-nums ${
          accent ? "text-teal-300" : "text-white"
        }`}
      >
        {value}
      </p>
    </div>
  );
}
