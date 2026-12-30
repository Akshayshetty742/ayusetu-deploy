import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Camera,
  CameraOff,
  CheckCircle2,
  Loader2,
  Pause,
  Play,
  RotateCcw,
  Sun,
  UploadCloud,
  Volume2,
  VolumeX,
} from "lucide-react";
import {
  apiRequest,
  ApiError,
  buildWebSocketUrl,
  uploadVideoWithProgress,
} from "../api";
import {
  drawHighlightedSkeleton,
  getPreferredVideoConstraints,
  LiveHudViewport,
} from "../components/HudFrame";
import { RuleVerifierNote } from "../components/ResearchBadge";
import type { SuryaPoseDef, SuryaSessionSummary } from "../types";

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

const SURYA_DISCLAIMER =
  "Geometric pose verifier (rule-based) — not a clinically validated device or trained ML pose classifier. Does not reuse squat ML models.";

function buildSuryaWsUrl(holdSeconds: number): string {
  return buildWebSocketUrl(
    `/api/analyze/surya/live?hold_seconds=${encodeURIComponent(String(holdSeconds))}`
  );
}

export function SuryaNamaskarPage({ defaultVoice = true }: { defaultVoice?: boolean }) {
  const [poses, setPoses] = useState<SuryaPoseDef[]>([]);
  const [tab, setTab] = useState<"live" | "upload">("live");
  const [holdSeconds, setHoldSeconds] = useState(0.6);
  const [voiceOn, setVoiceOn] = useState(defaultVoice);

  // Live state
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const timerRef = useRef<number | null>(null);
  const startTsRef = useRef<number>(0);
  const lastSpokenRef = useRef<string>("");
  const frameInFlightRef = useRef<boolean>(false);
  const intentionalStopRef = useRef<boolean>(false);
  const pausedRef = useRef<boolean>(false);
  const pausedAccumRef = useRef<number>(0);
  const pauseStartRef = useRef<number>(0);

  const [liveActive, setLiveActive] = useState(false);
  const [paused, setPaused] = useState(false);
  const [expectedStep, setExpectedStep] = useState(1);
  const [completedStepsInRound, setCompletedStepsInRound] = useState(0);
  const [completedRounds, setCompletedRounds] = useState(0);
  const [holdProgress, setHoldProgress] = useState(0);
  const [expectedConf, setExpectedConf] = useState(0);
  const [outOfOrder, setOutOfOrder] = useState<string | null>(null);
  const [cues, setCues] = useState<string[]>([]);
  const [liveError, setLiveError] = useState<string | null>(null);
  const [liveSaved, setLiveSaved] = useState<SuryaSessionSummary | null>(null);

  // Upload state
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadPct, setUploadPct] = useState(0);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploadResult, setUploadResult] = useState<SuryaSessionSummary | null>(null);

  useEffect(() => {
    apiRequest<{ poses: SuryaPoseDef[] }>("/api/analyze/surya/poses")
      .then((d) => setPoses(d.poses))
      .catch(() => setPoses([]));
  }, []);

  const speak = useCallback(
    (text: string) => {
      if (!voiceOn || typeof window === "undefined" || !("speechSynthesis" in window)) return;
      if (!text || text === lastSpokenRef.current) return;
      lastSpokenRef.current = text;
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(text);
      u.rate = 1.02;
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

  const drawOverlay = (landmarks: number[][] | null, activeCues: string[] = []) => {
    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;
    drawHighlightedSkeleton(canvas, video, landmarks, POSE_EDGES, activeCues, "#f59e0b", "#fde68a");
  };

  const resetSequence = () => {
    setExpectedStep(1);
    setCompletedStepsInRound(0);
    setCompletedRounds(0);
    setHoldProgress(0);
    setOutOfOrder(null);
    setCues([]);
    lastSpokenRef.current = "";
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: "reset", fps: 8 }));
    }
  };

  const startLive = async () => {
    setLiveError(null);
    setLiveSaved(null);
    setExpectedStep(1);
    setCompletedStepsInRound(0);
    setCompletedRounds(0);
    setHoldProgress(0);
    setOutOfOrder(null);
    lastSpokenRef.current = "";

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

      const ws = new WebSocket(buildSuryaWsUrl(holdSeconds));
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
          frameInFlightRef.current = true;
          ws.send(
            JSON.stringify({
              type: "frame",
              data: offscreen.toDataURL("image/jpeg", 0.7),
              timestamp_s: (performance.now() - startTsRef.current - pausedAccumRef.current) / 1000,
            })
          );
        }, 125);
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
          const m = msg.metrics || {};
          setExpectedStep(m.expected_step ?? 1);
          setCompletedStepsInRound(m.completed_steps_in_round ?? 0);
          setCompletedRounds(m.completed_rounds ?? 0);
          setHoldProgress(m.hold_progress ?? 0);
          setExpectedConf(m.expected_confidence ?? 0);
          setOutOfOrder(m.out_of_order_warning ?? null);
          setCues(msg.cues || []);
          drawOverlay(msg.landmarks, msg.cues || []);
          if (msg.step_verified) {
            const sv = msg.step_verified;
            speak(`Pose ${sv.pose_step} ${sv.sanskrit_name} verified`);
          }
        } else if (msg.type === "error") {
          frameInFlightRef.current = false;
          setLiveError(msg.detail || "Stream processing error.");
        } else if (msg.type === "session_complete") {
          frameInFlightRef.current = false;
          intentionalStopRef.current = true;
          if (msg.saved) setLiveSaved(msg.summary);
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
      setLiveError(err instanceof Error ? err.message : "Camera unavailable.");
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
      const res = await uploadVideoWithProgress<SuryaSessionSummary>(
        `/api/analyze/surya/upload?hold_seconds=${encodeURIComponent(String(holdSeconds))}`,
        selectedFile,
        setUploadPct
      );
      setUploadResult(res);
      setCompletedRounds(res.completed_rounds);
      setExpectedStep(res.final_expected_step);
    } catch (err) {
      setUploadError(err instanceof ApiError ? err.message : "Video analysis failed.");
    } finally {
      setUploading(false);
    }
  };

  const activePose = poses.find((p) => p.step === expectedStep) || null;
  const nextPose = poses.find((p) => p.step === (expectedStep % 12) + 1) || null;

  return (
    <div className="space-y-6 animate-fade-in-up">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-amber-500/12 ring-1 ring-amber-400/30 shadow-[0_0_20px_-8px_rgba(251,191,36,0.5)]">
            <Sun className="h-5 w-5 text-amber-300" />
          </div>
          <div>
            <h1 className="font-display text-2xl font-bold tracking-tight text-white">
              Surya Namaskar (12-Pose Flow)
            </h1>
            <p className="text-sm text-slate-400">
              Ordered sequence tracker using geometric 3D joint-angle &amp; body-orientation verification.
            </p>
          </div>
        </div>

        <div className="min-w-[180px]">
          <label className="label-dark" htmlFor="hold-sec">
            Hold Duration (sec)
          </label>
          <input
            id="hold-sec"
            type="number"
            min={0.2}
            max={3.0}
            step={0.1}
            value={holdSeconds}
            disabled={liveActive || uploading}
            onChange={(e) => setHoldSeconds(Number(e.target.value) || 0.6)}
            className="input-dark py-2.5 font-mono"
          />
        </div>
      </div>

      <RuleVerifierNote label="Phase 8 notice" text={SURYA_DISCLAIMER} />

      {/* Spatial 12-Pose Sequence Strip */}
      <div className="glass-card rounded-3xl p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-slate-400">
            12-Pose Ordered Sequence Tracker
          </p>
          <span className="inline-flex items-center gap-2 rounded-full border border-amber-400/30 bg-amber-500/10 px-3.5 py-1 font-mono text-xs font-bold text-amber-200 tabular-nums">
            <Sun className="h-3.5 w-3.5 text-amber-400" />
            Rounds: {completedRounds}
          </span>
        </div>

        <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6">
          {poses.map((p) => {
            const done = p.step <= completedStepsInRound;
            const current = p.step === expectedStep;
            return (
              <div
                key={p.step}
                className={`relative rounded-xl border p-3 text-left transition duration-200 ${
                  current
                    ? "border-teal-400/60 bg-teal-500/12 ring-2 ring-teal-400/25 shadow-[0_0_24px_-8px_rgba(45,212,191,0.55)]"
                    : done
                    ? "border-emerald-400/40 bg-emerald-500/10 shadow-[0_0_18px_-10px_rgba(52,211,153,0.65)]"
                    : "border-white/[0.06] bg-surface-950/60 opacity-65 hover:opacity-90"
                }`}
              >
                <div className="flex items-center justify-between">
                  <span
                    className={`font-mono text-[10px] font-bold ${
                      current ? "text-teal-300" : done ? "text-emerald-300" : "text-slate-500"
                    }`}
                  >
                    #{p.step}
                  </span>
                  {done && <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400 drop-shadow-[0_0_6px_rgba(52,211,153,0.75)]" />}
                  {current && !done && (
                    <span className="h-2 w-2 rounded-full bg-teal-300 animate-ping" />
                  )}
                </div>
                <p className={`mt-1.5 truncate text-xs font-semibold ${current || done ? "text-white" : "text-slate-300"}`}>
                  {p.sanskrit_name}
                </p>
                <p className="truncate text-[10px] text-slate-400">{p.english_name}</p>
              </div>
            );
          })}
        </div>
      </div>

      {/* Mode Tabs */}
      <div className="inline-flex rounded-xl border border-white/[0.09] bg-surface-900/85 p-1 backdrop-blur-md">
        <button
          onClick={() => setTab("live")}
          className={`flex items-center gap-2 rounded-lg px-4 py-2 text-xs font-semibold transition duration-200 ${
            tab === "live"
              ? "bg-surface-800 text-amber-200 ring-1 ring-amber-400/35 shadow-[0_0_16px_-6px_rgba(251,191,36,0.45)]"
              : "text-slate-400 hover:text-white"
          }`}
        >
          <Camera className="h-4 w-4" />
          Live Webcam
        </button>
        <button
          onClick={() => {
            if (liveActive) stopLive(true);
            setTab("upload");
          }}
          className={`flex items-center gap-2 rounded-lg px-4 py-2 text-xs font-semibold transition duration-200 ${
            tab === "upload"
              ? "bg-surface-800 text-amber-200 ring-1 ring-amber-400/35 shadow-[0_0_16px_-6px_rgba(251,191,36,0.45)]"
              : "text-slate-400 hover:text-white"
          }`}
        >
          <UploadCloud className="h-4 w-4" />
          Video Upload
        </button>
      </div>

      {tab === "live" ? (
        <div className="space-y-4">
          <div className="glass-card rounded-3xl p-5 sm:p-6 space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2.5">
                {!liveActive ? (
                  <button onClick={startLive} className="btn-primary">
                    <Camera className="h-4 w-4" />
                    Start Flow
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
                    <button onClick={() => stopLive(true)} className="btn-danger">
                      <CameraOff className="h-4 w-4" />
                      Stop &amp; Save
                    </button>
                  </>
                )}
                <button onClick={resetSequence} className="btn-secondary">
                  <RotateCcw className="h-4 w-4" />
                  Retry
                </button>
                <button onClick={() => setVoiceOn((v) => !v)} className="btn-secondary">
                  {voiceOn ? (
                    <Volume2 className="h-4 w-4 text-amber-400" />
                  ) : (
                    <VolumeX className="h-4 w-4 text-slate-500" />
                  )}
                  Voice: {voiceOn ? "On" : "Off"}
                </button>
              </div>
              <span className="rounded-full border border-white/10 bg-surface-950/80 px-3 py-1 text-xs text-slate-400">
                Match confidence:{" "}
                <strong className="font-mono text-amber-300 tabular-nums">
                  {Math.round(expectedConf * 100)}%
                </strong>
              </span>
            </div>

            {/* Active Pose & Next Cue Panel */}
            {activePose && (
              <div className="grid gap-3 md:grid-cols-3">
                <div className="md:col-span-2 rounded-2xl border border-white/[0.08] bg-surface-950/75 p-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <p className="text-[10px] font-semibold uppercase tracking-[0.14em] text-amber-300">
                        Current Target &middot; Pose {activePose.step} of 12
                      </p>
                      <p className="mt-0.5 font-display text-lg font-bold text-white">
                        {activePose.sanskrit_name}{" "}
                        <span className="text-sm font-normal text-slate-400">
                          ({activePose.english_name})
                        </span>
                      </p>
                    </div>
                    <span className="font-mono text-sm font-bold text-teal-300 tabular-nums">
                      {Math.round(holdProgress * 100)}%
                    </span>
                  </div>
                  <div className="mt-3 h-2.5 overflow-hidden rounded-full bg-white/[0.07]">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-amber-400 via-teal-400 to-emerald-400 shadow-[0_0_14px_rgba(45,212,191,0.55)] transition-all duration-150"
                      style={{ width: `${Math.round(holdProgress * 100)}%` }}
                    />
                  </div>
                  <p className="mt-2 text-xs text-slate-400">{activePose.cue_hint}</p>
                </div>

                {nextPose && (
                  <div className="rounded-2xl border border-white/[0.07] bg-surface-950/60 p-4 flex flex-col justify-center">
                    <p className="text-[10px] font-semibold uppercase tracking-[0.14em] text-slate-500">
                      Up Next &middot; Pose #{nextPose.step}
                    </p>
                    <p className="mt-1 font-display text-sm font-bold text-slate-100">
                      {nextPose.sanskrit_name}
                    </p>
                    <p className="text-xs text-slate-400">{nextPose.english_name}</p>
                  </div>
                )}
              </div>
            )}

            {outOfOrder && (
              <div className="flex items-center gap-2 rounded-xl border border-rose-500/35 bg-rose-500/10 px-4 py-2.5 text-xs font-medium text-rose-200">
                <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
                {outOfOrder}
              </div>
            )}

            {liveError && (
              <div className="rounded-xl border border-rose-500/35 bg-rose-500/10 px-4 py-2.5 text-xs text-rose-200">
                {liveError}
              </div>
            )}

            <LiveHudViewport
              active={liveActive}
              accent="amber"
              badgeLeft={
                <span className="inline-flex items-center gap-2 rounded-full border border-amber-400/35 bg-surface-950/80 px-3 py-1 text-xs font-semibold text-amber-200 backdrop-blur-md">
                  <span className="h-2 w-2 rounded-full bg-amber-400 animate-pulse" />
                  Pose #{expectedStep}
                </span>
              }
              badgeRight={
                <span className="rounded-full border border-white/15 bg-surface-950/80 px-3 py-1 font-mono text-xs font-bold text-white backdrop-blur-md tabular-nums">
                  CONF {Math.round(expectedConf * 100)}%
                </span>
              }
              cue={cues[0] ?? null}
              emptyState={
                <>
                  <div className="flex h-14 w-14 items-center justify-center rounded-2xl bg-amber-500/10 ring-1 ring-amber-400/25">
                    <Sun className="h-7 w-7 text-amber-300" />
                  </div>
                  <p className="mt-3 font-display text-sm font-semibold text-white">
                    Side-Profile Camera Ready
                  </p>
                  <p className="mt-1 max-w-sm text-xs text-slate-400">
                    Place camera sideways to your mat with full head-to-foot clearance.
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

          {liveSaved && (
            <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-4 py-3 text-xs text-emerald-200">
              Saved Surya Namaskar session #{liveSaved.session_id} — {liveSaved.completed_rounds}{" "}
              round(s), {liveSaved.verified_pose_steps} verified pose step(s).
            </div>
          )}
        </div>
      ) : (
        <div className="space-y-4">
          <div className="glass-card group flex flex-col items-center justify-center rounded-3xl border-2 border-dashed border-white/15 p-12 text-center transition duration-200 hover:border-amber-400/45">
            <div className="flex h-14 w-14 items-center justify-center rounded-2xl bg-amber-500/12 ring-1 ring-amber-400/25 transition group-hover:scale-105">
              <UploadCloud className="h-7 w-7 text-amber-300" />
            </div>
            <p className="mt-4 font-display text-base font-bold text-white">
              {selectedFile ? selectedFile.name : "Upload a side-profile Surya Namaskar video"}
            </p>
            <p className="mt-1.5 text-xs text-slate-400">
              MP4/AVI/MOV/MKV/WEBM (max 100 MB). Temp file deleted immediately after analysis.
            </p>
            <div className="mt-6 flex flex-wrap gap-3">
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
                {uploading ? `Analyzing (${uploadPct}%)` : "Analyze Sequence"}
              </button>
            </div>
            {uploading && (
              <div className="mt-5 w-full max-w-md h-2 overflow-hidden rounded-full bg-white/[0.08]">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-amber-400 to-teal-400 transition-all"
                  style={{ width: `${uploadPct}%` }}
                />
              </div>
            )}
          </div>

          {uploadError && (
            <div className="rounded-xl border border-rose-500/35 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
              {uploadError}
            </div>
          )}

          {uploadResult && (
            <div className="glass-card rounded-2xl p-6 space-y-5">
              <div className="grid gap-4 sm:grid-cols-4">
                {[
                  ["Rounds Completed", uploadResult.completed_rounds, "text-amber-300"],
                  ["Verified Steps", uploadResult.verified_pose_steps, "text-white"],
                  [
                    "Frames Detected",
                    `${uploadResult.frames_detected}/${uploadResult.frames_seen}`,
                    "text-white",
                  ],
                  ["Capture FPS", uploadResult.capture_fps, "text-white"],
                ].map(([lbl, val, cls]) => (
                  <div
                    key={String(lbl)}
                    className="rounded-xl border border-white/[0.06] bg-surface-950/60 p-3.5"
                  >
                    <p className="text-[10px] font-semibold uppercase tracking-[0.12em] text-slate-500">
                      {lbl}
                    </p>
                    <p className={`mt-1 font-mono text-2xl font-bold tabular-nums ${cls}`}>{val}</p>
                  </div>
                ))}
              </div>
              {uploadResult.verified_steps.length > 0 && (
                <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
                  {uploadResult.verified_steps.map((st) => (
                    <div
                      key={st.sequence_index}
                      className="rounded-xl border border-emerald-400/30 bg-emerald-500/10 p-3.5 text-xs"
                    >
                      <p className="font-bold text-white">
                        R{st.round_number} &middot; Pose #{st.pose_step}: {st.sanskrit_name}
                      </p>
                      <p className="text-slate-300">{st.english_name}</p>
                      <p className="mt-1.5 font-mono text-[11px] text-emerald-300 tabular-nums">
                        conf=
                        {st.avg_confidence !== undefined
                          ? `${Math.round(st.avg_confidence * 100)}%`
                          : "—"}
                      </p>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
