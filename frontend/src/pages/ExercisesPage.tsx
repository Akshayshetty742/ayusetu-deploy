import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowUpRight,
  Camera,
  CameraOff,
  CheckCircle2,
  Flame,
  Loader2,
  Pause,
  Play,
  RotateCcw,
  Sun,
  Timer,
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
import { TiltCard3D } from "../components/TiltCard3D";
import type {
  PageKey,
  RuleExerciseInfo,
  RuleExerciseKey,
  RuleExerciseRep,
  RuleExerciseSummary,
} from "../types";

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

const EXERCISE_DISCLAIMER =
  "Geometric rule-based analyzers — not clinically validated or ML-trained. Does not reuse squat ML models.";

const DEFAULT_EXERCISES: RuleExerciseInfo[] = [
  {
    exercise_key: "pushups",
    display_name: "Push-Ups",
    camera_tip: "Side view for Push-Up — show shoulder, elbow, wrist, hip, and ankle line.",
    primary_metric: "Elbow Angle",
    is_hold_exercise: false,
    verifier_type: "geometric_rule_based_not_ml",
  },
  {
    exercise_key: "bicep_curls",
    display_name: "Bicep Curls",
    camera_tip: "Front view for Bicep Curl — keep shoulders, elbows, wrists, and hips visible.",
    primary_metric: "Elbow Angle",
    is_hold_exercise: false,
    verifier_type: "geometric_rule_based_not_ml",
  },
  {
    exercise_key: "lunges",
    display_name: "Lunges",
    camera_tip: "Side view for Lunge — show front/back knees and upright torso.",
    primary_metric: "Front Knee Angle",
    is_hold_exercise: false,
    verifier_type: "geometric_rule_based_not_ml",
  },
  {
    exercise_key: "plank",
    display_name: "Plank",
    camera_tip: "Side view for Plank — keep shoulder, hip, and ankle near horizontal.",
    primary_metric: "Body Line Angle",
    is_hold_exercise: true,
    verifier_type: "geometric_rule_based_not_ml",
  },
  {
    exercise_key: "jumping_jacks",
    display_name: "Jumping Jacks",
    camera_tip: "Front view for Jumping Jack — keep full body from head to ankles visible.",
    primary_metric: "Arm Abduction",
    is_hold_exercise: false,
    verifier_type: "geometric_rule_based_not_ml",
  },
];

const CAMERA_BADGE: Record<RuleExerciseKey, string> = {
  pushups: "Side view",
  bicep_curls: "Front view",
  lunges: "Side view",
  plank: "Side view · Hold",
  jumping_jacks: "Front view",
};

function formatHoldSeconds(sec: number): string {
  if (sec >= 60) {
    const m = Math.floor(sec / 60);
    const s = sec - m * 60;
    return `${m}:${s < 10 ? "0" : ""}${s.toFixed(1)}s`;
  }
  return `${sec.toFixed(1)}s`;
}

function buildExerciseWsUrl(exerciseKey: RuleExerciseKey): string {
  return buildWebSocketUrl(
    `/api/analyze/exercise/${encodeURIComponent(exerciseKey)}/live`
  );
}

interface ExercisesPageProps {
  defaultVoice?: boolean;
  onNavigate?: (page: PageKey) => void;
}

export function ExercisesPage({ defaultVoice = true, onNavigate }: ExercisesPageProps) {
  const [exercises, setExercises] = useState<RuleExerciseInfo[]>(DEFAULT_EXERCISES);
  const [selectedExercise, setSelectedExercise] = useState<RuleExerciseKey>("pushups");
  const [tab, setTab] = useState<"live" | "upload">("live");
  const [voiceOn, setVoiceOn] = useState(defaultVoice);

  // Live state
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const timerRef = useRef<number | null>(null);
  const startTsRef = useRef<number>(0);
  const lastSpokenRef = useRef<string>("");
  const lastPhaseRef = useRef<string>("READY");
  const frameInFlightRef = useRef<boolean>(false);
  const intentionalStopRef = useRef<boolean>(false);
  const pausedRef = useRef<boolean>(false);
  const pausedAccumRef = useRef<number>(0);
  const pauseStartRef = useRef<number>(0);

  const [liveActive, setLiveActive] = useState(false);
  const [paused, setPaused] = useState(false);
  const [phase, setPhase] = useState("READY");
  const [repCount, setRepCount] = useState(0);
  const [holdSeconds, setHoldSeconds] = useState(0);
  const [primaryAngle, setPrimaryAngle] = useState<number | null>(null);
  const [secondaryLabel, setSecondaryLabel] = useState<string>("");
  const [cues, setCues] = useState<string[]>([]);
  const [liveReps, setLiveReps] = useState<RuleExerciseRep[]>([]);
  const [liveError, setLiveError] = useState<string | null>(null);
  const [liveSaved, setLiveSaved] = useState<RuleExerciseSummary | null>(null);

  // Upload state
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadPct, setUploadPct] = useState(0);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploadResult, setUploadResult] = useState<RuleExerciseSummary | null>(null);

  const isPlank = selectedExercise === "plank";

  useEffect(() => {
    apiRequest<{ exercises: RuleExerciseInfo[] }>("/api/analyze/exercise/list")
      .then((d) => {
        if (d.exercises?.length) setExercises(d.exercises);
      })
      .catch(() => setExercises(DEFAULT_EXERCISES));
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

  const switchExercise = (key: RuleExerciseKey) => {
    if (key === selectedExercise) return;
    if (liveActive) stopLive(true);
    setSelectedExercise(key);
    setPhase("READY");
    setRepCount(0);
    setHoldSeconds(0);
    setPrimaryAngle(null);
    setSecondaryLabel("");
    setCues([]);
    setLiveReps([]);
    setLiveError(null);
    setLiveSaved(null);
    setSelectedFile(null);
    setUploadResult(null);
    setUploadError(null);
    lastSpokenRef.current = "";
    lastPhaseRef.current = "READY";
  };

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
    drawHighlightedSkeleton(canvas, video, landmarks, POSE_EDGES, activeCues, "#14b8a6", "#5eead4");
  };

  const resetCounter = () => {
    setPhase("READY");
    setRepCount(0);
    setHoldSeconds(0);
    setPrimaryAngle(null);
    setSecondaryLabel("");
    setCues([]);
    setLiveReps([]);
    setLiveSaved(null);
    lastSpokenRef.current = "";
    lastPhaseRef.current = "READY";
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: "reset", fps: 10 }));
    }
  };

  const startLive = async () => {
    setLiveError(null);
    setLiveSaved(null);
    setRepCount(0);
    setHoldSeconds(0);
    setLiveReps([]);
    setCues([]);
    setSecondaryLabel("");
    lastSpokenRef.current = "";
    lastPhaseRef.current = "READY";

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

      const ws = new WebSocket(buildExerciseWsUrl(selectedExercise));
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
              data: offscreen.toDataURL("image/jpeg", 0.72),
              timestamp_s: (performance.now() - startTsRef.current - pausedAccumRef.current) / 1000,
            })
          );
        }, 100);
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
          const nextPhase = msg.phase || "READY";
          setPhase(nextPhase);
          setRepCount(msg.rep_count ?? 0);
          if (typeof m.hold_seconds === "number") {
            setHoldSeconds(m.hold_seconds);
          }
          setPrimaryAngle(typeof msg.primary_angle === "number" ? msg.primary_angle : null);
          setCues(msg.cues || []);

          if (selectedExercise === "lunges" && typeof m.torso_lean === "number") {
            setSecondaryLabel(`Torso Lean: ${m.torso_lean}°`);
          } else if (
            (selectedExercise === "pushups" || selectedExercise === "plank") &&
            typeof m.body_line_angle === "number"
          ) {
            setSecondaryLabel(`Body Line: ${m.body_line_angle}°`);
          } else if (
            selectedExercise === "bicep_curls" &&
            typeof m.shoulder_swing_angle === "number"
          ) {
            setSecondaryLabel(`Elbow Drift: ${m.shoulder_swing_angle}°`);
          } else if (
            selectedExercise === "jumping_jacks" &&
            typeof m.ankle_spread_ratio === "number"
          ) {
            setSecondaryLabel(
              `Spread: ${m.ankle_spread_ratio.toFixed(2)}x · Hands ${m.hands_up ? "Up" : "Down"}`
            );
          } else {
            setSecondaryLabel("");
          }

          drawOverlay(msg.landmarks, msg.cues || []);

          if (selectedExercise === "plank") {
            if (nextPhase !== lastPhaseRef.current) {
              if (nextPhase === "HOLDING") speak("Hold plank steady");
              else if (nextPhase === "PAUSED" && msg.cues?.[0]) speak(msg.cues[0]);
              lastPhaseRef.current = nextPhase;
            }
          } else if (msg.completed_rep) {
            const rep = msg.completed_rep as RuleExerciseRep;
            setLiveReps((prev) => [rep, ...prev]);
            speak(`Rep ${rep.rep_number}, ${rep.depth_quality}`);
          }
          if (selectedExercise === "plank" && msg.completed_rep) {
            setLiveReps((prev) => [msg.completed_rep as RuleExerciseRep, ...prev]);
          }
        } else if (msg.type === "session_complete") {
          frameInFlightRef.current = false;
          intentionalStopRef.current = true;
          if (msg.saved) setLiveSaved(msg.summary);
          ws.close();
        } else if (msg.type === "error") {
          frameInFlightRef.current = false;
          setLiveError(msg.detail || "Stream processing error.");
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
      const res = await uploadVideoWithProgress<RuleExerciseSummary>(
        `/api/analyze/exercise/${encodeURIComponent(selectedExercise)}/upload`,
        selectedFile,
        setUploadPct
      );
      setUploadResult(res);
    } catch (err) {
      setUploadError(err instanceof ApiError ? err.message : "Video analysis failed.");
    } finally {
      setUploading(false);
    }
  };

  const activeInfo =
    exercises.find((e) => e.exercise_key === selectedExercise) || DEFAULT_EXERCISES[0];

  const renderRepCards = (reps: RuleExerciseRep[]) => (
    <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
      {reps.map((r) => {
        const isGoodDepth =
          r.depth_quality === "Deep" ||
          r.depth_quality === "Target Depth" ||
          r.depth_quality === "Full Depth" ||
          r.depth_quality === "Full Curl" ||
          r.depth_quality === "Full Jack" ||
          r.depth_quality === "Valid Hold";
        return (
          <TiltCard3D
            key={r.rep_number}
            accent={isGoodDepth ? "emerald" : "amber"}
            maxTilt={4.5}
            className="p-4"
          >
            <div className="space-y-3 text-xs">
              <div className="flex items-center justify-between">
                <span className="flex items-center gap-2 font-display text-sm font-bold text-white">
                  <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-teal-500/15 font-mono text-xs font-bold text-teal-300 ring-1 ring-teal-400/25">
                    #{r.rep_number}
                  </span>
                  {isPlank ? `Hold ${r.rep_number}` : `Rep ${r.rep_number}`}
                </span>
                <span
                  className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[10px] font-semibold ${
                    isGoodDepth
                      ? "border-emerald-400/35 bg-emerald-500/10 text-emerald-300"
                      : "border-amber-400/35 bg-amber-500/10 text-amber-300"
                  }`}
                >
                  {isGoodDepth && <CheckCircle2 className="h-3 w-3" />}
                  {r.depth_quality}
                </span>
              </div>

              <div className="grid grid-cols-2 gap-2">
                <div className="rounded-xl border border-white/[0.06] bg-surface-950/70 p-2.5">
                  <p className="text-[10px] uppercase tracking-wider text-slate-500">
                    {activeInfo.primary_metric}
                  </p>
                  <p className="mt-0.5 font-mono text-base font-bold text-teal-300 tabular-nums">
                    {r.min_primary_angle}°
                  </p>
                </div>
                <div className="rounded-xl border border-white/[0.06] bg-surface-950/70 p-2.5">
                  <p className="text-[10px] uppercase tracking-wider text-slate-500">
                    {isPlank ? "Hold Time" : "Duration"}
                  </p>
                  <p className="mt-0.5 font-mono text-base font-bold text-white tabular-nums">
                    {formatHoldSeconds(r.duration_seconds)}
                  </p>
                </div>

                {selectedExercise === "lunges" && r.extra?.max_torso_incline !== undefined && (
                  <div className="rounded-xl border border-white/[0.06] bg-surface-950/60 p-2">
                    <p className="text-[10px] text-slate-500">Max Torso Lean</p>
                    <p className="font-mono font-semibold text-slate-200 tabular-nums">
                      {r.extra.max_torso_incline}°
                    </p>
                  </div>
                )}
                {selectedExercise === "lunges" && r.extra?.front_side && (
                  <div className="rounded-xl border border-white/[0.06] bg-surface-950/60 p-2">
                    <p className="text-[10px] text-slate-500">Lead Side</p>
                    <p className="font-semibold text-slate-200">{r.extra.front_side}</p>
                  </div>
                )}

                {(selectedExercise === "pushups" || selectedExercise === "plank") &&
                  r.extra?.min_body_line_angle !== undefined && (
                    <div className="rounded-xl border border-white/[0.06] bg-surface-950/60 p-2">
                      <p className="text-[10px] text-slate-500">Min Body Line</p>
                      <p className="font-mono font-semibold text-slate-200 tabular-nums">
                        {r.extra.min_body_line_angle}°
                      </p>
                    </div>
                  )}
                {(selectedExercise === "pushups" ||
                  selectedExercise === "plank" ||
                  selectedExercise === "bicep_curls") &&
                  r.extra?.active_side && (
                    <div className="rounded-xl border border-white/[0.06] bg-surface-950/60 p-2">
                      <p className="text-[10px] text-slate-500">Tracked Side</p>
                      <p className="font-semibold text-slate-200">{r.extra.active_side}</p>
                    </div>
                  )}

                {selectedExercise === "bicep_curls" && r.extra?.max_shoulder_swing !== undefined && (
                  <div className="rounded-xl border border-white/[0.06] bg-surface-950/60 p-2">
                    <p className="text-[10px] text-slate-500">Max Elbow Drift</p>
                    <p className="font-mono font-semibold text-slate-200 tabular-nums">
                      {r.extra.max_shoulder_swing}°
                    </p>
                  </div>
                )}

                {selectedExercise === "jumping_jacks" &&
                  r.extra?.peak_spread_ratio !== undefined && (
                    <div className="col-span-2 rounded-xl border border-white/[0.06] bg-surface-950/60 p-2">
                      <p className="text-[10px] text-slate-500">Peak Ankle Spread Ratio</p>
                      <p className="font-mono font-semibold text-slate-200 tabular-nums">
                        {r.extra.peak_spread_ratio}x shoulder width
                      </p>
                    </div>
                  )}
              </div>

              {r.warnings.length > 0 && (
                <div className="space-y-1 border-t border-white/[0.07] pt-2">
                  {r.warnings.map((w, idx) => (
                    <p key={idx} className="flex items-start gap-1.5 text-[11px] text-amber-300">
                      <AlertTriangle className="mt-0.5 h-3 w-3 shrink-0" />
                      <span>{w}</span>
                    </p>
                  ))}
                </div>
              )}
            </div>
          </TiltCard3D>
        );
      })}
    </div>
  );

  return (
    <div className="space-y-6 animate-fade-in-up">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-teal-500/12 ring-1 ring-teal-400/25">
            <Flame className="h-5 w-5 text-teal-300" />
          </div>
          <div>
            <h1 className="font-display text-2xl font-bold tracking-tight text-white">
              Exercise Studio
            </h1>
            <p className="text-sm text-slate-400">
              Choose any of the 7 supported exercises with real-time MediaPipe pose guidance.
            </p>
          </div>
        </div>
      </div>

      {/* Unified 7-Exercise Selector Grid */}
      <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-4 xl:grid-cols-7">
        {onNavigate && (
          <>
            <button
              onClick={() => {
                if (liveActive) stopLive(true);
                onNavigate("analyze");
              }}
              className="group rounded-2xl border border-white/[0.08] bg-surface-900/75 p-3 text-left transition hover:border-teal-400/35 hover:bg-surface-850"
            >
              <div className="flex items-center justify-between">
                <Activity className="h-4 w-4 text-cyan-300" />
                <ArrowUpRight className="h-3.5 w-3.5 text-slate-500 group-hover:text-teal-300" />
              </div>
              <p className="mt-2 font-display text-xs font-bold text-white">Squats</p>
              <p className="mt-0.5 text-[10px] text-slate-400">Front view · ML + FSM</p>
            </button>

            <button
              onClick={() => {
                if (liveActive) stopLive(true);
                onNavigate("surya");
              }}
              className="group rounded-2xl border border-white/[0.08] bg-surface-900/75 p-3 text-left transition hover:border-amber-400/35 hover:bg-surface-850"
            >
              <div className="flex items-center justify-between">
                <Sun className="h-4 w-4 text-amber-300" />
                <ArrowUpRight className="h-3.5 w-3.5 text-slate-500 group-hover:text-amber-300" />
              </div>
              <p className="mt-2 font-display text-xs font-bold text-white">Surya Namaskar</p>
              <p className="mt-0.5 text-[10px] text-slate-400">Side view · 12 poses</p>
            </button>
          </>
        )}

        {exercises.map((ex) => {
          const active = selectedExercise === ex.exercise_key;
          const badge = CAMERA_BADGE[ex.exercise_key] || (ex.is_hold_exercise ? "Hold" : "Reps");
          return (
            <button
              key={ex.exercise_key}
              onClick={() => switchExercise(ex.exercise_key)}
              className={`rounded-2xl border p-3 text-left transition duration-200 ${
                active
                  ? "border-teal-400/45 bg-teal-500/15 ring-1 ring-teal-400/30 shadow-[0_0_20px_-8px_rgba(45,212,191,0.55)]"
                  : "border-white/[0.08] bg-surface-900/75 hover:border-white/20 hover:bg-surface-850"
              }`}
            >
              <div className="flex items-center justify-between">
                {ex.is_hold_exercise ? (
                  <Timer className={`h-4 w-4 ${active ? "text-teal-200" : "text-slate-400"}`} />
                ) : (
                  <Flame className={`h-4 w-4 ${active ? "text-teal-200" : "text-slate-400"}`} />
                )}
                <span
                  className={`rounded-full px-1.5 py-0.5 text-[9px] font-semibold ${
                    active ? "bg-teal-400/20 text-teal-100" : "bg-white/[0.05] text-slate-400"
                  }`}
                >
                  {ex.is_hold_exercise ? "TIMER" : "REPS"}
                </span>
              </div>
              <p className="mt-2 font-display text-xs font-bold text-white">{ex.display_name}</p>
              <p className="mt-0.5 text-[10px] text-slate-400">{badge}</p>
            </button>
          );
        })}
      </div>

      {/* Camera-angle guidance banner */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-teal-400/20 bg-teal-500/[0.06] px-4 py-2.5 text-xs text-teal-100">
        <span className="font-medium">
          <span className="mr-1.5 rounded bg-teal-400/20 px-1.5 py-0.5 font-mono text-[10px] font-bold uppercase text-teal-200">
            Camera Tip
          </span>
          {activeInfo.camera_tip}
        </span>
        <span className="text-[11px] text-slate-400">
          Side view: Push-Up / Lunge / Plank &middot; Front view: Bicep Curl / Jumping Jack
        </span>
      </div>

      <RuleVerifierNote label="Rule-based verifier" text={EXERCISE_DISCLAIMER} />

      {/* Mode Tabs */}
      <div className="inline-flex rounded-xl border border-white/[0.09] bg-surface-900/85 p-1 backdrop-blur-md">
        <button
          onClick={() => setTab("live")}
          className={`flex items-center gap-2 rounded-lg px-4 py-2 text-xs font-semibold transition duration-200 ${
            tab === "live"
              ? "bg-surface-800 text-emerald-200 ring-1 ring-emerald-400/30 shadow-[0_0_16px_-6px_rgba(52,211,153,0.45)]"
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
              ? "bg-surface-800 text-emerald-200 ring-1 ring-emerald-400/30 shadow-[0_0_16px_-6px_rgba(52,211,153,0.45)]"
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
                    Start {activeInfo.display_name}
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
                <button onClick={resetCounter} className="btn-secondary">
                  <RotateCcw className="h-4 w-4" />
                  Retry
                </button>
                <button onClick={() => setVoiceOn((v) => !v)} className="btn-secondary">
                  {voiceOn ? (
                    <Volume2 className="h-4 w-4 text-teal-400" />
                  ) : (
                    <VolumeX className="h-4 w-4 text-slate-500" />
                  )}
                  Voice: {voiceOn ? "On" : "Off"}
                </button>
              </div>
              <div className="flex flex-wrap items-center gap-2.5 text-xs">
                {secondaryLabel && (
                  <span className="rounded-full border border-white/10 bg-surface-950/80 px-3 py-1 font-mono text-slate-300 tabular-nums">
                    {secondaryLabel}
                  </span>
                )}
              </div>
            </div>

            {liveError && (
              <div className="rounded-xl border border-rose-500/35 bg-rose-500/10 px-4 py-2.5 text-xs text-rose-200">
                {liveError}
              </div>
            )}

            <LiveHudViewport
              active={liveActive}
              accent="teal"
              badgeLeft={
                <span className="inline-flex items-center gap-2 rounded-full border border-teal-400/35 bg-surface-950/80 px-3 py-1 text-xs font-semibold text-teal-200 backdrop-blur-md">
                  <span
                    className={`h-2 w-2 rounded-full ${
                      isPlank && phase === "PAUSED"
                        ? "bg-amber-400"
                        : "bg-teal-400 animate-pulse"
                    }`}
                  />
                  {phase}
                </span>
              }
              badgeRight={
                <div className="flex items-center gap-2">
                  <span className="rounded-full border border-white/15 bg-surface-950/80 px-3 py-1 font-mono text-xs font-bold text-white backdrop-blur-md tabular-nums">
                    {isPlank ? `HOLD ${formatHoldSeconds(holdSeconds)}` : `REPS ${repCount}`}
                  </span>
                  {primaryAngle !== null && (
                    <span className="rounded-full border border-cyan-400/30 bg-surface-950/80 px-3 py-1 font-mono text-xs font-bold text-cyan-200 backdrop-blur-md tabular-nums">
                      {primaryAngle}°
                    </span>
                  )}
                </div>
              }
              cue={cues[0] ?? null}
              emptyState={
                <>
                  <div className="flex h-14 w-14 items-center justify-center rounded-2xl bg-teal-500/10 ring-1 ring-teal-400/25">
                    {isPlank ? (
                      <Timer className="h-7 w-7 text-teal-300" />
                    ) : (
                      <Flame className="h-7 w-7 text-teal-300" />
                    )}
                  </div>
                  <p className="mt-3 font-display text-sm font-semibold text-white">
                    {activeInfo.display_name} &mdash; Camera Guidance
                  </p>
                  <p className="mt-1 max-w-md text-xs text-slate-400">{activeInfo.camera_tip}</p>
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
              Saved {liveSaved.exercise_name.replace(/_/g, " ")} session #{liveSaved.session_id} —{" "}
              {liveSaved.is_hold_exercise
                ? `${formatHoldSeconds(liveSaved.hold_seconds ?? liveSaved.duration_seconds)} valid hold across ${liveSaved.total_reps} segment(s).`
                : `${liveSaved.total_reps} rep(s), ${liveSaved.valid_reps} target-form rep(s).`}
            </div>
          )}

          {liveReps.length > 0 && (
            <div className="space-y-3">
              <p className="font-display text-sm font-bold text-white">
                {isPlank ? "Completed Hold Segments (Live)" : "Completed Reps (Live)"}
              </p>
              {renderRepCards(liveReps)}
            </div>
          )}
        </div>
      ) : (
        <div className="space-y-4">
          <div className="glass-card group flex flex-col items-center justify-center rounded-3xl border-2 border-dashed border-white/15 p-12 text-center transition duration-200 hover:border-teal-400/45">
            <div className="flex h-14 w-14 items-center justify-center rounded-2xl bg-teal-500/12 ring-1 ring-teal-400/25 transition group-hover:scale-105">
              <UploadCloud className="h-7 w-7 text-teal-300" />
            </div>
            <p className="mt-4 font-display text-base font-bold text-white">
              {selectedFile
                ? selectedFile.name
                : `Upload a ${activeInfo.display_name.toLowerCase()} video`}
            </p>
            <p className="mt-1.5 max-w-md text-xs text-slate-400">
              {activeInfo.camera_tip} MP4/AVI/MOV/MKV/WEBM (max 100 MB). Temp file deleted
              immediately after analysis.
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
                {uploading ? `Analyzing (${uploadPct}%)` : `Analyze ${activeInfo.display_name}`}
              </button>
            </div>
            {uploading && (
              <div className="mt-5 w-full max-w-md h-2 overflow-hidden rounded-full bg-white/[0.08]">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-teal-400 to-emerald-400 transition-all"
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
                {(uploadResult.is_hold_exercise
                  ? [
                      [
                        "Valid Hold Time",
                        formatHoldSeconds(uploadResult.hold_seconds ?? uploadResult.duration_seconds),
                        "text-teal-300",
                      ],
                      [
                        "Longest Segment",
                        formatHoldSeconds(uploadResult.longest_hold_seconds ?? uploadResult.duration_seconds),
                        "text-white",
                      ],
                      [
                        "Frames Detected",
                        `${uploadResult.frames_detected}/${uploadResult.frames_seen}`,
                        "text-white",
                      ],
                      ["Capture FPS", uploadResult.capture_fps, "text-white"],
                    ]
                  : [
                      ["Total Reps", uploadResult.total_reps, "text-teal-300"],
                      ["Target Form Reps", uploadResult.valid_reps, "text-white"],
                      [
                        "Frames Detected",
                        `${uploadResult.frames_detected}/${uploadResult.frames_seen}`,
                        "text-white",
                      ],
                      ["Capture FPS", uploadResult.capture_fps, "text-white"],
                    ]
                ).map(([lbl, val, cls]) => (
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
              {uploadResult.reps && uploadResult.reps.length > 0 ? (
                renderRepCards(uploadResult.reps)
              ) : (
                <p className="text-xs text-slate-400">
                  {uploadResult.is_hold_exercise
                    ? "No sustained horizontal plank hold segments (≥1s) were detected in the video."
                    : "No complete repetitions were detected in the uploaded video."}
                </p>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
