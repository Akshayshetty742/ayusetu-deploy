import { useCallback, useEffect, useState } from "react";
import { ArrowLeft, Check, History, Loader2, Save, Search, Trash2 } from "lucide-react";
import { apiRequest } from "../api";
import { RepCard } from "../components/RepCard";
import { ResearchDisclaimerBadge } from "../components/ResearchBadge";
import type { AnalyzedRep, SessionSummary } from "../types";

export function HistoryPage() {
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [filterSource, setFilterSource] = useState<"all" | "upload" | "webcam">("all");
  const [search, setSearch] = useState("");
  const [selected, setSelected] = useState<{ session: SessionSummary; reps: AnalyzedRep[] } | null>(
    null
  );
  const [confirmDeleteId, setConfirmDeleteId] = useState<number | null>(null);
  const [notesDraft, setNotesDraft] = useState("");
  const [savingNotes, setSavingNotes] = useState(false);
  const [notesSaved, setNotesSaved] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadSessions = useCallback(async () => {
    setLoading(true);
    try {
      const data = await apiRequest<{ sessions: SessionSummary[] }>("/api/sessions");
      setSessions(data.sessions);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load sessions.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadSessions();
  }, [loadSessions]);

  const openDetail = async (id: number) => {
    try {
      const d = await apiRequest<{ session: SessionSummary; reps: AnalyzedRep[] }>(
        `/api/sessions/${id}`
      );
      setSelected(d);
      setNotesDraft(d.session.notes || "");
      setNotesSaved(false);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load session details.");
    }
  };

  const saveSessionNotes = async (id: number) => {
    setSavingNotes(true);
    setNotesSaved(false);
    setError(null);
    try {
      const res = await apiRequest<{ session_id: number; notes: string }>(
        `/api/sessions/${id}/notes`,
        {
          method: "PATCH",
          body: JSON.stringify({ notes: notesDraft }),
        }
      );
      setSelected((prev) =>
        prev ? { ...prev, session: { ...prev.session, notes: res.notes } } : null
      );
      setSessions((prev) =>
        prev.map((s) => (s.id === id ? { ...s, notes: res.notes } : s))
      );
      setNotesSaved(true);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to save notes.");
    } finally {
      setSavingNotes(false);
    }
  };

  const handleDelete = async (id: number) => {
    try {
      await apiRequest(`/api/sessions/${id}`, { method: "DELETE" });
      setConfirmDeleteId(null);
      if (selected?.session.id === id) setSelected(null);
      await loadSessions();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Delete failed.");
    }
  };

  const filtered = sessions.filter((s) => {
    if (filterSource !== "all" && s.source_type !== filterSource) return false;
    if (search.trim()) {
      const q = search.toLowerCase();
      return (
        s.exercise_name.toLowerCase().includes(q) ||
        (s.model_key || "").toLowerCase().includes(q) ||
        (s.notes || "").toLowerCase().includes(q)
      );
    }
    return true;
  });

  if (selected) {
    const s = selected.session;
    return (
      <div className="space-y-6 animate-fade-in-up">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <button onClick={() => setSelected(null)} className="btn-secondary">
            <ArrowLeft className="h-4 w-4" />
            Back to History
          </button>
          <button onClick={() => setConfirmDeleteId(s.id!)} className="btn-danger">
            <Trash2 className="h-4 w-4" />
            Delete Session
          </button>
        </div>

        <ResearchDisclaimerBadge compact />

        <div className="glass-card rounded-2xl p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h1 className="font-display text-xl font-bold text-white capitalize">
                {s.exercise_name.replace(/_/g, " ")} Session #{s.id}
              </h1>
              <p className="mt-1 font-mono text-xs text-slate-400 tabular-nums">
                {s.started_at} UTC &middot; {s.source_type} &middot; {s.duration_seconds.toFixed(1)}s
                &middot;{" "}
                {s.model_key === "geometric_rule_verifier"
                  ? "Geometric Rules"
                  : s.model_key || "no model"}
                {Boolean(s.fps_mismatch_warning) && " · FPS mismatch notice"}
              </p>
            </div>
            <span className="rounded-full border border-white/10 bg-white/[0.04] px-3 py-1 font-mono text-xs font-semibold text-teal-300 tabular-nums">
              {s.exercise_name === "plank"
                ? `${s.duration_seconds.toFixed(1)}s Hold (${selected.reps.length} segment${selected.reps.length === 1 ? "" : "s"})`
                : `${selected.reps.length} Rep(s)`}
            </span>
          </div>

          <div className="border-t border-white/[0.07] pt-4">
            <label className="label-dark" htmlFor="session-notes-input">
              Personal Session Notes
            </label>
            <div className="flex flex-col gap-2 sm:flex-row">
              <textarea
                id="session-notes-input"
                rows={2}
                value={notesDraft}
                onChange={(e) => {
                  setNotesDraft(e.target.value);
                  setNotesSaved(false);
                }}
                placeholder="Add notes on soreness, depth feel, camera setup, or mobility cues..."
                className="input-dark flex-1"
              />
              <button
                type="button"
                disabled={savingNotes}
                onClick={() => saveSessionNotes(s.id!)}
                className="btn-primary shrink-0 self-end sm:self-stretch px-5"
              >
                <Save className="h-4 w-4" />
                {savingNotes ? "Saving..." : "Save Note"}
              </button>
            </div>
            {notesSaved && (
              <p className="mt-2 inline-flex items-center gap-1 text-xs text-emerald-300">
                <Check className="h-3.5 w-3.5" />
                Notes saved.
              </p>
            )}
          </div>
        </div>

        {selected.reps.length === 0 ? (
          <div className="glass-card rounded-2xl p-8 text-center text-sm text-slate-400">
            No completed repetitions stored for this session.
          </div>
        ) : (
          <div className="grid gap-4 md:grid-cols-2">
            {selected.reps.map((r) =>
              s.exercise_name === "squat" ? (
                <RepCard key={r.rep_number} rep={r} />
              ) : (
                <NonSquatRepCard
                  key={r.rep_number}
                  exerciseName={s.exercise_name}
                  rep={r}
                />
              )
            )}
          </div>
        )}

        {confirmDeleteId !== null && (
          <DeleteModal
            onCancel={() => setConfirmDeleteId(null)}
            onConfirm={() => handleDelete(confirmDeleteId)}
          />
        )}
      </div>
    );
  }

  return (
    <div className="space-y-6 animate-fade-in-up">
      <div className="flex items-center gap-3">
        <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-teal-500/12 ring-1 ring-teal-400/25">
          <History className="h-5 w-5 text-teal-300" />
        </div>
        <div>
          <h1 className="font-display text-2xl font-bold tracking-tight text-white">
            Workout History
          </h1>
          <p className="text-sm text-slate-400">
            Review past uploaded and live webcam sessions with per-rep breakdowns.
          </p>
        </div>
      </div>

      <ResearchDisclaimerBadge compact />

      <div className="flex flex-wrap items-center gap-3">
        <div className="relative flex-1 min-w-[220px]">
          <Search className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-500" />
          <input
            type="text"
            placeholder="Filter by exercise, model, or notes..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="input-dark pl-10"
          />
        </div>
        <select
          value={filterSource}
          onChange={(e) => setFilterSource(e.target.value as "all" | "upload" | "webcam")}
          className="input-dark w-auto min-w-[160px]"
        >
          <option value="all">All Sources</option>
          <option value="upload">Video Upload</option>
          <option value="webcam">Live Webcam</option>
        </select>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/35 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
          {error}
        </div>
      )}

      {loading ? (
        <div className="flex h-48 items-center justify-center text-slate-400">
          <Loader2 className="mr-2 h-5 w-5 animate-spin text-teal-400" />
          Loading sessions...
        </div>
      ) : filtered.length === 0 ? (
        <div className="glass-card rounded-2xl p-10 text-center text-sm text-slate-400">
          No matching workout sessions found.
        </div>
      ) : (
        <div className="grid gap-4 md:grid-cols-2">
          {filtered.map((s) => (
            <div key={s.id} className="glass-card glass-card-hover rounded-2xl p-5">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="flex items-center gap-2">
                    <p className="font-display text-sm font-bold text-white capitalize">
                      {s.exercise_name.replace(/_/g, " ")} &middot; #{s.id}
                    </p>
                    <span className="rounded-full border border-white/10 bg-white/[0.04] px-2 py-0.5 text-[10px] font-medium capitalize text-slate-300">
                      {s.source_type}
                    </span>
                  </div>
                  <p className="mt-1 font-mono text-[11px] text-slate-400 tabular-nums">
                    {s.started_at?.slice(0, 16)} UTC
                  </p>
                </div>
                <button
                  onClick={() => setConfirmDeleteId(s.id!)}
                  className="rounded-lg p-1.5 text-slate-500 transition hover:bg-rose-500/10 hover:text-rose-300"
                  aria-label="Delete session"
                >
                  <Trash2 className="h-4 w-4" />
                </button>
              </div>

              <div className="mt-4 grid grid-cols-3 gap-2.5 text-center text-xs">
                <div className="rounded-xl border border-white/[0.06] bg-surface-950/70 p-2.5">
                  <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                    {s.exercise_name === "surya_namaskar"
                      ? "Rounds"
                      : s.exercise_name === "plank"
                      ? "Hold"
                      : "Reps"}
                  </p>
                  <p className="mt-0.5 font-mono text-base font-bold text-white tabular-nums">
                    {s.exercise_name === "plank"
                      ? `${s.duration_seconds.toFixed(1)}s`
                      : s.total_reps}
                  </p>
                </div>
                <div className="rounded-xl border border-white/[0.06] bg-surface-950/70 p-2.5">
                  <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                    {s.exercise_name === "surya_namaskar"
                      ? "Steps"
                      : s.exercise_name === "plank"
                      ? "Segments"
                      : "Valid"}
                  </p>
                  <p className="mt-0.5 font-mono text-base font-bold text-emerald-300 tabular-nums">
                    {s.fsm_valid_reps}
                  </p>
                </div>
                <div className="rounded-xl border border-white/[0.06] bg-surface-950/70 p-2.5">
                  <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                    Avg p_good
                  </p>
                  <p className="mt-0.5 font-mono text-base font-bold text-teal-300 tabular-nums">
                    {s.avg_ml_prob_good !== null
                      ? `${Math.round(s.avg_ml_prob_good * 100)}%`
                      : "—"}
                  </p>
                </div>
              </div>

              <button
                onClick={() => openDetail(s.id!)}
                className="btn-secondary mt-4 w-full text-xs"
              >
                Inspect Per-Rep Breakdown
              </button>
            </div>
          ))}
        </div>
      )}

      {confirmDeleteId !== null && (
        <DeleteModal
          onCancel={() => setConfirmDeleteId(null)}
          onConfirm={() => handleDelete(confirmDeleteId)}
        />
      )}
    </div>
  );
}

function NonSquatRepCard({
  exerciseName,
  rep,
}: {
  exerciseName: string;
  rep: AnalyzedRep;
}) {
  const isSurya = exerciseName === "surya_namaskar";
  const isPushup = exerciseName === "pushups";
  const isPlank = exerciseName === "plank";
  const isCurl = exerciseName === "bicep_curls";
  const isJack = exerciseName === "jumping_jacks";
  const primaryLabel = isSurya
    ? "Torso Vertical"
    : isPushup || isCurl
    ? "Min Elbow"
    : isPlank
    ? "Min Body Line"
    : isJack
    ? "Peak Abduction"
    : "Front Knee";
  const secondaryLabel = isPushup
    ? "Min Body Line"
    : isPlank
    ? "Hold Duration"
    : isCurl
    ? "Max Elbow Drift"
    : isJack
    ? "Peak Spread"
    : "Max Torso Lean";
  const secondaryValue = isPushup
    ? rep.min_valgus_ratio !== null
      ? `${rep.min_valgus_ratio.toFixed(1)}°`
      : "—"
    : isPlank
    ? rep.duration_seconds !== null
      ? `${rep.duration_seconds.toFixed(1)}s`
      : "—"
    : isJack
    ? rep.min_valgus_ratio !== null
      ? `${rep.min_valgus_ratio.toFixed(2)}x`
      : "—"
    : rep.max_torso_incline !== null
    ? `${rep.max_torso_incline.toFixed(1)}°`
    : "—";
  const warnings = rep.fsm_warnings ?? [];

  return (
    <article className="glass-card glass-card-hover rounded-2xl p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-3">
          <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-teal-500/15 font-mono text-sm font-bold text-teal-300 ring-1 ring-teal-400/25">
            #{rep.rep_number}
          </span>
          <div>
            <p className="font-display text-sm font-bold text-white">
              {isSurya
                ? rep.depth_quality || `Pose Step ${rep.rep_number}`
                : isPlank
                ? `Hold Segment ${rep.rep_number}`
                : `Repetition ${rep.rep_number}`}
            </p>
            <p className="font-mono text-[11px] text-slate-400 tabular-nums">
              {rep.duration_seconds !== null ? `${rep.duration_seconds.toFixed(2)}s` : "—"}
            </p>
          </div>
        </div>
        {!isSurya && rep.depth_quality && (
          <span className="rounded-full border border-teal-400/30 bg-teal-500/10 px-2.5 py-0.5 text-[11px] font-semibold text-teal-200">
            {rep.depth_quality}
          </span>
        )}
      </div>

      <div className={`mt-4 grid gap-2.5 text-center ${isSurya ? "grid-cols-1" : "grid-cols-2"}`}>
        <div className="rounded-xl border border-white/[0.06] bg-surface-950/70 p-2.5">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">
            {primaryLabel}
          </p>
          <p className="mt-1 font-mono text-base font-bold text-teal-200 tabular-nums">
            {rep.min_knee_angle !== null ? `${rep.min_knee_angle.toFixed(1)}°` : "—"}
          </p>
        </div>
        {!isSurya && (
          <div className="rounded-xl border border-white/[0.06] bg-surface-950/70 p-2.5">
            <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">
              {secondaryLabel}
            </p>
            <p className="mt-1 font-mono text-base font-bold text-slate-100 tabular-nums">
              {secondaryValue}
            </p>
          </div>
        )}
      </div>

      <p className="mt-3 rounded-xl border border-white/[0.06] bg-surface-950/60 px-3 py-2 text-[11px] text-slate-400">
        Rule-based geometric verifier &mdash; no ML score generated.
      </p>

      {warnings.length > 0 && (
        <div className="mt-3 flex flex-wrap gap-1.5">
          {warnings.map((w, idx) => (
            <span
              key={idx}
              className="inline-flex items-center gap-1 rounded-lg border border-amber-500/30 bg-amber-500/10 px-2.5 py-1 text-[11px] font-medium text-amber-200"
            >
              {w}
            </span>
          ))}
        </div>
      )}
    </article>
  );
}

function DeleteModal({
  onCancel,
  onConfirm,
}: {
  onCancel: () => void;
  onConfirm: () => void;
}) {
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
      <div className="glass-card w-full max-w-sm rounded-2xl border-white/15 p-6 shadow-2xl">
        <h3 className="font-display text-base font-bold text-white">Delete workout session?</h3>
        <p className="mt-2 text-xs leading-relaxed text-slate-400">
          This permanently removes the session and all associated rep metrics from your local
          history.
        </p>
        <div className="mt-6 flex justify-end gap-2.5">
          <button onClick={onCancel} className="btn-secondary text-xs">
            Cancel
          </button>
          <button onClick={onConfirm} className="btn-danger text-xs">
            Delete Permanently
          </button>
        </div>
      </div>
    </div>
  );
}
