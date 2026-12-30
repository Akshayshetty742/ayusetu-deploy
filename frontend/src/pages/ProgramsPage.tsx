import { useCallback, useEffect, useState } from "react";
import { ArrowRight, CalendarCheck, CheckCircle2, Dumbbell, Loader2, Sun } from "lucide-react";
import { apiRequest } from "../api";
import type { PageKey, RehabProgram, UserProfile, WeeklyPlannerResponse } from "../types";

const DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
const STATUS_STYLE: Record<string, string> = {
  completed: "border-emerald-400/40 bg-emerald-500/12 text-emerald-200",
  pending: "border-teal-400/35 bg-teal-500/10 text-teal-200",
  missed: "border-rose-400/35 bg-rose-500/10 text-rose-200",
  rest: "border-white/[0.06] bg-surface-950/55 text-slate-400",
};

export function ProgramsPage({ onNavigate }: { onNavigate?: (p: PageKey) => void }) {
  const [programs, setPrograms] = useState<RehabProgram[]>([]);
  const [planner, setPlanner] = useState<WeeklyPlannerResponse | null>(null);
  const [profile, setProfile] = useState<UserProfile | null>(null);
  const [loading, setLoading] = useState(true);
  const [busyKey, setBusyKey] = useState<string | null>(null);
  const [savingPlan, setSavingPlan] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const [progRes, planRes, profRes] = await Promise.all([
        apiRequest<{ programs: RehabProgram[] }>("/api/programs"),
        apiRequest<WeeklyPlannerResponse>("/api/planner/weekly"),
        apiRequest<{ profile: UserProfile }>("/api/profile"),
      ]);
      setPrograms(progRes.programs);
      setPlanner(planRes);
      setProfile(profRes.profile);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load programs.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const markComplete = async (programId: number, weekNumber: number) => {
    const key = `${programId}-${weekNumber}`;
    setBusyKey(key);
    try {
      await apiRequest(`/api/programs/${programId}/complete`, {
        method: "POST",
        body: JSON.stringify({ week_number: weekNumber }),
      });
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to update progress.");
    } finally {
      setBusyKey(null);
    }
  };

  const togglePreferredDay = async (day: string) => {
    if (!profile) return;
    const cur = new Set(profile.preferred_days ?? ["Mon", "Wed", "Fri"]);
    if (cur.has(day)) {
      if (cur.size <= 1) return;
      cur.delete(day);
    } else {
      cur.add(day);
    }
    const nextDays = DAY_NAMES.filter((d) => cur.has(d));
    setSavingPlan(true);
    try {
      await apiRequest("/api/profile", {
        method: "PUT",
        body: JSON.stringify({
          ...profile,
          voice_enabled: Boolean(profile.voice_enabled),
          preferred_days: nextDays,
          target_weekly_workouts: Math.max(nextDays.length, 1),
        }),
      });
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to update schedule.");
    } finally {
      setSavingPlan(false);
    }
  };

  if (loading) {
    return (
      <div className="flex h-48 items-center justify-center text-slate-400">
        <Loader2 className="mr-2 h-5 w-5 animate-spin text-teal-400" />
        Loading programs &amp; planner...
      </div>
    );
  }

  return (
    <div className="space-y-6 animate-fade-in-up">
      <div className="flex items-center gap-3">
        <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-cyan-500/12 ring-1 ring-cyan-400/25">
          <Dumbbell className="h-5 w-5 text-cyan-300" />
        </div>
        <div>
          <h1 className="font-display text-2xl font-bold tracking-tight text-white">
            Programs &amp; Weekly Planner
          </h1>
          <p className="text-sm text-slate-400">
            Interactive weekly workout schedule and progressive mobility plans.
          </p>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/35 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
          {error}
        </div>
      )}

      {/* Interactive Weekly Workout Planner */}
      {planner && (
        <div className="glass-card rounded-3xl p-6 space-y-4">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <div className="flex items-center gap-2">
                <CalendarCheck className="h-4 w-4 text-teal-400" />
                <h2 className="font-display text-base font-bold text-white">
                  This Week&rsquo;s Schedule
                </h2>
                <span className="font-mono text-[11px] text-slate-500">
                  {planner.week_start} → {planner.week_end}
                </span>
              </div>
              <p className="mt-1 text-xs text-slate-400">{planner.rationale}</p>
            </div>
            <span className="rounded-full border border-teal-400/30 bg-teal-500/10 px-3 py-1 font-mono text-xs font-bold text-teal-200 tabular-nums">
              {planner.completed_sessions}/{planner.target_weekly_workouts} Done
            </span>
          </div>

          <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4 lg:grid-cols-7">
            {planner.schedule.map((item) => {
              const isSelected = planner.preferred_days.includes(item.day);
              return (
                <button
                  key={item.day}
                  type="button"
                  disabled={savingPlan}
                  onClick={() => togglePreferredDay(item.day)}
                  className={`flex flex-col justify-between rounded-2xl border p-3 text-left transition hover:scale-[1.01] disabled:opacity-70 ${
                    STATUS_STYLE[item.status]
                  } ${item.is_today ? "ring-2 ring-teal-400/45" : ""}`}
                >
                  <div className="flex items-center justify-between">
                    <span className="font-display text-xs font-bold text-white">{item.day}</span>
                    {item.status === "completed" && (
                      <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                    )}
                  </div>
                  <p className="mt-2 font-mono text-[10px] opacity-80">{item.date.slice(5)}</p>
                  <p className="mt-1 text-[11px] font-semibold capitalize truncate">
                    {item.planned_exercise
                      ? item.planned_exercise.replace(/_/g, " ")
                      : "Rest Day"}
                  </p>
                  <span className="mt-1.5 text-[9px] uppercase tracking-wider font-bold opacity-85">
                    {item.status} {isSelected ? "· planned" : ""}
                  </span>
                </button>
              );
            })}
          </div>
          <p className="text-[11px] text-slate-500">
            Click any day to toggle it as a planned training day (automatically updates your weekly
            target in Profile &amp; Settings).
          </p>
        </div>
      )}

      {/* Programs */}
      <div className="grid gap-6">
        {programs.map((p) => {
          const isPreview = p.target_exercise === "surya_namaskar";
          const doneWeeks = new Set(p.completed_weeks.map((cw) => cw.week_number));
          const pct = Math.round((doneWeeks.size / Math.max(p.duration_weeks, 1)) * 100);

          if (isPreview) {
            return (
              <div
                key={p.id}
                className="relative overflow-hidden rounded-3xl border border-amber-400/30 bg-gradient-to-br from-amber-950/35 via-surface-900/90 to-surface-950 p-6 sm:p-7 shadow-[0_20px_48px_-24px_rgba(251,191,36,0.2)]"
              >
                <div
                  aria-hidden="true"
                  className="pointer-events-none absolute -top-20 right-10 h-48 w-48 rounded-full bg-amber-500/15 blur-3xl"
                />
                <div className="relative z-10 flex flex-wrap items-center justify-between gap-4">
                  <div>
                    <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-400/35 bg-amber-500/15 px-3 py-1 text-[11px] font-semibold text-amber-200">
                      <Sun className="h-3.5 w-3.5 text-amber-300" />
                      Phase 8 Active &mdash; Rule-Based Geometric Verifier
                    </span>
                    <h2 className="mt-3 font-display text-xl font-bold text-white">
                      Surya Namaskar 12-Pose Flow
                    </h2>
                    <p className="mt-1.5 max-w-2xl text-sm leading-relaxed text-slate-400">
                      Ordered 12-pose verification with hold smoothing, hysteresis, and alignment
                      cues. Does not reuse squat ML models (not a trained ML classifier).
                    </p>
                  </div>
                  <button onClick={() => onNavigate?.("surya")} className="btn-primary shrink-0">
                    Open Surya Namaskar
                    <ArrowRight className="h-4 w-4" />
                  </button>
                </div>
              </div>
            );
          }

          return (
            <div key={p.id} className="glass-card rounded-3xl p-6">
              <div className="flex flex-wrap items-start justify-between gap-4">
                <div>
                  <span className="inline-flex items-center rounded-full border border-teal-400/25 bg-teal-500/10 px-2.5 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-teal-300">
                    {p.category} &middot; {p.difficulty}
                  </span>
                  <h2 className="mt-2 font-display text-lg font-bold text-white">{p.title}</h2>
                  <p className="mt-1 text-sm text-slate-400">{p.description}</p>
                </div>
                <div className="text-right">
                  <p className="font-mono text-2xl font-bold text-teal-300 tabular-nums">{pct}%</p>
                  <p className="text-[11px] text-slate-400">
                    {doneWeeks.size}/{p.duration_weeks} weeks done
                  </p>
                </div>
              </div>

              <div className="mt-4 h-2 overflow-hidden rounded-full bg-white/[0.07]">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-teal-400 to-emerald-400 shadow-[0_0_12px_rgba(45,212,191,0.45)] transition-all duration-700"
                  style={{ width: `${pct}%` }}
                />
              </div>

              <div className="mt-5 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                {p.plan.map((item, idx) => {
                  const wk = Number(item.week ?? idx + 1);
                  const completed = doneWeeks.has(wk);
                  const busy = busyKey === `${p.id}-${wk}`;
                  return (
                    <div
                      key={wk}
                      className={`rounded-2xl border p-4 transition duration-200 ${
                        completed
                          ? "border-emerald-400/35 bg-emerald-500/10"
                          : "border-white/[0.07] bg-surface-950/70 hover:border-white/15"
                      }`}
                    >
                      <div className="flex items-center justify-between">
                        <span className="font-display text-xs font-bold text-white">Week {wk}</span>
                        {completed && <CheckCircle2 className="h-4 w-4 text-emerald-400" />}
                      </div>
                      <p className="mt-1.5 font-mono text-xs text-slate-200">
                        {String(item.sets ?? "")} sets &times; {String(item.reps ?? "")} reps
                      </p>
                      <p className="mt-1 text-[11px] leading-relaxed text-slate-400">
                        {String(item.cue ?? "")}
                      </p>
                      <button
                        disabled={completed || busy}
                        onClick={() => markComplete(p.id, wk)}
                        className={`mt-3 w-full rounded-xl py-2 text-[11px] font-semibold transition ${
                          completed
                            ? "bg-emerald-500/20 text-emerald-200 cursor-default"
                            : "bg-teal-500/15 text-teal-200 ring-1 ring-inset ring-teal-400/25 hover:bg-teal-500/25"
                        }`}
                      >
                        {completed ? "Completed" : busy ? "Saving..." : "Mark Complete"}
                      </button>
                    </div>
                  );
                })}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
