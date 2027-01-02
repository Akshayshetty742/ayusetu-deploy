import { useEffect, useState } from "react";
import {
  ArrowRight,
  BarChart3,
  Calendar,
  Dumbbell,
  Info,
  Loader2,
  Repeat,
  TrendingUp,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiRequest } from "../api";
import { Biomechanics3DCard } from "../components/Biomechanics3DCard";
import { MacroGradientBars, RadialProgressRing } from "../components/RadialProgressRing";
import { TiltCard3D } from "../components/TiltCard3D";
import type { DashboardData, PageKey } from "../types";

export function DashboardPage({ onNavigate }: { onNavigate: (p: PageKey) => void }) {
  const [data, setData] = useState<DashboardData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    apiRequest<DashboardData>("/api/dashboard")
      .then(setData)
      .catch((e) => setError(e instanceof Error ? e.message : "Failed to load dashboard."))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div className="flex h-72 items-center justify-center text-slate-400">
        <Loader2 className="mr-2.5 h-5 w-5 animate-spin text-teal-400" />
        <span className="text-sm font-medium">Loading spatial workspace...</span>
      </div>
    );
  }
  if (error || !data) {
    return (
      <div className="rounded-2xl border border-rose-500/30 bg-rose-500/10 p-6 text-sm text-rose-200">
        {error || "Unable to load dashboard data."}
      </div>
    );
  }

  const { kpis, recent_sessions, nutrition_today, top_recommendations, profile } = data;
  const weeklyPct = Math.min(
    100,
    Math.round((kpis.weekly_sessions / Math.max(kpis.target_weekly_workouts, 1)) * 100)
  );
  const mlPct =
    kpis.avg_ml_prob_good !== null ? Math.round(kpis.avg_ml_prob_good * 100) : null;

  const chartData = [...recent_sessions]
    .reverse()
    .map((s, idx) => ({
      name: s.started_at ? s.started_at.slice(5, 10) : `#${idx + 1}`,
      reps: s.total_reps,
      mlScore: s.avg_ml_prob_good !== null ? Math.round(s.avg_ml_prob_good * 100) : 0,
    }));

  return (
    <div className="space-y-6">
      {/* 1. Interactive 3D Biomechanical Skeleton Hero */}
      <div className="animate-fade-in-up">
        <Biomechanics3DCard
          userName={data.user.full_name}
          goal={profile?.goal}
          onNavigate={onNavigate}
        />
      </div>

      {/* Subtle, clean research disclaimer line */}
      <div
        className="flex flex-wrap items-center gap-2 rounded-xl border border-white/[0.06] bg-white/[0.02] px-3.5 py-2 text-[11px] text-slate-400 animate-fade-in-up"
        style={{ animationDelay: "60ms" }}
      >
        <Info className="h-3.5 w-3.5 shrink-0 text-teal-400/80" />
        <span>
          <strong className="font-semibold text-slate-300">Research note:</strong> Squat ML scores
          are exploratory baselines trained on weak video-level labels (front-view only).
          Rule-based analyzers &amp; nutrition logs are for general wellness guidance &mdash;{" "}
          <span className="text-slate-300">not a clinical diagnosis.</span>
        </span>
      </div>

      {/* 2. 3D Perspective Tilt KPI Cards */}
      <div
        className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4 animate-fade-in-up"
        style={{ animationDelay: "110ms" }}
      >
        <TiltCard3D accent="teal" className="p-5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-400">Total Sessions</span>
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-teal-500/12 ring-1 ring-teal-400/25">
              <Calendar className="h-4 w-4 text-teal-300" />
            </div>
          </div>
          <p className="mt-4 font-display text-3xl font-bold tracking-tight text-white tabular-nums">
            {kpis.total_sessions}
          </p>
          <p className="mt-1.5 text-[11px] text-slate-400">
            <span className="font-mono text-teal-300">
              {kpis.weekly_sessions}/{kpis.target_weekly_workouts}
            </span>{" "}
            logged this week
          </p>
        </TiltCard3D>

        <TiltCard3D accent="emerald" className="p-5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-400">Total Reps Tracked</span>
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-emerald-500/12 ring-1 ring-emerald-400/25">
              <Repeat className="h-4 w-4 text-emerald-300" />
            </div>
          </div>
          <p className="mt-4 font-display text-3xl font-bold tracking-tight text-white tabular-nums">
            {kpis.total_reps}
          </p>
          <p className="mt-1.5 text-[11px] text-slate-400">Across tracked sessions</p>
        </TiltCard3D>

        <TiltCard3D accent="amber" className="p-5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-400">Avg ML Score</span>
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-amber-500/12 ring-1 ring-amber-400/25">
              <TrendingUp className="h-4 w-4 text-amber-300" />
            </div>
          </div>
          {mlPct !== null ? (
            <div className="mt-3 flex items-center gap-3">
              <RadialProgressRing
                value={mlPct}
                size={46}
                strokeWidth={5}
                colorFrom="#fbbf24"
                colorTo="#2dd4bf"
              />
              <div>
                <p className="font-display text-2xl font-bold tracking-tight text-white tabular-nums">
                  {mlPct}%
                </p>
                <p className="text-[11px] text-slate-400">Mean p_good</p>
              </div>
            </div>
          ) : (
            <div className="mt-4">
              <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-400/25 bg-amber-500/10 px-2.5 py-1 text-[11px] font-semibold text-amber-200">
                <span className="h-1.5 w-1.5 rounded-full bg-amber-400" />
                Awaiting ML rep
              </span>
              <p className="mt-2 text-[11px] text-slate-500">Weak-label squat metric</p>
            </div>
          )}
        </TiltCard3D>

        <TiltCard3D accent="cyan" className="p-5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-400">Program Weeks Done</span>
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-cyan-500/12 ring-1 ring-cyan-400/25">
              <Dumbbell className="h-4 w-4 text-cyan-300" />
            </div>
          </div>
          <p className="mt-4 font-display text-3xl font-bold tracking-tight text-white tabular-nums">
            {kpis.program_weeks_completed}
          </p>
          <p className="mt-1.5 text-[11px] text-slate-400">Rehab &amp; mobility tracks</p>
        </TiltCard3D>
      </div>

      {/* 3. Spatial Analytics Row: Upgraded Chart + Radial Goal Ring */}
      <div
        className="grid gap-6 lg:grid-cols-3 animate-fade-in-up"
        style={{ animationDelay: "180ms" }}
      >
        <div className="glass-card rounded-2xl p-6 lg:col-span-2 flex flex-col">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="font-display text-base font-bold text-white">Recent Session Output</h2>
              <p className="mt-0.5 text-xs text-slate-400">
                Total repetitions and average squat score per session
              </p>
            </div>
            <div className="flex items-center gap-4 text-[11px] font-medium text-slate-400">
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-sm bg-gradient-to-b from-teal-300 to-emerald-500" />
                Reps
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-sm bg-gradient-to-b from-cyan-300 to-sky-500" />
                ML Score (%)
              </span>
            </div>
          </div>

          {chartData.length === 0 ? (
            <div className="my-auto flex h-64 flex-col items-center justify-center rounded-2xl border border-dashed border-white/10 bg-white/[0.015] text-center">
              <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-teal-500/10 ring-1 ring-teal-400/25">
                <BarChart3 className="h-6 w-6 text-teal-300" />
              </div>
              <p className="mt-3 text-sm font-semibold text-white">No sessions logged yet</p>
              <p className="mt-1 max-w-xs text-xs text-slate-400">
                Upload a video or start a live webcam workout to populate your spatial output chart.
              </p>
              <button
                onClick={() => onNavigate("analyze")}
                className="btn-primary mt-4 px-4 py-2 text-xs"
              >
                Start First Session
              </button>
            </div>
          ) : (
            <div className="mt-5 h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={chartData}
                  barGap={8}
                  margin={{ top: 10, right: 8, left: -16, bottom: 0 }}
                >
                  <defs>
                    <linearGradient id="ayusetuBarReps" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#2dd4bf" stopOpacity={0.95} />
                      <stop offset="100%" stopColor="#0f766e" stopOpacity={0.45} />
                    </linearGradient>
                    <linearGradient id="ayusetuBarMl" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#38bdf8" stopOpacity={0.95} />
                      <stop offset="100%" stopColor="#0369a1" stopOpacity={0.45} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid
                    vertical={false}
                    strokeDasharray="4 6"
                    stroke="rgba(255,255,255,0.07)"
                  />
                  <XAxis
                    dataKey="name"
                    axisLine={false}
                    tickLine={false}
                    stroke="#64748b"
                    fontSize={12}
                    dy={6}
                  />
                  <YAxis
                    axisLine={false}
                    tickLine={false}
                    stroke="#64748b"
                    fontSize={12}
                    allowDecimals={false}
                  />
                  <Tooltip
                    cursor={{ fill: "rgba(255,255,255,0.035)", radius: 8 }}
                    contentStyle={{
                      backgroundColor: "rgba(10, 15, 22, 0.92)",
                      backdropFilter: "blur(14px)",
                      border: "1px solid rgba(255,255,255,0.12)",
                      borderRadius: "14px",
                      boxShadow: "0 18px 40px -12px rgba(0,0,0,0.8)",
                      color: "#f1f5f9",
                      fontSize: "12px",
                      padding: "10px 14px",
                    }}
                    labelStyle={{ color: "#94a3b8", marginBottom: "4px", fontWeight: 600 }}
                  />
                  <Bar
                    dataKey="reps"
                    name="Reps"
                    fill="url(#ayusetuBarReps)"
                    radius={[10, 10, 4, 4]}
                    maxBarSize={42}
                  />
                  <Bar
                    dataKey="mlScore"
                    name="ML p_good (%)"
                    fill="url(#ayusetuBarMl)"
                    radius={[10, 10, 4, 4]}
                    maxBarSize={42}
                  />
                </BarChart>
              </ResponsiveContainer>
              {chartData.length === 1 && (
                <p className="mt-1 text-center text-[11px] text-slate-500">
                  Complete more sessions to visualize trends over time.
                </p>
              )}
            </div>
          )}
        </div>

        {/* Weekly Goal Radial Ring + Macro Snapshot */}
        <div className="glass-card flex flex-col justify-between rounded-2xl p-6">
          <div>
            <div className="flex items-center justify-between">
              <h2 className="font-display text-base font-bold text-white">Weekly Goal</h2>
              <span className="font-mono text-xs text-teal-300 tabular-nums">
                {kpis.weekly_sessions}/{kpis.target_weekly_workouts} sessions
              </span>
            </div>

            <div className="mt-5 flex justify-center">
              <RadialProgressRing
                value={weeklyPct}
                size={146}
                strokeWidth={11}
                label={`${weeklyPct}%`}
                sublabel="Complete"
                colorFrom="#2dd4bf"
                colorTo="#10b981"
              />
            </div>

            <div className="mt-6 border-t border-white/[0.07] pt-5">
              <div className="mb-3 flex items-baseline justify-between">
                <p className="text-[11px] font-semibold uppercase tracking-[0.12em] text-slate-400">
                  Macros Today
                </p>
                <p className="font-mono text-sm font-bold text-white tabular-nums">
                  {Math.round(nutrition_today.calories)}{" "}
                  <span className="text-[11px] font-normal text-slate-500">kcal</span>
                </p>
              </div>
              <MacroGradientBars
                proteinG={nutrition_today.protein_g}
                carbsG={nutrition_today.carbs_g}
                fatG={nutrition_today.fat_g}
                proteinTargetG={profile?.daily_protein_target}
              />
            </div>
          </div>

          <button
            onClick={() => onNavigate("recommendations")}
            className="mt-6 flex items-center justify-between rounded-xl border border-white/[0.09] bg-surface-950/70 px-4 py-3 text-xs font-medium text-slate-200 transition hover:border-teal-400/35 hover:bg-surface-950"
          >
            <span>
              <strong className="font-mono text-teal-300">{top_recommendations.length}</strong>{" "}
              active recommendation(s)
            </span>
            <ArrowRight className="h-3.5 w-3.5 text-teal-400" />
          </button>
        </div>
      </div>

      {/* 4. Polished Recent Sessions Table */}
      <div
        className="glass-card rounded-2xl p-6 animate-fade-in-up"
        style={{ animationDelay: "240ms" }}
      >
        <div className="flex items-center justify-between">
          <div>
            <h2 className="font-display text-base font-bold text-white">Recent Sessions</h2>
            <p className="mt-0.5 text-xs text-slate-400">Latest recorded workouts &amp; flows</p>
          </div>
          <button
            onClick={() => onNavigate("history")}
            className="inline-flex items-center gap-1 text-xs font-semibold text-teal-300 transition hover:text-teal-200"
          >
            View all
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>

        {recent_sessions.length === 0 ? (
          <p className="mt-5 text-sm text-slate-400">No workouts recorded yet.</p>
        ) : (
          <div className="mt-5 overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-white/[0.07] text-[10px] font-semibold uppercase tracking-[0.14em] text-slate-500">
                <tr>
                  <th className="py-2.5 pr-4">Date (UTC)</th>
                  <th className="py-2.5 pr-4">Exercise</th>
                  <th className="py-2.5 pr-4">Source</th>
                  <th className="py-2.5 pr-4">Reps / Rounds</th>
                  <th className="py-2.5 pr-4">Valid</th>
                  <th className="py-2.5 pr-4">Avg ML Score</th>
                  <th className="py-2.5">Pipeline</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/[0.05] text-slate-300">
                {recent_sessions.map((s) => (
                  <tr
                    key={s.id}
                    className="transition-colors hover:bg-white/[0.03]"
                  >
                    <td className="py-3 pr-4 font-mono text-xs text-slate-300 tabular-nums">
                      {s.started_at?.slice(0, 16)}
                    </td>
                    <td className="py-3 pr-4 text-xs font-semibold capitalize text-white">
                      {s.exercise_name.replace(/_/g, " ")}
                    </td>
                    <td className="py-3 pr-4">
                      <span className="inline-flex items-center rounded-full border border-white/10 bg-white/[0.04] px-2.5 py-0.5 text-[11px] font-medium capitalize text-slate-300">
                        {s.source_type}
                      </span>
                    </td>
                    <td className="py-3 pr-4 font-mono font-semibold text-white tabular-nums">
                      {s.exercise_name === "surya_namaskar"
                        ? `${s.total_reps} round${s.total_reps === 1 ? "" : "s"} (${s.fsm_valid_reps} step${s.fsm_valid_reps === 1 ? "" : "s"})`
                        : s.exercise_name === "plank"
                        ? `${s.duration_seconds.toFixed(1)}s hold`
                        : s.total_reps}
                    </td>
                    <td className="py-3 pr-4 font-mono text-slate-300 tabular-nums">
                      {s.exercise_name === "surya_namaskar"
                        ? "—"
                        : s.exercise_name === "plank"
                        ? `${s.fsm_valid_reps} seg`
                        : s.fsm_valid_reps}
                    </td>
                    <td className="py-3 pr-4 font-mono text-xs tabular-nums">
                      {s.avg_ml_prob_good !== null ? (
                        <span className="text-teal-300 font-semibold">
                          {(s.avg_ml_prob_good * 100).toFixed(1)}%
                        </span>
                      ) : (
                        <span className="text-slate-500">—</span>
                      )}
                    </td>
                    <td className="py-3 text-xs text-slate-400">
                      {s.model_key === "geometric_rule_verifier"
                        ? "Geometric Rules"
                        : s.model_key || "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
