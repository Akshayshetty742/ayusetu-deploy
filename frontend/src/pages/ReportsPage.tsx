import { useCallback, useEffect, useState } from "react";
import { Download, FileText, Info, Loader2 } from "lucide-react";
import { apiRequest, buildApiUrl } from "../api";
import { RadialProgressRing } from "../components/RadialProgressRing";
import type { ReportSummaryResponse } from "../types";

export function ReportsPage() {
  const [period, setPeriod] = useState<"weekly" | "monthly">("weekly");
  const [report, setReport] = useState<ReportSummaryResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [downloading, setDownloading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await apiRequest<ReportSummaryResponse>(`/api/reports/summary?period=${period}`);
      setReport(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load report summary.");
    } finally {
      setLoading(false);
    }
  }, [period]);

  useEffect(() => {
    load();
  }, [load]);

  const handleDownloadPdf = async () => {
    setDownloading(true);
    setError(null);
    try {
      const res = await fetch(buildApiUrl(`/api/reports/export/pdf?period=${period}`), {
        credentials: "include",
      });
      if (!res.ok) throw new Error(`PDF export failed (${res.status})`);
      const blob = await res.blob();
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `ayusetu_${period}_report_${report?.end_date || "export"}.pdf`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.URL.revokeObjectURL(url);
    } catch (e) {
      setError(e instanceof Error ? e.message : "PDF download failed.");
    } finally {
      setDownloading(false);
    }
  };

  return (
    <div className="space-y-6 animate-fade-in-up">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-cyan-500/12 ring-1 ring-cyan-400/25">
            <FileText className="h-5 w-5 text-cyan-300" />
          </div>
          <div>
            <h1 className="font-display text-2xl font-bold tracking-tight text-white">
              Progress Reports
            </h1>
            <p className="text-sm text-slate-400">
              Review weekly or monthly summaries and export a downloadable PDF report.
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="inline-flex rounded-xl border border-white/[0.09] bg-surface-900/90 p-1">
            {(["weekly", "monthly"] as const).map((p) => (
              <button
                key={p}
                onClick={() => setPeriod(p)}
                className={`rounded-lg px-4 py-1.5 text-xs font-semibold capitalize transition ${
                  period === p
                    ? "bg-teal-500/20 text-teal-200 ring-1 ring-teal-400/35"
                    : "text-slate-400 hover:text-white"
                }`}
              >
                {p}
              </button>
            ))}
          </div>

          <button
            onClick={handleDownloadPdf}
            disabled={downloading || loading}
            className="btn-primary"
          >
            {downloading ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Download className="h-4 w-4" />
            )}
            Download PDF Report
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/35 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
          {error}
        </div>
      )}

      {loading || !report ? (
        <div className="flex h-48 items-center justify-center text-slate-400">
          <Loader2 className="mr-2 h-5 w-5 animate-spin text-teal-400" />
          Generating summary...
        </div>
      ) : (
        <div className="space-y-6">
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-white/[0.07] bg-white/[0.025] px-4 py-2.5 text-xs text-slate-400">
            <span>
              Window:{" "}
              <strong className="font-mono text-slate-200">
                {report.start_date} → {report.end_date}
              </strong>{" "}
              ({report.days} days)
            </span>
            <span className="font-mono text-[11px] text-slate-500">
              Generated {report.generated_at_utc}
            </span>
          </div>

          {/* Summary KPI Grid */}
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="glass-card flex items-center gap-4 rounded-2xl p-4">
              <RadialProgressRing
                value={report.activity.goal_completion_pct}
                size={68}
                strokeWidth={7}
                label={`${report.activity.goal_completion_pct}%`}
              />
              <div>
                <p className="text-[11px] uppercase tracking-wider text-slate-400">Goal Progress</p>
                <p className="mt-0.5 font-mono text-lg font-bold text-white tabular-nums">
                  {report.activity.total_sessions}/{report.activity.expected_sessions}
                </p>
                <p className="text-[11px] text-slate-500">sessions</p>
              </div>
            </div>

            <div className="glass-card rounded-2xl p-4">
              <p className="text-[11px] uppercase tracking-wider text-slate-400">
                Reps / Rounds
              </p>
              <p className="mt-2 font-mono text-3xl font-bold text-white tabular-nums">
                {report.activity.total_reps_or_rounds}
              </p>
              <p className="mt-1 text-[11px] text-slate-500">
                {report.activity.total_duration_seconds.toFixed(1)}s tracked
              </p>
            </div>

            <div className="glass-card rounded-2xl p-4">
              <p className="text-[11px] uppercase tracking-wider text-slate-400">
                Squat ML Avg (p_good)
              </p>
              <p className="mt-2 font-mono text-3xl font-bold text-teal-300 tabular-nums">
                {report.trends.squat_avg_ml_prob_good !== null
                  ? `${Math.round(report.trends.squat_avg_ml_prob_good * 100)}%`
                  : "N/A"}
              </p>
              <p className="mt-1 text-[11px] text-slate-500">
                {report.trends.squat_scored_reps} scored · {report.trends.squat_abstained_reps} abstained
              </p>
            </div>

            <div className="glass-card rounded-2xl p-4">
              <p className="text-[11px] uppercase tracking-wider text-slate-400">
                Nutrition Daily Avg
              </p>
              <p className="mt-2 font-mono text-3xl font-bold text-emerald-300 tabular-nums">
                {report.nutrition.avg_calories !== null
                  ? `${Math.round(report.nutrition.avg_calories)}`
                  : "N/A"}
              </p>
              <p className="mt-1 text-[11px] text-slate-500">
                {report.nutrition.logged_days > 0
                  ? `kcal · ${Math.round(report.nutrition.avg_protein_g ?? 0)}g P (${report.nutrition.logged_days}d)`
                  : "No entries logged"}
              </p>
            </div>
          </div>

          {/* Exercise Breakdown Table */}
          <div className="glass-card rounded-2xl p-6">
            <h2 className="font-display text-base font-bold text-white">Exercise Breakdown</h2>
            {report.exercise_breakdown.length === 0 ? (
              <p className="mt-3 text-sm text-slate-400">No workouts logged in this period.</p>
            ) : (
              <div className="mt-4 overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead className="border-b border-white/[0.07] text-[10px] font-semibold uppercase tracking-[0.14em] text-slate-500">
                    <tr>
                      <th className="py-2 pr-4">Exercise</th>
                      <th className="py-2 pr-4">Sessions</th>
                      <th className="py-2 pr-4">Reps / Rounds</th>
                      <th className="py-2 pr-4">Valid / Steps</th>
                      <th className="py-2">Avg ML Score</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/[0.05] text-slate-300">
                    {report.exercise_breakdown.map((ex) => (
                      <tr key={ex.exercise_name}>
                        <td className="py-3 pr-4 font-semibold capitalize text-white">
                          {ex.exercise_name.replace(/_/g, " ")}
                        </td>
                        <td className="py-3 pr-4 font-mono tabular-nums">{ex.sessions}</td>
                        <td className="py-3 pr-4 font-mono tabular-nums">{ex.total_reps}</td>
                        <td className="py-3 pr-4 font-mono tabular-nums">{ex.valid_reps}</td>
                        <td className="py-3 font-mono text-teal-300 tabular-nums">
                          {ex.avg_ml_prob_good !== null
                            ? `${Math.round(ex.avg_ml_prob_good * 100)}%`
                            : "N/A"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {/* Data completeness & disclaimers */}
          <div className="grid gap-4 lg:grid-cols-2">
            <div className="glass-card rounded-2xl p-5 space-y-2">
              <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-slate-400">
                Data Completeness Notes
              </p>
              <ul className="space-y-1.5 text-xs text-slate-300">
                {report.data_quality_notes.map((n, i) => (
                  <li key={i} className="flex items-start gap-2">
                    <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-teal-400" />
                    <span>{n}</span>
                  </li>
                ))}
              </ul>
            </div>

            <div className="glass-card rounded-2xl p-5 space-y-2 text-[11px] text-slate-400 leading-relaxed">
              <p className="font-semibold uppercase tracking-[0.14em] text-slate-300">
                Disclaimers Included in PDF
              </p>
              <p><strong className="text-slate-300">Squat ML:</strong> {report.disclaimers.squat_ml}</p>
              <p><strong className="text-slate-300">Verifiers:</strong> {report.disclaimers.rule_verifiers}</p>
              <p><strong className="text-slate-300">Nutrition:</strong> {report.disclaimers.nutrition}</p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
