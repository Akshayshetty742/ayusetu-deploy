import { useCallback, useEffect, useState } from "react";
import { CheckCircle2, Columns2, Lightbulb, Loader2, Sparkles, Target } from "lucide-react";
import { apiRequest } from "../api";
import { ResearchDisclaimerBadge } from "../components/ResearchBadge";
import type { RecommendationItem } from "../types";

const PRIORITY_STYLES: Record<string, string> = {
  High: "border-rose-400/35 bg-rose-500/10 text-rose-200",
  Medium: "border-amber-400/35 bg-amber-500/10 text-amber-200",
  Low: "border-teal-400/35 bg-teal-500/10 text-teal-200",
};

type ViewMode = "quality_aware" | "goals_only" | "compare";

export function RecommendationsPage() {
  const [viewMode, setViewMode] = useState<ViewMode>("quality_aware");
  const [qualityItems, setQualityItems] = useState<RecommendationItem[]>([]);
  const [goalsItems, setGoalsItems] = useState<RecommendationItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const [qa, go] = await Promise.all([
        apiRequest<{ recommendations: RecommendationItem[] }>(
          "/api/recommendations?mode=quality_aware"
        ),
        apiRequest<{ recommendations: RecommendationItem[] }>(
          "/api/recommendations?mode=goals_only"
        ),
      ]);
      setQualityItems(qa.recommendations);
      setGoalsItems(go.recommendations);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load recommendations.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const acknowledge = async (id: number) => {
    try {
      await apiRequest(`/api/recommendations/${id}/acknowledge`, { method: "POST" });
      setQualityItems((prev) =>
        prev.map((it) => (it.id === id ? { ...it, acknowledged: 1 } : it))
      );
    } catch (e) {
      setError(e instanceof Error ? e.message : "Update failed.");
    }
  };

  const renderList = (list: RecommendationItem[], allowAck: boolean) => {
    if (list.length === 0) {
      return (
        <div className="glass-card rounded-2xl p-8 text-center text-sm text-slate-400">
          No recommendations generated for this mode.
        </div>
      );
    }
    return (
      <div className="space-y-4">
        {list.map((r, idx) => {
          const ack = Boolean(r.acknowledged);
          return (
            <div
              key={r.id ?? `${r.category}-${idx}`}
              className={`glass-card glass-card-hover rounded-2xl p-5 transition duration-200 ${
                ack ? "opacity-55" : ""
              }`}
            >
              <div className="flex flex-wrap items-start justify-between gap-4">
                <div className="flex items-start gap-3.5">
                  <div className="mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-teal-500/12 ring-1 ring-teal-400/25 text-teal-300">
                    <Lightbulb className="h-4 w-4" />
                  </div>
                  <div>
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-[10px] font-semibold uppercase tracking-[0.14em] text-slate-400">
                        {r.category}
                      </span>
                      <span
                        className={`rounded-full border px-2.5 py-0.5 text-[10px] font-semibold ${
                          PRIORITY_STYLES[r.priority] || PRIORITY_STYLES.Medium
                        }`}
                      >
                        {r.priority}
                      </span>
                    </div>
                    <h3 className="mt-1.5 font-display text-base font-bold text-white">
                      {r.title}
                    </h3>
                    <p className="mt-1 text-sm leading-relaxed text-slate-300">{r.message}</p>
                    <p className="mt-2.5 rounded-xl border border-white/[0.06] bg-surface-950/70 px-3.5 py-2 text-xs text-slate-400">
                      <strong className="text-slate-200">Why:</strong> {r.rationale}
                    </p>
                  </div>
                </div>

                {allowAck && r.id !== undefined && (
                  <button
                    disabled={ack}
                    onClick={() => acknowledge(r.id!)}
                    className={`shrink-0 ${
                      ack ? "btn-secondary opacity-70" : "btn-primary"
                    } text-xs`}
                  >
                    <CheckCircle2 className="h-3.5 w-3.5" />
                    {ack ? "Acknowledged" : "Acknowledge"}
                  </button>
                )}
              </div>
            </div>
          );
        })}
      </div>
    );
  };

  return (
    <div className="space-y-6 animate-fade-in-up">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-teal-500/12 ring-1 ring-teal-400/25">
            <Lightbulb className="h-5 w-5 text-teal-300" />
          </div>
          <div>
            <h1 className="font-display text-2xl font-bold tracking-tight text-white">
              Recommendations
            </h1>
            <p className="text-sm text-slate-400">
              Compare movement quality-aware guidance against goals-only profile baselines (Experiment E7).
            </p>
          </div>
        </div>

        {/* Mode Toggle */}
        <div className="inline-flex rounded-xl border border-white/[0.09] bg-surface-900/90 p-1 backdrop-blur-md">
          <button
            onClick={() => setViewMode("quality_aware")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
              viewMode === "quality_aware"
                ? "bg-teal-500/20 text-teal-200 ring-1 ring-teal-400/35"
                : "text-slate-400 hover:text-white"
            }`}
          >
            <Sparkles className="h-3.5 w-3.5" />
            Quality-Aware
          </button>
          <button
            onClick={() => setViewMode("goals_only")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
              viewMode === "goals_only"
                ? "bg-surface-800 text-slate-100 ring-1 ring-white/15"
                : "text-slate-400 hover:text-white"
            }`}
          >
            <Target className="h-3.5 w-3.5" />
            Goals-Only
          </button>
          <button
            onClick={() => setViewMode("compare")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
              viewMode === "compare"
                ? "bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-400/35"
                : "text-slate-400 hover:text-white"
            }`}
          >
            <Columns2 className="h-3.5 w-3.5" />
            Side-by-Side
          </button>
        </div>
      </div>

      <ResearchDisclaimerBadge compact />

      {error && (
        <div className="rounded-xl border border-rose-500/35 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
          {error}
        </div>
      )}

      {loading ? (
        <div className="flex h-48 items-center justify-center text-slate-400">
          <Loader2 className="mr-2 h-5 w-5 animate-spin text-teal-400" />
          Evaluating recommendation rules...
        </div>
      ) : viewMode === "compare" ? (
        <div className="grid gap-6 lg:grid-cols-2">
          <div className="space-y-3">
            <div className="flex items-center justify-between px-1">
              <h2 className="font-display text-sm font-bold text-teal-300">
                Quality-Aware (Full Context)
              </h2>
              <span className="font-mono text-[11px] text-slate-400">
                {qualityItems.length} item(s)
              </span>
            </div>
            {renderList(qualityItems, true)}
          </div>

          <div className="space-y-3">
            <div className="flex items-center justify-between px-1">
              <h2 className="font-display text-sm font-bold text-slate-200">
                Goals-Only (Profile Baseline)
              </h2>
              <span className="font-mono text-[11px] text-slate-400">
                {goalsItems.length} item(s)
              </span>
            </div>
            {renderList(goalsItems, false)}
          </div>
        </div>
      ) : viewMode === "goals_only" ? (
        renderList(goalsItems, false)
      ) : (
        renderList(qualityItems, true)
      )}
    </div>
  );
}
