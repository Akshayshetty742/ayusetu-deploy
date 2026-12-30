import { AlertTriangle, CheckCircle2, HelpCircle, ShieldOff } from "lucide-react";
import { TiltCard3D } from "./TiltCard3D";
import type { AnalyzedRep } from "../types";

export function RepCard({ rep }: { rep: AnalyzedRep }) {
  const status = rep.ml_result?.status ?? rep.ml_status ?? "unavailable";
  const probGood = rep.ml_result ? rep.ml_result.prob_good : rep.ml_prob_good ?? null;
  const label = rep.ml_result ? rep.ml_result.label : rep.ml_label ?? null;
  const confFlag = rep.ml_result
    ? rep.ml_result.confidence_flag
    : rep.ml_confidence_flag ?? null;
  const reason = rep.ml_result ? rep.ml_result.reason : rep.ml_reason ?? null;
  const warnings = rep.fsm_warnings ?? [];
  const pct = probGood !== null ? Math.round(probGood * 100) : null;

  const isTargetDepth =
    rep.depth_quality === "Deep" || rep.depth_quality === "Target / Parallel";

  const depthColor = isTargetDepth
    ? "text-emerald-300 border-emerald-400/35 bg-emerald-500/10 shadow-[0_0_14px_-6px_rgba(52,211,153,0.6)]"
    : "text-amber-300 border-amber-400/35 bg-amber-500/10";

  const accent =
    status === "scored" && confFlag !== "low_confidence"
      ? label === "good"
        ? "emerald"
        : "amber"
      : isTargetDepth
      ? "teal"
      : "amber";

  return (
    <TiltCard3D accent={accent} maxTilt={4.5} className="p-5">
      <article className="flex h-full flex-col justify-between">
        <div>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-3">
              <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-teal-500/15 font-mono text-sm font-bold text-teal-300 ring-1 ring-teal-400/25">
                #{rep.rep_number}
              </span>
              <div>
                <p className="font-display text-sm font-bold text-white">
                  Repetition {rep.rep_number}
                </p>
                <p className="font-mono text-[11px] text-slate-400 tabular-nums">
                  {rep.duration_seconds !== null ? `${rep.duration_seconds.toFixed(2)}s` : "—"}
                  {rep.active_side ? ` · ${rep.active_side} side` : ""}
                </p>
              </div>
            </div>
            {rep.depth_quality && (
              <span
                className={`rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${depthColor}`}
              >
                {rep.depth_quality}
              </span>
            )}
          </div>

          {/* Primary biomechanical metrics */}
          <div className="mt-4 grid grid-cols-3 gap-2.5 text-center">
            <div className="rounded-xl border border-white/[0.06] bg-surface-950/70 p-2.5">
              <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                Min Knee
              </p>
              <p className="mt-1 font-mono text-base font-bold text-teal-200 tabular-nums">
                {rep.min_knee_angle !== null ? `${rep.min_knee_angle.toFixed(1)}°` : "—"}
              </p>
            </div>
            <div className="rounded-xl border border-white/[0.06] bg-surface-950/70 p-2.5">
              <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                Torso Lean
              </p>
              <p className="mt-1 font-mono text-base font-bold text-slate-100 tabular-nums">
                {rep.max_torso_incline !== null ? `${rep.max_torso_incline.toFixed(1)}°` : "—"}
              </p>
            </div>
            <div className="rounded-xl border border-white/[0.06] bg-surface-950/70 p-2.5">
              <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                Valgus Ratio
              </p>
              <p className="mt-1 font-mono text-base font-bold text-slate-100 tabular-nums">
                {rep.min_valgus_ratio !== null ? rep.min_valgus_ratio.toFixed(2) : "—"}
              </p>
            </div>
          </div>

          {/* ML quality score panel */}
          <div className="mt-3 rounded-xl border border-white/[0.07] bg-surface-950/65 p-3.5">
            {status === "scored" && pct !== null ? (
              <>
                <div className="flex items-center justify-between gap-2 text-xs">
                  <span className="flex items-center gap-1.5 font-medium text-slate-300">
                    {label === "good" ? (
                      <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                    ) : (
                      <AlertTriangle className="h-3.5 w-3.5 text-rose-400" />
                    )}
                    ML Score:{" "}
                    <strong className={label === "good" ? "text-emerald-300" : "text-rose-300"}>
                      {label === "good" ? "Good" : "Needs Review"}
                    </strong>
                  </span>
                  <span className="font-mono text-xs font-semibold text-slate-100 tabular-nums">
                    p_good = {probGood!.toFixed(2)}
                  </span>
                </div>

                <div className="mt-2.5 h-2 w-full overflow-hidden rounded-full bg-white/[0.07]">
                  <div
                    className={`h-full rounded-full transition-all duration-700 ${
                      confFlag === "low_confidence"
                        ? "bg-gradient-to-r from-amber-400 to-yellow-300"
                        : label === "good"
                        ? "bg-gradient-to-r from-teal-400 to-emerald-400"
                        : "bg-gradient-to-r from-rose-500 to-orange-400"
                    }`}
                    style={{ width: `${pct}%` }}
                  />
                </div>

                {confFlag === "low_confidence" && (
                  <div className="mt-2.5 inline-flex items-center gap-1.5 rounded-lg border border-amber-400/25 bg-amber-500/10 px-2.5 py-1 text-[11px] font-medium text-amber-200">
                    <HelpCircle className="h-3 w-3 text-amber-400 shrink-0" />
                    Low confidence (0.40–0.60 band) — treat as uncertain
                  </div>
                )}
              </>
            ) : status === "insufficient_landmarks" ? (
              <div className="flex items-start gap-2 text-xs text-slate-400">
                <ShieldOff className="mt-0.5 h-3.5 w-3.5 shrink-0 text-teal-400" />
                <div>
                  <p className="font-semibold text-teal-200">
                    Insufficient landmarks — ML abstained
                  </p>
                  {reason && <p className="mt-0.5 text-[11px] text-slate-400">{reason}</p>}
                </div>
              </div>
            ) : (
              <p className="text-xs text-slate-500">ML score unavailable for this rep.</p>
            )}
          </div>
        </div>

        {/* Rule-based FSM warnings */}
        {warnings.length > 0 && (
          <div className="mt-3 flex flex-wrap gap-1.5">
            {warnings.map((w) => (
              <span
                key={w}
                className="inline-flex items-center gap-1 rounded-lg border border-rose-500/30 bg-rose-500/10 px-2.5 py-1 text-[11px] font-medium text-rose-200"
              >
                <AlertTriangle className="h-3 w-3 text-rose-400" />
                {w}
              </span>
            ))}
          </div>
        )}
      </article>
    </TiltCard3D>
  );
}
