import { Info, ShieldAlert } from "lucide-react";

export function ResearchDisclaimerBadge({ compact = false }: { compact?: boolean }) {
  return (
    <div
      className={`flex items-start gap-2 rounded-xl border border-white/[0.07] bg-white/[0.025] text-slate-400 ${
        compact ? "px-3 py-2 text-[11px]" : "px-3.5 py-2.5 text-xs"
      }`}
    >
      <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0 text-teal-400/85" />
      <span>
        <strong className="font-semibold text-slate-300">Research baseline</strong> (weak
        video-level labels, front-view only) &mdash;{" "}
        <span className="font-medium text-slate-200">NOT a clinical diagnosis.</span>
      </span>
    </div>
  );
}

export function RuleVerifierNote({
  label,
  text,
}: {
  label: string;
  text: string;
}) {
  return (
    <div className="flex items-start gap-2 rounded-xl border border-white/[0.07] bg-white/[0.025] px-3.5 py-2.5 text-xs text-slate-400">
      <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-400/85" />
      <span>
        <strong className="font-semibold text-slate-300">{label}:</strong> {text}
      </span>
    </div>
  );
}

export function WellnessDisclaimerBanner({ text }: { text?: string }) {
  return (
    <div className="flex items-start gap-2.5 rounded-xl border border-white/[0.07] bg-white/[0.025] px-4 py-3 text-xs text-slate-400">
      <Info className="mt-0.5 h-4 w-4 shrink-0 text-teal-400/85" />
      <p>
        {text ||
          "General wellness nutrition tracking only — NOT medical nutrition therapy or individualized dietary advice."}
      </p>
    </div>
  );
}
