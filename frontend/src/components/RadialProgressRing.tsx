import { useEffect, useId } from "react";

interface RadialProgressRingProps {
  value: number; // 0..100
  size?: number;
  strokeWidth?: number;
  label?: string;
  sublabel?: string;
  colorFrom?: string;
  colorTo?: string;
  trackColor?: string;
}

export function RadialProgressRing({
  value,
  size = 136,
  strokeWidth = 10,
  label,
  sublabel,
  colorFrom = "#2dd4bf",
  colorTo = "#34d399",
  trackColor = "rgba(255,255,255,0.08)",
}: RadialProgressRingProps) {
  const gradId = useId().replace(/:/g, "");
  const glowId = useId().replace(/:/g, "");
  const clamped = Math.max(0, Math.min(100, value));
  const radius = (size - strokeWidth) / 2;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference - (clamped / 100) * circumference;

  useEffect(() => {
    // trigger layout clean on value update (pure CSS transition handles sweep)
  }, [clamped]);

  return (
    <div
      className="relative inline-flex items-center justify-center shrink-0"
      style={{ width: size, height: size }}
    >
      <svg
        width={size}
        height={size}
        viewBox={`0 0 ${size} ${size}`}
        className="-rotate-90 overflow-visible"
        aria-label={label ? `${label} ${Math.round(clamped)}%` : `${Math.round(clamped)}%`}
      >
        <defs>
          <linearGradient id={`ring-${gradId}`} x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor={colorFrom} />
            <stop offset="100%" stopColor={colorTo} />
          </linearGradient>
          <filter id={`glow-${glowId}`} x="-25%" y="-25%" width="150%" height="150%">
            <feGaussianBlur stdDeviation="3.2" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>

        {/* Background track */}
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke={trackColor}
          strokeWidth={strokeWidth}
        />

        {/* Luminous animated progress arc */}
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke={`url(#ring-${gradId})`}
          strokeWidth={strokeWidth}
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={offset}
          filter={clamped > 0 ? `url(#glow-${glowId})` : undefined}
          style={{
            transition: "stroke-dashoffset 900ms cubic-bezier(0.22, 1, 0.36, 1)",
          }}
        />
      </svg>

      <div className="absolute inset-0 flex flex-col items-center justify-center text-center">
        <span className="font-mono text-2xl font-bold tracking-tight text-white tabular-nums">
          {label ?? `${Math.round(clamped)}%`}
        </span>
        {sublabel && (
          <span className="mt-0.5 text-[10px] font-medium uppercase tracking-wider text-slate-400">
            {sublabel}
          </span>
        )}
      </div>
    </div>
  );
}

interface MacroBarsProps {
  proteinG: number;
  carbsG: number;
  fatG: number;
  proteinTargetG?: number;
}

export function MacroGradientBars({
  proteinG,
  carbsG,
  fatG,
  proteinTargetG,
}: MacroBarsProps) {
  const pKcal = proteinG * 4;
  const cKcal = carbsG * 4;
  const fKcal = fatG * 9;
  const totalKcal = Math.max(pKcal + cKcal + fKcal, 1);

  const items = [
    {
      label: "Protein",
      grams: Math.round(proteinG),
      pct:
        proteinTargetG && proteinTargetG > 0
          ? Math.min(100, Math.round((proteinG / proteinTargetG) * 100))
          : Math.round((pKcal / totalKcal) * 100),
      bar: "from-teal-400 to-emerald-400",
      dot: "bg-teal-400",
      meta:
        proteinTargetG && proteinTargetG > 0
          ? `/ ${Math.round(proteinTargetG)}g`
          : pKcal > 0
          ? `${Math.round((pKcal / totalKcal) * 100)}% kcal`
          : "0g",
    },
    {
      label: "Carbs",
      grams: Math.round(carbsG),
      pct: totalKcal > 1 ? Math.round((cKcal / totalKcal) * 100) : 0,
      bar: "from-cyan-400 to-sky-400",
      dot: "bg-cyan-400",
      meta: cKcal > 0 ? `${Math.round((cKcal / totalKcal) * 100)}% kcal` : "0%",
    },
    {
      label: "Fat",
      grams: Math.round(fatG),
      pct: totalKcal > 1 ? Math.round((fKcal / totalKcal) * 100) : 0,
      bar: "from-amber-400 to-orange-400",
      dot: "bg-amber-400",
      meta: fKcal > 0 ? `${Math.round((fKcal / totalKcal) * 100)}% kcal` : "0%",
    },
  ];

  return (
    <div className="space-y-3">
      {items.map((m) => (
        <div key={m.label}>
          <div className="mb-1 flex items-center justify-between text-[11px]">
            <span className="flex items-center gap-1.5 font-medium text-slate-300">
              <span className={`h-2 w-2 rounded-full ${m.dot}`} />
              {m.label}
            </span>
            <span className="font-mono text-slate-300 tabular-nums">
              {m.grams}g <span className="text-slate-500">{m.meta}</span>
            </span>
          </div>
          <div className="h-1.5 overflow-hidden rounded-full bg-white/[0.06]">
            <div
              className={`h-full rounded-full bg-gradient-to-r ${m.bar} shadow-[0_0_10px_rgba(45,212,191,0.35)] transition-all duration-700`}
              style={{ width: `${Math.max(m.grams > 0 ? 6 : 0, m.pct)}%` }}
            />
          </div>
        </div>
      ))}
    </div>
  );
}
