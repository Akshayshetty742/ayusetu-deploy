interface BrandLogoProps {
  size?: "sm" | "md" | "lg";
  showSubtitle?: boolean;
  subtitle?: string;
}

export function BrandLogo({
  size = "md",
  showSubtitle = true,
  subtitle = "Movement Intelligence",
}: BrandLogoProps) {
  const iconBox =
    size === "lg"
      ? "h-11 w-11 rounded-2xl"
      : size === "sm"
      ? "h-8 w-8 rounded-lg"
      : "h-9 w-9 rounded-xl";

  const svgSize = size === "lg" ? 24 : size === "sm" ? 18 : 20;

  return (
    <div className="flex items-center gap-3 select-none">
      <div
        className={`relative flex shrink-0 items-center justify-center ${iconBox} bg-gradient-to-br from-teal-400/20 via-emerald-500/15 to-cyan-500/10 ring-1 ring-teal-400/35 shadow-[0_0_24px_-6px_rgba(20,184,166,0.45)]`}
      >
        <svg
          width={svgSize}
          height={svgSize}
          viewBox="0 0 28 28"
          fill="none"
          xmlns="http://www.w3.org/2000/svg"
          aria-hidden="true"
        >
          <defs>
            <linearGradient id="ayusetu-mark-grad" x1="3" y1="22" x2="25" y2="5" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stopColor="#2dd4bf" />
              <stop offset="55%" stopColor="#34d399" />
              <stop offset="100%" stopColor="#5eead4" />
            </linearGradient>
          </defs>
          {/* Minimal bridge ("Setu") kinetic arch representing balance & movement */}
          <path
            d="M4 20.5C6.8 11.5 10.6 7.5 14 7.5C17.4 7.5 21.2 11.5 24 20.5"
            stroke="url(#ayusetu-mark-grad)"
            strokeWidth="2.4"
            strokeLinecap="round"
          />
          {/* Subtle lower stabilization horizon arc */}
          <path
            d="M7.5 20.5C9.7 15.8 11.9 14 14 14C16.1 14 18.3 15.8 20.5 20.5"
            stroke="url(#ayusetu-mark-grad)"
            strokeWidth="1.6"
            strokeLinecap="round"
            strokeOpacity="0.65"
          />
          {/* Apex joint node */}
          <circle cx="14" cy="7.5" r="2.2" fill="#5eead4" />
        </svg>
      </div>

      <div className="leading-tight">
        <p
          className={`font-display font-bold tracking-tight text-white ${
            size === "lg" ? "text-xl" : size === "sm" ? "text-sm" : "text-[15px]"
          }`}
        >
          AYUSETU
        </p>
        {showSubtitle && (
          <p className="mt-0.5 text-[10px] font-medium uppercase tracking-[0.16em] text-teal-300/80">
            {subtitle}
          </p>
        )}
      </div>
    </div>
  );
}
