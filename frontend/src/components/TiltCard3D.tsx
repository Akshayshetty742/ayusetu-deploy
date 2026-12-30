import { useRef, useState, type MouseEvent, type ReactNode } from "react";

type TiltAccent = "teal" | "emerald" | "cyan" | "amber";

const ACCENT_MAP: Record<TiltAccent, { glow: string; border: string; orb: string }> = {
  teal: {
    glow: "rgba(45, 212, 191, 0.22)",
    border: "hover:border-teal-400/40",
    orb: "rgba(20, 184, 166, 0.14)",
  },
  emerald: {
    glow: "rgba(52, 211, 153, 0.22)",
    border: "hover:border-emerald-400/40",
    orb: "rgba(16, 185, 129, 0.14)",
  },
  cyan: {
    glow: "rgba(34, 211, 238, 0.22)",
    border: "hover:border-cyan-400/40",
    orb: "rgba(6, 182, 212, 0.14)",
  },
  amber: {
    glow: "rgba(251, 191, 36, 0.2)",
    border: "hover:border-amber-400/35",
    orb: "rgba(245, 158, 11, 0.12)",
  },
};

interface TiltCard3DProps {
  children: ReactNode;
  accent?: TiltAccent;
  maxTilt?: number;
  className?: string;
}

export function TiltCard3D({
  children,
  accent = "teal",
  maxTilt = 8,
  className = "",
}: TiltCard3DProps) {
  const cardRef = useRef<HTMLDivElement | null>(null);
  const [transform, setTransform] = useState("perspective(1000px) rotateX(0deg) rotateY(0deg)");
  const [spot, setSpot] = useState({ x: 50, y: 50, active: false });

  const cfg = ACCENT_MAP[accent];

  const handleMove = (e: MouseEvent<HTMLDivElement>) => {
    const el = cardRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const px = (e.clientX - rect.left) / Math.max(rect.width, 1);
    const py = (e.clientY - rect.top) / Math.max(rect.height, 1);
    const rotY = (px - 0.5) * 2 * maxTilt;
    const rotX = (0.5 - py) * 2 * maxTilt;
    setTransform(
      `perspective(1000px) rotateX(${rotX.toFixed(2)}deg) rotateY(${rotY.toFixed(2)}deg) translateZ(6px)`
    );
    setSpot({ x: px * 100, y: py * 100, active: true });
  };

  const handleLeave = () => {
    setTransform("perspective(1000px) rotateX(0deg) rotateY(0deg) translateZ(0px)");
    setSpot((s) => ({ ...s, active: false }));
  };

  return (
    <div
      ref={cardRef}
      onMouseMove={handleMove}
      onMouseLeave={handleLeave}
      style={{
        transform,
        transformStyle: "preserve-3d",
        transition: spot.active
          ? "transform 90ms ease-out, border-color 220ms ease, box-shadow 220ms ease"
          : "transform 480ms cubic-bezier(0.22, 1, 0.36, 1), border-color 220ms ease, box-shadow 220ms ease",
      }}
      className={`group relative overflow-hidden rounded-2xl border border-white/[0.08] bg-surface-900/85 backdrop-blur-xl shadow-[0_1px_0_0_rgba(255,255,255,0.06)_inset,0_20px_44px_-26px_rgba(0,0,0,0.9)] will-change-transform ${cfg.border} ${className}`}
    >
      {/* Dynamic specular light tracking pointer */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 transition-opacity duration-300"
        style={{
          opacity: spot.active ? 1 : 0,
          background: `radial-gradient(240px circle at ${spot.x}% ${spot.y}%, ${cfg.glow}, transparent 68%)`,
        }}
      />

      {/* Ambient corner depth glow */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute -top-12 -right-12 h-28 w-28 rounded-full blur-2xl opacity-60 transition-opacity duration-300 group-hover:opacity-100"
        style={{ background: cfg.orb }}
      />

      {/* Crisp top hairline bevel */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-x-4 top-0 h-px bg-gradient-to-r from-transparent via-white/20 to-transparent"
      />

      <div className="relative z-10 h-full" style={{ transform: "translateZ(18px)" }}>
        {children}
      </div>
    </div>
  );
}
