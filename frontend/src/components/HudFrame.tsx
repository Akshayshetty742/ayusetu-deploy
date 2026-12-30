import type { ReactNode } from "react";

interface HudCornerBracketsProps {
  accent?: "teal" | "amber";
}

export function HudCornerBrackets({ accent = "teal" }: HudCornerBracketsProps) {
  const color = accent === "amber" ? "border-amber-400/55" : "border-teal-400/55";
  return (
    <>
      <span
        aria-hidden="true"
        className={`pointer-events-none absolute top-3 left-3 h-6 w-6 rounded-tl-lg border-t-2 border-l-2 ${color}`}
      />
      <span
        aria-hidden="true"
        className={`pointer-events-none absolute top-3 right-3 h-6 w-6 rounded-tr-lg border-t-2 border-r-2 ${color}`}
      />
      <span
        aria-hidden="true"
        className={`pointer-events-none absolute bottom-3 left-3 h-6 w-6 rounded-bl-lg border-b-2 border-l-2 ${color}`}
      />
      <span
        aria-hidden="true"
        className={`pointer-events-none absolute bottom-3 right-3 h-6 w-6 rounded-br-lg border-b-2 border-r-2 ${color}`}
      />
    </>
  );
}

interface LiveHudViewportProps {
  active: boolean;
  accent?: "teal" | "amber";
  badgeLeft?: ReactNode;
  badgeRight?: ReactNode;
  cue?: string | null;
  emptyState: ReactNode;
  children: ReactNode;
}

export function getPreferredVideoConstraints(): MediaTrackConstraints {
  const savedId =
    typeof window !== "undefined" ? window.localStorage.getItem("ayusetu_camera_id") : null;
  if (savedId) {
    return { deviceId: { exact: savedId }, width: { ideal: 640 }, height: { ideal: 480 } };
  }
  return { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" };
}

export function getWarningJoints(cues: string[]): Set<number> {
  const warn = new Set<number>();
  const joined = cues.join(" ").toLowerCase();
  if (
    joined.includes("knee") ||
    joined.includes("outward") ||
    joined.includes("valgus") ||
    joined.includes("deeper") ||
    joined.includes("shallow") ||
    joined.includes("split lunge")
  ) {
    [25, 26, 27, 28].forEach((i) => warn.add(i));
  }
  if (
    joined.includes("torso") ||
    joined.includes("upright") ||
    joined.includes("chest") ||
    joined.includes("hip") ||
    joined.includes("sag") ||
    joined.includes("pike") ||
    joined.includes("body line")
  ) {
    [11, 12, 23, 24].forEach((i) => warn.add(i));
  }
  if (joined.includes("elbow") || joined.includes("arm") || joined.includes("palm")) {
    [13, 14, 15, 16].forEach((i) => warn.add(i));
  }
  return warn;
}

export function drawHighlightedSkeleton(
  canvas: HTMLCanvasElement,
  video: HTMLVideoElement,
  landmarks: number[][] | null,
  edges: Array<[number, number]>,
  cues: string[],
  baseStroke: string,
  baseDot: string
): void {
  canvas.width = video.videoWidth || 640;
  canvas.height = video.videoHeight || 480;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!landmarks) return;

  const warnJoints = getWarningJoints(cues);

  for (const [a, b] of edges) {
    const p1 = landmarks[a];
    const p2 = landmarks[b];
    if (!p1 || !p2 || (p1[3] ?? 1) < 0.35 || (p2[3] ?? 1) < 0.35) continue;
    const isWarn = warnJoints.has(a) || warnJoints.has(b);
    ctx.strokeStyle = isWarn ? "#fb7185" : baseStroke;
    ctx.lineWidth = isWarn ? 4 : 3;
    ctx.beginPath();
    ctx.moveTo(p1[0] * canvas.width, p1[1] * canvas.height);
    ctx.lineTo(p2[0] * canvas.width, p2[1] * canvas.height);
    ctx.stroke();
  }

  for (let i = 0; i < landmarks.length; i++) {
    const lm = landmarks[i];
    if ((lm[3] ?? 1) < 0.35) continue;
    const isWarn = warnJoints.has(i);
    ctx.fillStyle = isWarn ? "rgba(251, 113, 133, 0.32)" : "transparent";
    if (isWarn) {
      ctx.beginPath();
      ctx.arc(lm[0] * canvas.width, lm[1] * canvas.height, 10, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.fillStyle = isWarn ? "#fda4af" : baseDot;
    ctx.beginPath();
    ctx.arc(lm[0] * canvas.width, lm[1] * canvas.height, isWarn ? 5.5 : 4, 0, Math.PI * 2);
    ctx.fill();
  }
}

export function LiveHudViewport({
  active,
  accent = "teal",
  badgeLeft,
  badgeRight,
  cue,
  emptyState,
  children,
}: LiveHudViewportProps) {
  const cueStyle =
    accent === "amber"
      ? "border-amber-400/30 text-amber-200"
      : "border-teal-400/30 text-teal-200";

  return (
    <div className="space-y-3">
      <div className="relative aspect-video w-full overflow-hidden rounded-2xl border border-white/[0.1] bg-[#04070a] shadow-[0_24px_60px_-24px_rgba(0,0,0,0.95)]">
        {children}
        <HudCornerBrackets accent={accent} />

        {/* Top floating HUD pills */}
        {active && (badgeLeft || badgeRight) && (
          <div className="pointer-events-none absolute top-4 left-5 right-5 flex flex-wrap items-center justify-between gap-2">
            <div>{badgeLeft}</div>
            <div>{badgeRight}</div>
          </div>
        )}

        {!active && (
          <div className="absolute inset-0 flex flex-col items-center justify-center bg-surface-950/85 px-6 text-center backdrop-blur-[2px]">
            {emptyState}
          </div>
        )}
      </div>

      {/* Sleek external coaching cue bar underneath HUD */}
      {active && cue && (
        <div
          className={`flex items-center justify-center gap-2 rounded-xl border bg-surface-950/85 px-4 py-2.5 text-center text-sm font-semibold backdrop-blur-md shadow-lg ${cueStyle}`}
        >
          <span
            className={`h-2 w-2 shrink-0 rounded-full animate-pulse ${
              accent === "amber" ? "bg-amber-400" : "bg-teal-400"
            }`}
          />
          <span>{cue}</span>
        </div>
      )}
    </div>
  );
}
