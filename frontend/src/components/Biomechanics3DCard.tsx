import { useEffect, useRef, useState } from "react";
import { Activity, Move3d, Sparkles, Sun, Utensils } from "lucide-react";
import type { PageKey } from "../types";

interface Vec3 {
  x: number;
  y: number;
  z: number;
}

type JointName =
  | "head"
  | "neck"
  | "lSh"
  | "rSh"
  | "lEl"
  | "rEl"
  | "lWr"
  | "rWr"
  | "pelvis"
  | "lHip"
  | "rHip"
  | "lKnee"
  | "rKnee"
  | "lAnk"
  | "rAnk"
  | "lFoot"
  | "rFoot";

const BONES: Array<[JointName, JointName, boolean]> = [
  ["head", "neck", false],
  ["neck", "lSh", false],
  ["neck", "rSh", false],
  ["lSh", "rSh", true],
  ["lSh", "lEl", false],
  ["lEl", "lWr", false],
  ["rSh", "rEl", false],
  ["rEl", "rWr", false],
  ["neck", "pelvis", true],
  ["pelvis", "lHip", false],
  ["pelvis", "rHip", false],
  ["lHip", "rHip", true],
  ["lHip", "lKnee", true],
  ["lKnee", "lAnk", true],
  ["lAnk", "lFoot", false],
  ["rHip", "rKnee", true],
  ["rKnee", "rAnk", true],
  ["rAnk", "rFoot", false],
];

const KEY_JOINTS = new Set<JointName>(["lHip", "rHip", "lKnee", "rKnee", "lAnk", "rAnk", "lSh", "rSh"]);

function computePose(t: number): { joints: Record<JointName, Vec3>; kneeAngleDeg: number } {
  // Smooth athletic controlled squat cycle (0 = standing, 1 = deep controlled squat)
  const raw = 0.5 - 0.5 * Math.cos(t * 0.95);
  const depth = Math.pow(raw, 1.15) * 0.85;
  const breath = Math.sin(t * 2.1) * 0.012;

  const footY = 0.92;
  const kneeDrop = depth * 0.06;
  const hipDrop = depth * 0.36;
  const torsoLean = depth * 0.24;

  const lAnk: Vec3 = { x: -0.21, y: footY - 0.05, z: 0.0 };
  const rAnk: Vec3 = { x: 0.21, y: footY - 0.05, z: 0.0 };

  const lKnee: Vec3 = { x: -0.25 - depth * 0.04, y: 0.44 + kneeDrop, z: 0.14 + depth * 0.26 };
  const rKnee: Vec3 = { x: 0.25 + depth * 0.04, y: 0.44 + kneeDrop, z: 0.14 + depth * 0.26 };

  const pelvisY = 0.0 + hipDrop;
  const pelvisZ = -depth * 0.22;
  const lHip: Vec3 = { x: -0.14, y: pelvisY, z: pelvisZ };
  const rHip: Vec3 = { x: 0.14, y: pelvisY, z: pelvisZ };
  const pelvis: Vec3 = { x: 0, y: pelvisY - 0.01, z: pelvisZ };

  const neckY = pelvisY - 0.54 + depth * 0.05 - breath;
  const neckZ = pelvisZ + torsoLean;
  const neck: Vec3 = { x: 0, y: neckY, z: neckZ };
  const head: Vec3 = { x: 0, y: neckY - 0.20, z: neckZ + 0.04 };

  const lSh: Vec3 = { x: -0.24, y: neckY + 0.06, z: neckZ };
  const rSh: Vec3 = { x: 0.24, y: neckY + 0.06, z: neckZ };

  // Arms raise slightly forward for balance during squat
  const armRaise = depth * 0.48;
  const lEl: Vec3 = {
    x: -0.34 + depth * 0.08,
    y: neckY + 0.30 - armRaise * 0.45,
    z: neckZ + 0.06 + armRaise * 0.45,
  };
  const rEl: Vec3 = {
    x: 0.34 - depth * 0.08,
    y: neckY + 0.30 - armRaise * 0.45,
    z: neckZ + 0.06 + armRaise * 0.45,
  };
  const lWr: Vec3 = {
    x: -0.30 + depth * 0.10,
    y: neckY + 0.52 - armRaise * 0.85,
    z: neckZ + 0.14 + armRaise * 0.90,
  };
  const rWr: Vec3 = {
    x: 0.30 - depth * 0.10,
    y: neckY + 0.52 - armRaise * 0.85,
    z: neckZ + 0.14 + armRaise * 0.90,
  };

  const lFoot: Vec3 = { x: -0.23, y: footY, z: 0.18 };
  const rFoot: Vec3 = { x: 0.23, y: footY, z: 0.18 };

  // Compute live right-knee 3D interior angle
  const v1 = { x: rHip.x - rKnee.x, y: rHip.y - rKnee.y, z: rHip.z - rKnee.z };
  const v2 = { x: rAnk.x - rKnee.x, y: rAnk.y - rKnee.y, z: rAnk.z - rKnee.z };
  const dot = v1.x * v2.x + v1.y * v2.y + v1.z * v2.z;
  const m1 = Math.hypot(v1.x, v1.y, v1.z) || 1;
  const m2 = Math.hypot(v2.x, v2.y, v2.z) || 1;
  const kneeAngleDeg = Math.round(
    (Math.acos(Math.max(-1, Math.min(1, dot / (m1 * m2)))) * 180) / Math.PI
  );

  return {
    joints: {
      head,
      neck,
      lSh,
      rSh,
      lEl,
      rEl,
      lWr,
      rWr,
      pelvis,
      lHip,
      rHip,
      lKnee,
      rKnee,
      lAnk,
      rAnk,
      lFoot,
      rFoot,
    },
    kneeAngleDeg,
  };
}

interface Biomechanics3DCardProps {
  userName?: string;
  goal?: string;
  onNavigate: (p: PageKey) => void;
}

export function Biomechanics3DCard({ userName, goal, onNavigate }: Biomechanics3DCardProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const angleRef = useRef<HTMLSpanElement | null>(null);
  const dragRef = useRef<{ active: boolean; lastX: number; lastY: number }>({
    active: false,
    lastX: 0,
    lastY: 0,
  });
  const orbitRef = useRef({ yaw: 0.42, pitch: 0.14, targetYaw: 0.42, targetPitch: 0.14 });
  const [dragging, setDragging] = useState(false);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const prefersReduced =
      typeof window !== "undefined" &&
      window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

    let rafId = 0;
    let width = 0;
    let height = 0;
    let startTs = performance.now();
    let lastAngleShown = -1;

    const resize = () => {
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = rect.width;
      height = rect.height;
      canvas.width = Math.max(1, Math.floor(width * dpr));
      canvas.height = Math.max(1, Math.floor(height * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(canvas);

    const project = (p: Vec3, yaw: number, pitch: number, cx: number, cy: number, scale: number) => {
      const cosY = Math.cos(yaw);
      const sinY = Math.sin(yaw);
      const cosP = Math.cos(pitch);
      const sinP = Math.sin(pitch);

      // Rotate Y then X
      const x1 = p.x * cosY + p.z * sinY;
      const z1 = -p.x * sinY + p.z * cosY;
      const y2 = p.y * cosP - z1 * sinP;
      const z2 = p.y * sinP + z1 * cosP;

      const camDist = 3.2;
      const persp = camDist / (camDist + z2);
      return {
        x: cx + x1 * scale * persp,
        y: cy + y2 * scale * persp,
        z: z2,
        s: persp,
      };
    };

    const draw = (now: number) => {
      const t = prefersReduced ? 0.6 : (now - startTs) / 1000;
      const orbit = orbitRef.current;

      if (!dragRef.current.active && !prefersReduced) {
        orbit.targetYaw += 0.0045;
      }
      orbit.yaw += (orbit.targetYaw - orbit.yaw) * 0.08;
      orbit.pitch += (orbit.targetPitch - orbit.pitch) * 0.08;

      ctx.clearRect(0, 0, width, height);

      const cx = width * 0.5;
      const cy = height * 0.50;
      const scale = Math.min(width, height) * 0.43;

      // Ground calibration rings (3D projected concentric ellipses)
      const groundY = 0.94;
      for (const [r, alpha, dash] of [
        [0.44, 0.34, [] as number[]],
        [0.72, 0.20, [5, 7]],
        [0.98, 0.11, [2, 8]],
      ] as Array<[number, number, number[]]>) {
        ctx.save();
        ctx.beginPath();
        ctx.setLineDash(dash);
        const steps = 64;
        for (let i = 0; i <= steps; i++) {
          const a = (i / steps) * Math.PI * 2;
          const pt = project(
            { x: Math.cos(a) * r, y: groundY, z: Math.sin(a) * r },
            orbit.yaw,
            orbit.pitch,
            cx,
            cy,
            scale
          );
          if (i === 0) ctx.moveTo(pt.x, pt.y);
          else ctx.lineTo(pt.x, pt.y);
        }
        ctx.strokeStyle = `rgba(45, 212, 191, ${alpha})`;
        ctx.lineWidth = r < 0.5 ? 1.4 : 1.0;
        ctx.stroke();
        ctx.restore();
      }

      // Ground ambient radial pool
      const centerGround = project({ x: 0, y: groundY, z: 0 }, orbit.yaw, orbit.pitch, cx, cy, scale);
      const pool = ctx.createRadialGradient(
        centerGround.x,
        centerGround.y,
        4,
        centerGround.x,
        centerGround.y,
        scale * 0.85
      );
      pool.addColorStop(0, "rgba(20, 184, 166, 0.22)");
      pool.addColorStop(0.5, "rgba(16, 185, 129, 0.06)");
      pool.addColorStop(1, "rgba(0, 0, 0, 0)");
      ctx.fillStyle = pool;
      ctx.beginPath();
      ctx.ellipse(centerGround.x, centerGround.y, scale * 0.9, scale * 0.3, 0, 0, Math.PI * 2);
      ctx.fill();

      // Compute live animated pose & project joints
      const { joints, kneeAngleDeg } = computePose(t);
      if (angleRef.current && kneeAngleDeg !== lastAngleShown) {
        lastAngleShown = kneeAngleDeg;
        angleRef.current.textContent = `${kneeAngleDeg}°`;
      }

      const proj: Record<JointName, { x: number; y: number; z: number; s: number }> = {} as Record<
        JointName,
        { x: number; y: number; z: number; s: number }
      >;
      for (const key of Object.keys(joints) as JointName[]) {
        proj[key] = project(joints[key], orbit.yaw, orbit.pitch, cx, cy, scale);
      }

      // Depth-sort bones (farther first)
      const sortedBones = [...BONES].sort((a, b) => {
        const za = (proj[a[0]].z + proj[a[1]].z) * 0.5;
        const zb = (proj[b[0]].z + proj[b[1]].z) * 0.5;
        return zb - za;
      });

      for (const [a, b, primary] of sortedBones) {
        const pa = proj[a];
        const pb = proj[b];
        const depthFade = Math.max(0.45, Math.min(1.0, ((pa.s + pb.s) * 0.5 - 0.72) * 2.1));

        // Soft outer luminous halo
        ctx.beginPath();
        ctx.moveTo(pa.x, pa.y);
        ctx.lineTo(pb.x, pb.y);
        ctx.strokeStyle = primary
          ? `rgba(45, 212, 191, ${0.28 * depthFade})`
          : `rgba(56, 189, 248, ${0.20 * depthFade})`;
        ctx.lineWidth = primary ? 7.5 : 4.5;
        ctx.lineCap = "round";
        ctx.stroke();

        // Crisp bone core vector
        const grad = ctx.createLinearGradient(pa.x, pa.y, pb.x, pb.y);
        grad.addColorStop(0, primary ? `rgba(94, 234, 212, ${0.95 * depthFade})` : `rgba(125, 211, 252, ${0.85 * depthFade})`);
        grad.addColorStop(1, primary ? `rgba(52, 211, 153, ${0.92 * depthFade})` : `rgba(45, 212, 191, ${0.8 * depthFade})`);
        ctx.beginPath();
        ctx.moveTo(pa.x, pa.y);
        ctx.lineTo(pb.x, pb.y);
        ctx.strokeStyle = grad;
        ctx.lineWidth = primary ? 2.4 : 1.7;
        ctx.stroke();
      }

      // Draw knee angle arc indicator on right knee
      const rk = proj.rKnee;
      const rh = proj.rHip;
      const ra = proj.rAnk;
      const ang1 = Math.atan2(rh.y - rk.y, rh.x - rk.x);
      const ang2 = Math.atan2(ra.y - rk.y, ra.x - rk.x);
      let diff = ang2 - ang1;
      while (diff > Math.PI) diff -= Math.PI * 2;
      while (diff < -Math.PI) diff += Math.PI * 2;
      ctx.beginPath();
      ctx.arc(rk.x, rk.y, 18 * rk.s, ang1, ang1 + diff, diff < 0);
      ctx.strokeStyle = "rgba(251, 191, 36, 0.78)";
      ctx.lineWidth = 1.6;
      ctx.stroke();

      // Head wireframe halo ring
      const hd = proj.head;
      ctx.beginPath();
      ctx.arc(hd.x, hd.y, 11.5 * hd.s, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(13, 19, 26, 0.7)";
      ctx.fill();
      ctx.strokeStyle = "rgba(94, 234, 212, 0.85)";
      ctx.lineWidth = 1.8;
      ctx.stroke();

      // Depth-sorted joint nodes
      const jointNames = (Object.keys(proj) as JointName[]).sort((a, b) => proj[b].z - proj[a].z);
      for (const name of jointNames) {
        if (name === "head") continue;
        const p = proj[name];
        const isKey = KEY_JOINTS.has(name);
        const r = (isKey ? 4.4 : 2.8) * p.s;

        // Outer glow
        const halo = ctx.createRadialGradient(p.x, p.y, 0.5, p.x, p.y, r * 3.4);
        if (name === "rKnee") {
          halo.addColorStop(0, "rgba(251, 191, 36, 0.85)");
          halo.addColorStop(1, "rgba(251, 191, 36, 0)");
        } else {
          halo.addColorStop(0, isKey ? "rgba(45, 212, 191, 0.75)" : "rgba(56, 189, 248, 0.45)");
          halo.addColorStop(1, "rgba(20, 184, 166, 0)");
        }
        ctx.fillStyle = halo;
        ctx.beginPath();
        ctx.arc(p.x, p.y, r * 3.4, 0, Math.PI * 2);
        ctx.fill();

        // Solid node core
        ctx.beginPath();
        ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
        ctx.fillStyle = name === "rKnee" ? "#fde68a" : isKey ? "#99f6e4" : "#bae6fd";
        ctx.fill();
      }

      rafId = window.requestAnimationFrame(draw);
    };

    rafId = window.requestAnimationFrame(draw);
    return () => {
      window.cancelAnimationFrame(rafId);
      ro.disconnect();
    };
  }, []);

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    dragRef.current = { active: true, lastX: e.clientX, lastY: e.clientY };
    setDragging(true);
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!dragRef.current.active) return;
    const dx = e.clientX - dragRef.current.lastX;
    const dy = e.clientY - dragRef.current.lastY;
    dragRef.current.lastX = e.clientX;
    dragRef.current.lastY = e.clientY;
    orbitRef.current.targetYaw += dx * 0.011;
    orbitRef.current.targetPitch = Math.max(
      -0.38,
      Math.min(0.62, orbitRef.current.targetPitch + dy * 0.008)
    );
  };

  const handlePointerUp = () => {
    dragRef.current.active = false;
    setDragging(false);
  };

  return (
    <div className="relative overflow-hidden rounded-3xl border border-white/[0.09] bg-gradient-to-br from-[#0b151e] via-[#0b1118] to-[#081316] shadow-[0_1px_0_0_rgba(255,255,255,0.08)_inset,0_28px_60px_-28px_rgba(0,0,0,0.95)]">
      {/* Ambient spatial background layers */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute -top-24 right-16 h-72 w-72 rounded-full bg-teal-400/[0.14] blur-[95px]"
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute -bottom-24 left-12 h-64 w-64 rounded-full bg-emerald-500/[0.10] blur-[90px]"
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 bg-grid-subtle opacity-45"
        style={{
          maskImage: "radial-gradient(ellipse 75% 80% at 72% 50%, #000 10%, transparent 80%)",
          WebkitMaskImage: "radial-gradient(ellipse 75% 80% at 72% 50%, #000 10%, transparent 80%)",
        }}
      />

      <div className="relative z-10 grid items-center gap-6 p-6 sm:p-8 lg:grid-cols-12 lg:gap-4 lg:p-9">
        {/* Left Copy & Quick Actions */}
        <div className="lg:col-span-7 space-y-5">
          <div className="inline-flex items-center gap-2 rounded-full border border-teal-400/25 bg-teal-500/10 px-3 py-1 text-[11px] font-semibold tracking-wide text-teal-200">
            <span className="relative flex h-2 w-2">
              <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-teal-400 opacity-75" />
              <span className="relative inline-flex h-2 w-2 rounded-full bg-teal-300" />
            </span>
            AYUSETU Spatial Engine &bull; Live
          </div>

          <div>
            <h1 className="font-display text-3xl font-extrabold tracking-tight text-white sm:text-4xl">
              Welcome back{userName ? `, ` : ""}
              {userName && (
                <span className="bg-gradient-to-r from-teal-300 via-emerald-300 to-cyan-200 bg-clip-text text-transparent">
                  {userName}
                </span>
              )}
            </h1>
            <p className="mt-2.5 max-w-xl text-sm leading-relaxed text-slate-400 sm:text-[15px]">
              {goal ? (
                <>
                  Active focus:{" "}
                  <span className="font-semibold text-slate-200">{goal}</span>. Launch a camera
                  session below for real-time 3D posture tracking and guided coaching.
                </>
              ) : (
                "Launch a camera session below for real-time 3D posture tracking, rep counting, and guided coaching."
              )}
            </p>
          </div>

          <div className="flex flex-wrap gap-2.5 pt-1">
            <button onClick={() => onNavigate("analyze")} className="btn-primary px-5 py-2.5">
              <Activity className="h-4 w-4" />
              Start Squat Analysis
            </button>
            <button onClick={() => onNavigate("surya")} className="btn-secondary">
              <Sun className="h-4 w-4 text-amber-400" />
              Surya Namaskar
            </button>
            <button onClick={() => onNavigate("nutrition")} className="btn-secondary">
              <Utensils className="h-4 w-4 text-teal-400" />
              Log Meal
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-x-5 gap-y-2 pt-2 text-[11px] font-medium text-slate-400">
            <span className="inline-flex items-center gap-1.5">
              <Sparkles className="h-3.5 w-3.5 text-teal-400" />
              Squat &bull; Surya Namaskar &bull; Push-Ups &bull; Bicep Curls &bull; Lunges &bull; Plank &bull; Jumping Jacks
            </span>
            <span className="inline-flex items-center gap-1.5 text-slate-500">
              <Move3d className="h-3.5 w-3.5 text-cyan-400" />
              Interactive 3D rig preview
            </span>
          </div>
        </div>

        {/* Right Interactive 3D Skeleton Canvas */}
        <div className="relative h-[260px] w-full sm:h-[290px] lg:col-span-5 lg:h-[300px]">
          <canvas
            ref={canvasRef}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerCancel={handlePointerUp}
            className={`h-full w-full touch-none select-none ${
              dragging ? "cursor-grabbing" : "cursor-grab"
            }`}
            aria-label="Interactive 3D biomechanical skeleton preview. Drag to rotate."
          />

          {/* Floating spatial HUD tags */}
          <div className="pointer-events-none absolute top-2 left-2 sm:left-4 rounded-xl border border-white/10 bg-surface-950/75 px-3 py-1.5 backdrop-blur-md shadow-lg animate-float-slow">
            <p className="text-[9px] font-semibold uppercase tracking-[0.14em] text-teal-300">
              Pose Mesh
            </p>
            <p className="font-mono text-xs font-bold text-white">33 Landmarks</p>
          </div>

          <div className="pointer-events-none absolute top-8 right-1 sm:right-2 rounded-xl border border-amber-400/25 bg-surface-950/75 px-3 py-1.5 backdrop-blur-md shadow-lg animate-float-delayed">
            <p className="text-[9px] font-semibold uppercase tracking-[0.14em] text-amber-300">
              Knee Angle
            </p>
            <span ref={angleRef} className="font-mono text-xs font-bold text-white tabular-nums">
              180°
            </span>
          </div>

          <div className="pointer-events-none absolute bottom-3 left-2 sm:left-4 rounded-xl border border-cyan-400/20 bg-surface-950/75 px-3 py-1.5 backdrop-blur-md shadow-lg">
            <p className="text-[10px] font-medium text-cyan-200">3D Joint Angles</p>
          </div>

          <div className="pointer-events-none absolute bottom-3 right-2 rounded-full border border-white/10 bg-surface-950/65 px-2.5 py-1 text-[10px] text-slate-400 backdrop-blur-sm">
            Drag to orbit
          </div>
        </div>
      </div>
    </div>
  );
}
