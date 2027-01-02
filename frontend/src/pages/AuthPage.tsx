import { useState, type FormEvent } from "react";
import {
  Activity,
  ArrowRight,
  Eye,
  EyeOff,
  Loader2,
  Lock,
  Mail,
  ShieldCheck,
  Sun,
  TrendingUp,
  User as UserIcon,
} from "lucide-react";
import { apiRequest, ApiError } from "../api";
import { AppDownloadBanner } from "../components/AppDownloadBanner";
import { BrandLogo } from "../components/BrandLogo";
import type { User } from "../types";

interface AuthPageProps {
  onAuthenticated: (user: User, mode: "login" | "register") => Promise<void>;
}

const FEATURES = [
  {
    icon: Activity,
    title: "Live AI Squat Analysis",
    desc: "Instant depth, tempo, and alignment feedback powered by your camera or uploaded clips.",
  },
  {
    icon: Sun,
    title: "12-Pose Surya Namaskar",
    desc: "Guided step-by-step sequence tracking with gentle hold cues and posture reminders.",
  },
  {
    icon: TrendingUp,
    title: "Personalized Progress",
    desc: "Structured routines, session history, nutrition logs, and clear coaching insights in one view.",
  },
];

export function AuthPage({ onAuthenticated }: AuthPageProps) {
  const [mode, setMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [fullName, setFullName] = useState("");
  const [showPw, setShowPw] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const switchMode = (next: "login" | "register") => {
    if (loading || next === mode) return;
    setMode(next);
    setError(null);
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (loading) return;
    setError(null);

    const normalizedEmail = email.trim().toLowerCase();
    if (!normalizedEmail || !/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(normalizedEmail)) {
      setError("Please enter a valid email address.");
      return;
    }
    if (mode === "login" && !password) {
      setError("Please enter your password.");
      return;
    }
    if (mode === "register" && password.length < 8) {
      setError("Password must be at least 8 characters long.");
      return;
    }
    if (mode === "register" && new TextEncoder().encode(password).length > 72) {
      setError("Password must not exceed 72 bytes.");
      return;
    }

    setLoading(true);
    try {
      const endpoint = mode === "login" ? "/api/auth/login" : "/api/auth/register";
      const payload =
        mode === "login"
          ? { email: normalizedEmail, password }
          : { email: normalizedEmail, password, full_name: fullName.trim() };

      const data = await apiRequest<{ user?: User; expires_at?: string }>(endpoint, {
        method: "POST",
        body: JSON.stringify(payload),
      });

      if (
        !data?.user ||
        typeof data.user.id !== "number" ||
        !data.user.email ||
        !data.expires_at
      ) {
        throw new ApiError(
          "Server did not return a valid authenticated session. Please try again.",
          500
        );
      }

      await onAuthenticated(data.user, mode);
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.message);
      } else if (err instanceof Error && err.message) {
        setError(`Network error: ${err.message}`);
      } else {
        setError("Authentication failed. Please try again.");
      }
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen w-full grid bg-surface-950 lg:grid-cols-12">
      {/* Left Full-Bleed Showcase Panel */}
      <section className="relative hidden lg:col-span-7 lg:flex lg:flex-col lg:justify-between overflow-hidden px-12 py-12 xl:px-16 xl:py-14">
        {/* Ambient radial glow + subtle masked geometric grid */}
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 bg-grid-subtle opacity-60"
          style={{
            maskImage:
              "radial-gradient(ellipse 85% 75% at 35% 40%, #000 18%, transparent 78%)",
            WebkitMaskImage:
              "radial-gradient(ellipse 85% 75% at 35% 40%, #000 18%, transparent 78%)",
          }}
        />
        <div
          aria-hidden="true"
          className="pointer-events-none absolute -top-28 -left-24 h-[34rem] w-[34rem] rounded-full bg-teal-500/[0.13] blur-[110px]"
        />
        <div
          aria-hidden="true"
          className="pointer-events-none absolute -bottom-32 right-0 h-[28rem] w-[28rem] rounded-full bg-emerald-500/[0.09] blur-[120px]"
        />

        {/* Top Brand Header */}
        <div className="relative z-10 flex items-center justify-between">
          <BrandLogo size="lg" />
          <span className="inline-flex items-center gap-2 rounded-full border border-white/10 bg-white/[0.04] px-3.5 py-1.5 text-[11px] font-medium tracking-wide text-slate-300 backdrop-blur-sm">
            <span className="h-1.5 w-1.5 rounded-full bg-teal-400 shadow-[0_0_8px_rgba(45,212,191,0.9)]" />
            Camera-Powered Coaching
          </span>
        </div>

        {/* Center Hero Copy & Feature Highlights */}
        <div className="relative z-10 my-auto py-12 max-w-2xl">
          <h1 className="font-display text-4xl font-extrabold tracking-tight text-white leading-[1.08] xl:text-5xl">
            Move better.
            <br />
            Train smarter.
            <br />
            <span className="bg-gradient-to-r from-teal-300 via-emerald-300 to-cyan-200 bg-clip-text text-transparent">
              Track every rep.
            </span>
          </h1>

          <p className="mt-6 max-w-xl text-base leading-relaxed text-slate-400 xl:text-[17px]">
            Your intelligent companion for guided strength training, mindful movement flows, and
            sustainable recovery — delivering real-time posture feedback right from your screen.
          </p>

          <div className="mt-10 grid gap-3.5">
            {FEATURES.map(({ icon: Icon, title, desc }) => (
              <div
                key={title}
                className="group flex items-start gap-4 rounded-2xl border border-white/[0.07] bg-white/[0.025] p-4 backdrop-blur-md transition duration-200 hover:border-teal-400/25 hover:bg-white/[0.04]"
              >
                <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-teal-500/10 ring-1 ring-teal-400/25 text-teal-300 transition group-hover:bg-teal-500/15 group-hover:ring-teal-300/40">
                  <Icon className="h-5 w-5" />
                </div>
                <div className="min-w-0">
                  <h2 className="text-sm font-semibold text-white">{title}</h2>
                  <p className="mt-0.5 text-[13px] leading-relaxed text-slate-400">{desc}</p>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Bottom Privacy Reassurance */}
        <div className="relative z-10 flex items-center justify-between border-t border-white/[0.07] pt-6 text-xs text-slate-400">
          <div className="flex items-center gap-2.5">
            <ShieldCheck className="h-4 w-4 text-teal-400 shrink-0" />
            <span>Private by design &mdash; uploaded videos are never stored after analysis.</span>
          </div>
          <span className="hidden xl:inline text-[11px] text-slate-500">
            Squats &bull; Surya Namaskar &bull; Push-Ups &bull; Bicep Curls &bull; Lunges &bull; Plank &bull; Jumping Jacks
          </span>
        </div>
      </section>

      {/* Right Authentication Form Panel */}
      <section className="relative flex min-h-screen flex-col justify-between bg-surface-900/75 px-6 py-8 sm:px-10 lg:col-span-5 lg:border-l lg:border-white/[0.08] lg:px-12 xl:px-16">
        {/* Subtle mobile ambient glow */}
        <div
          aria-hidden="true"
          className="pointer-events-none absolute top-0 left-1/2 -translate-x-1/2 h-64 w-80 rounded-full bg-teal-500/[0.1] blur-[90px] lg:hidden"
        />

        {/* Mobile brand header */}
        <div className="relative z-10 lg:hidden">
          <BrandLogo size="md" />
          <p className="mt-5 font-display text-2xl font-bold tracking-tight text-white">
            Move better. Train smarter.
          </p>
          <p className="mt-1.5 text-sm text-slate-400">
            Real-time form feedback, guided flows, and progress tracking.
          </p>
        </div>

        {/* Centered elevated form container */}
        <div className="relative z-10 mx-auto my-auto w-full max-w-md py-10 lg:py-0">
          <div>
            <h2 className="font-display text-2xl font-bold tracking-tight text-white sm:text-[26px]">
              {mode === "login" ? "Welcome back" : "Create your account"}
            </h2>
            <p className="mt-1.5 text-sm text-slate-400">
              {mode === "login"
                ? "Sign in to continue your workouts and review past sessions."
                : "Set up your profile to start tracking reps, flows, and recovery."}
            </p>
          </div>

          {/* Segmented Mode Toggle */}
          <div className="mt-7 grid grid-cols-2 gap-1 rounded-xl border border-white/[0.08] bg-surface-950/80 p-1">
            <button
              type="button"
              onClick={() => switchMode("login")}
              className={`rounded-lg py-2.5 text-xs font-semibold transition duration-200 ${
                mode === "login"
                  ? "bg-surface-800 text-white shadow-sm ring-1 ring-white/10"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Sign In
            </button>
            <button
              type="button"
              onClick={() => switchMode("register")}
              className={`rounded-lg py-2.5 text-xs font-semibold transition duration-200 ${
                mode === "register"
                  ? "bg-surface-800 text-white shadow-sm ring-1 ring-white/10"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Create Account
            </button>
          </div>

          <form onSubmit={handleSubmit} className="mt-6 space-y-5" noValidate>
            {mode === "register" && (
              <div>
                <label className="label-dark" htmlFor="full-name">
                  Full Name
                </label>
                <div className="relative">
                  <UserIcon className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-500" />
                  <input
                    id="full-name"
                    type="text"
                    autoComplete="name"
                    className="input-dark pl-10"
                    placeholder="Your name"
                    value={fullName}
                    onChange={(e) => setFullName(e.target.value)}
                  />
                </div>
              </div>
            )}

            <div>
              <label className="label-dark" htmlFor="email">
                Email Address
              </label>
              <div className="relative">
                <Mail className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-500" />
                <input
                  id="email"
                  type="email"
                  autoComplete="email"
                  required
                  className="input-dark pl-10"
                  placeholder="you@example.com"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                />
              </div>
            </div>

            <div>
              <label className="label-dark" htmlFor="password">
                Password
              </label>
              <div className="relative">
                <Lock className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-500" />
                <input
                  id="password"
                  type={showPw ? "text" : "password"}
                  autoComplete={mode === "login" ? "current-password" : "new-password"}
                  required
                  className="input-dark pl-10 pr-11"
                  placeholder={mode === "register" ? "At least 8 characters" : "Enter your password"}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                />
                <button
                  type="button"
                  onClick={() => setShowPw((v) => !v)}
                  className="absolute right-3 top-1/2 -translate-y-1/2 rounded-md p-1 text-slate-500 transition hover:text-slate-300"
                  aria-label={showPw ? "Hide password" : "Show password"}
                >
                  {showPw ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                </button>
              </div>
            </div>

            {error && (
              <div
                role="alert"
                className="rounded-xl border border-rose-500/35 bg-rose-500/10 px-4 py-3 text-xs font-medium text-rose-200"
              >
                {error}
              </div>
            )}

            <button type="submit" disabled={loading} className="btn-primary w-full py-3.5 text-[14px]">
              {loading ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <>
                  <span>{mode === "login" ? "Sign In" : "Create Account"}</span>
                  <ArrowRight className="h-4 w-4" />
                </>
              )}
            </button>
          </form>

          <p className="mt-6 text-center text-xs text-slate-500">
            {mode === "login" ? "New to AYUSETU? " : "Already have an account? "}
            <button
              type="button"
              onClick={() => switchMode(mode === "login" ? "register" : "login")}
              className="font-semibold text-teal-400 transition hover:text-teal-300"
            >
              {mode === "login" ? "Create an account" : "Sign in"}
            </button>
          </p>

          <AppDownloadBanner />
        </div>

        {/* Subtle, unobtrusive research disclaimer micro-caption */}
        <footer className="relative z-10 mx-auto w-full max-w-md pt-6 lg:pt-0 text-center">
          <p className="text-[11px] leading-relaxed text-slate-500/90">
            Wellness &amp; research fitness tool. Exercise scores and nutrition tracking are for
            general guidance only and do not constitute medical or clinical advice.
          </p>
        </footer>
      </section>
    </div>
  );
}
