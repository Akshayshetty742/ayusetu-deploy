import { useState, type ReactNode } from "react";
import {
  Activity,
  Dumbbell,
  FileText,
  Flame,
  History,
  LayoutDashboard,
  Lightbulb,
  LogOut,
  Menu,
  Settings,
  Sun,
  Utensils,
  X,
} from "lucide-react";
import { BrandLogo } from "./BrandLogo";
import type { PageKey, User, UserProfile } from "../types";

interface LayoutProps {
  activePage: PageKey;
  onNavigate: (page: PageKey) => void;
  user: User;
  profile: UserProfile | null;
  onLogout: () => void;
  children: ReactNode;
}

interface NavGroup {
  label: string;
  items: Array<{ key: PageKey; label: string; icon: typeof LayoutDashboard }>;
}

const NAV_GROUPS: NavGroup[] = [
  {
    label: "Overview",
    items: [
      { key: "dashboard", label: "Dashboard", icon: LayoutDashboard },
      { key: "history", label: "Workout History", icon: History },
      { key: "reports", label: "Reports", icon: FileText },
    ],
  },
  {
    label: "Training",
    items: [
      { key: "analyze", label: "Squat Analysis", icon: Activity },
      { key: "surya", label: "Surya Namaskar", icon: Sun },
      { key: "exercises", label: "Exercises", icon: Flame },
      { key: "programs", label: "Rehab Programs", icon: Dumbbell },
    ],
  },
  {
    label: "Wellness",
    items: [
      { key: "nutrition", label: "Nutrition", icon: Utensils },
      { key: "recommendations", label: "Recommendations", icon: Lightbulb },
      { key: "settings", label: "Profile & Settings", icon: Settings },
    ],
  },
];

function getInitials(name: string, email: string): string {
  const src = (name || email).trim();
  const parts = src.split(/\s+/).filter(Boolean);
  if (parts.length >= 2) return (parts[0][0] + parts[1][0]).toUpperCase();
  return src.slice(0, 2).toUpperCase();
}

export function Layout({
  activePage,
  onNavigate,
  user,
  profile,
  onLogout,
  children,
}: LayoutProps) {
  const [drawerOpen, setDrawerOpen] = useState(false);

  const handleSelect = (key: PageKey) => {
    onNavigate(key);
    setDrawerOpen(false);
  };

  const initials = getInitials(user.full_name, user.email);

  const sidebarContent = (
    <div className="flex h-full flex-col justify-between p-4">
      <div className="space-y-6">
        <div className="flex items-center justify-between px-2 pt-1.5">
          <BrandLogo size="md" subtitle="Fitness & Recovery" />
          <button
            className="rounded-lg p-1.5 text-slate-400 transition hover:bg-surface-800 hover:text-white lg:hidden"
            onClick={() => setDrawerOpen(false)}
            aria-label="Close navigation"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <nav className="space-y-5" aria-label="Main navigation">
          {NAV_GROUPS.map((group) => (
            <div key={group.label}>
              <p className="mb-1.5 px-3 text-[10px] font-semibold uppercase tracking-[0.16em] text-slate-500">
                {group.label}
              </p>
              <div className="space-y-0.5">
                {group.items.map(({ key, label, icon: Icon }) => {
                  const active = activePage === key;
                  return (
                    <button
                      key={key}
                      onClick={() => handleSelect(key)}
                      className={`group relative flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-[13.5px] font-medium transition duration-150 ${
                        active
                          ? "bg-teal-500/[0.11] text-white ring-1 ring-inset ring-teal-400/20 shadow-[0_0_20px_-8px_rgba(20,184,166,0.45)]"
                          : "text-slate-400 hover:bg-white/[0.04] hover:text-slate-100"
                      }`}
                    >
                      {active && (
                        <span
                          aria-hidden="true"
                          className="absolute left-0 top-2 bottom-2 w-[3px] rounded-r-full bg-gradient-to-b from-teal-300 to-emerald-500 shadow-[0_0_10px_rgba(45,212,191,0.75)]"
                        />
                      )}
                      <Icon
                        className={`h-4 w-4 shrink-0 transition ${
                          active
                            ? "text-teal-300"
                            : "text-slate-500 group-hover:text-slate-300"
                        }`}
                      />
                      <span className="truncate">{label}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          ))}
        </nav>
      </div>

      {/* Refined profile chip & sign out */}
      <div className="space-y-2.5 border-t border-white/[0.07] pt-4">
        <button
          onClick={() => handleSelect("settings")}
          className="flex w-full items-center gap-3 rounded-xl border border-white/[0.06] bg-surface-950/65 p-2.5 text-left transition hover:border-white/15 hover:bg-surface-950"
        >
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-gradient-to-br from-teal-500/25 to-emerald-500/15 text-xs font-bold text-teal-200 ring-1 ring-teal-400/30">
            {initials}
          </div>
          <div className="min-w-0 flex-1">
            <p className="truncate text-xs font-semibold text-slate-100">
              {user.full_name || user.email}
            </p>
            <p className="truncate text-[11px] text-slate-500">
              {profile
                ? `${profile.experience_level} · ${profile.target_weekly_workouts}x/wk`
                : user.email}
            </p>
          </div>
        </button>

        <button
          onClick={onLogout}
          className="flex w-full items-center justify-center gap-2 rounded-xl border border-white/[0.07] bg-white/[0.02] px-3 py-2 text-xs font-medium text-slate-400 transition hover:border-rose-500/30 hover:bg-rose-500/10 hover:text-rose-200"
        >
          <LogOut className="h-3.5 w-3.5" />
          Sign Out
        </button>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen flex bg-surface-950 text-slate-100">
      {/* Desktop sidebar */}
      <aside className="hidden lg:flex lg:w-[264px] lg:flex-col lg:fixed lg:inset-y-0 border-r border-white/[0.07] bg-surface-900/95 backdrop-blur-xl">
        {sidebarContent}
      </aside>

      {/* Mobile drawer */}
      {drawerOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-black/75 backdrop-blur-sm"
            onClick={() => setDrawerOpen(false)}
          />
          <aside className="relative z-10 w-72 max-w-[85vw] border-r border-white/10 bg-surface-900 shadow-2xl">
            {sidebarContent}
          </aside>
        </div>
      )}

      {/* Main content area */}
      <div className="flex flex-1 flex-col lg:pl-[264px]">
        <header className="sticky top-0 z-30 flex h-14 items-center justify-between border-b border-white/[0.07] bg-surface-950/85 px-4 backdrop-blur-xl lg:hidden">
          <button
            onClick={() => setDrawerOpen(true)}
            className="rounded-lg p-2 text-slate-300 transition hover:bg-white/[0.06]"
            aria-label="Open menu"
          >
            <Menu className="h-5 w-5" />
          </button>
          <BrandLogo size="sm" showSubtitle={false} />
          <div className="w-9" />
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 px-5 py-6 sm:px-8 sm:py-8 lg:px-10 lg:py-9">
          {children}
        </main>
      </div>
    </div>
  );
}
