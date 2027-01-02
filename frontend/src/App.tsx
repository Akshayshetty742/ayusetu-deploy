import { useEffect, useState } from "react";
import { Loader2 } from "lucide-react";
import { apiRequest, ApiError } from "./api";
import { Layout } from "./components/Layout";
import { AuthPage } from "./pages/AuthPage";
import { DashboardPage } from "./pages/DashboardPage";
import { ExercisesPage } from "./pages/ExercisesPage";
import { HistoryPage } from "./pages/HistoryPage";
import { NutritionPage } from "./pages/NutritionPage";
import { ProgramsPage } from "./pages/ProgramsPage";
import { RecommendationsPage } from "./pages/RecommendationsPage";
import { ReportsPage } from "./pages/ReportsPage";
import { SettingsPage } from "./pages/SettingsPage";
import { SquatAnalysisPage } from "./pages/SquatAnalysisPage";
import { SuryaNamaskarPage } from "./pages/SuryaNamaskarPage";
import type { AuthMeResponse, PageKey, User, UserProfile } from "./types";

export default function App() {
  const [checkingAuth, setCheckingAuth] = useState(true);
  const [user, setUser] = useState<User | null>(null);
  const [profile, setProfile] = useState<UserProfile | null>(null);
  const [activePage, setActivePage] = useState<PageKey>("dashboard");

  const fetchMe = async (): Promise<boolean> => {
    try {
      const me = await apiRequest<AuthMeResponse>("/api/auth/me");
      if (!me?.user || typeof me.user.id !== "number" || !me.user.email) {
        setUser(null);
        setProfile(null);
        return false;
      }
      setUser(me.user);
      setProfile(me.profile);
      return true;
    } catch {
      setUser(null);
      setProfile(null);
      return false;
    } finally {
      setCheckingAuth(false);
    }
  };

  useEffect(() => {
    fetchMe();
  }, []);

  const handleLogout = async () => {
    try {
      await apiRequest("/api/auth/logout", { method: "POST" });
    } catch {
      // ignore
    }
    setUser(null);
    setProfile(null);
    setActivePage("dashboard");
  };

  if (checkingAuth) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-surface-950 text-slate-400">
        <Loader2 className="mr-2 h-5 w-5 animate-spin text-teal-400" />
        Initializing AYUSETU...
      </div>
    );
  }

  if (!user) {
    return (
      <AuthPage
        onAuthenticated={async (_u, mode) => {
          const verified = await fetchMe();
          if (!verified) {
            throw new ApiError(
              mode === "register"
                ? "Account was created, but your browser did not store the session cookie. Please allow cookies for this site and try signing in."
                : "Credentials accepted, but your browser did not store the session cookie. Please allow cookies for this site and try again.",
              401
            );
          }
          setActivePage("dashboard");
        }}
      />
    );
  }

  return (
    <Layout
      activePage={activePage}
      onNavigate={setActivePage}
      user={user}
      profile={profile}
      onLogout={handleLogout}
    >
      {activePage === "dashboard" && <DashboardPage onNavigate={setActivePage} />}
      {activePage === "analyze" && (
        <SquatAnalysisPage defaultVoice={Boolean(profile?.voice_enabled ?? true)} />
      )}
      {activePage === "surya" && (
        <SuryaNamaskarPage defaultVoice={Boolean(profile?.voice_enabled ?? true)} />
      )}
      {activePage === "exercises" && (
        <ExercisesPage
          defaultVoice={Boolean(profile?.voice_enabled ?? true)}
          onNavigate={setActivePage}
        />
      )}
      {activePage === "history" && <HistoryPage />}
      {activePage === "reports" && <ReportsPage />}
      {activePage === "programs" && <ProgramsPage onNavigate={setActivePage} />}
      {activePage === "nutrition" && <NutritionPage profile={profile} />}
      {activePage === "recommendations" && <RecommendationsPage />}
      {activePage === "settings" && (
        <SettingsPage onProfileSaved={setProfile} onLogout={handleLogout} />
      )}
    </Layout>
  );
}
