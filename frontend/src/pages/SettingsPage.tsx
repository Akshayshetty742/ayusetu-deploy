import { useEffect, useState, type FormEvent } from "react";
import { Camera, Check, Loader2, LogOut, Save, Settings, ShieldCheck, Trash2 } from "lucide-react";
import { apiRequest } from "../api";
import type { UserProfile } from "../types";

interface SettingsPageProps {
  onProfileSaved: (p: UserProfile) => void;
  onLogout: () => void;
}

const PRETTY_LABEL: Record<string, string> = {
  squat: "Squats",
  surya_namaskar: "Surya Namaskar",
  pushups: "Push-Ups",
  bicep_curls: "Bicep Curls",
  lunges: "Lunges",
  plank: "Plank",
  jumping_jacks: "Jumping Jacks",
  bodyweight: "Bodyweight",
  mat: "Yoga Mat",
  resistance_bands: "Resistance Bands",
  dumbbells: "Dumbbells",
  chair: "Chair",
};

export function SettingsPage({ onProfileSaved, onLogout }: SettingsPageProps) {
  const [profile, setProfile] = useState<UserProfile | null>(null);
  const [goals, setGoals] = useState<string[]>([]);
  const [levels, setLevels] = useState<string[]>([]);
  const [validExercises, setValidExercises] = useState<string[]>([
    "squat",
    "surya_namaskar",
    "pushups",
    "bicep_curls",
    "lunges",
    "plank",
    "jumping_jacks",
  ]);
  const [validEquipment, setValidEquipment] = useState<string[]>([
    "bodyweight",
    "mat",
    "resistance_bands",
    "dumbbells",
    "chair",
  ]);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [savedBanner, setSavedBanner] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [cameras, setCameras] = useState<MediaDeviceInfo[]>([]);
  const [selectedCameraId, setSelectedCameraId] = useState<string>(
    () => (typeof window !== "undefined" ? window.localStorage.getItem("ayusetu_camera_id") || "" : "")
  );
  const [privacyMsg, setPrivacyMsg] = useState<string | null>(null);
  const [confirmClear, setConfirmClear] = useState(false);
  const [confirmDeleteAccount, setConfirmDeleteAccount] = useState(false);

  useEffect(() => {
    if (typeof navigator !== "undefined" && navigator.mediaDevices?.enumerateDevices) {
      navigator.mediaDevices
        .enumerateDevices()
        .then((devs) => setCameras(devs.filter((d) => d.kind === "videoinput")))
        .catch(() => setCameras([]));
    }
  }, []);

  const handleCameraChange = (id: string) => {
    setSelectedCameraId(id);
    if (typeof window !== "undefined") {
      if (id) window.localStorage.setItem("ayusetu_camera_id", id);
      else window.localStorage.removeItem("ayusetu_camera_id");
    }
  };

  const handleClearHistory = async () => {
    setError(null);
    setPrivacyMsg(null);
    try {
      const res = await apiRequest<{ deleted_sessions: number }>("/api/sessions?confirm=true", {
        method: "DELETE",
      });
      setConfirmClear(false);
      setPrivacyMsg(`Cleared ${res.deleted_sessions} workout session(s) from your account.`);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to clear workout history.");
    }
  };

  const handleDeleteAccount = async () => {
    setError(null);
    try {
      await apiRequest("/api/account?confirm=true", { method: "DELETE" });
      setConfirmDeleteAccount(false);
      onLogout();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to delete account.");
    }
  };

  useEffect(() => {
    apiRequest<{
      profile: UserProfile;
      valid_goals: string[];
      valid_experience_levels: string[];
      valid_exercises?: string[];
      valid_equipment?: string[];
    }>("/api/profile")
      .then((d) => {
        setProfile({
          ...d.profile,
          preferred_exercises: d.profile.preferred_exercises ?? ["squat", "surya_namaskar"],
          available_equipment: d.profile.available_equipment ?? ["bodyweight"],
          limitations: d.profile.limitations ?? "",
        });
        setGoals(d.valid_goals);
        setLevels(d.valid_experience_levels);
        if (d.valid_exercises) setValidExercises(d.valid_exercises);
        if (d.valid_equipment) setValidEquipment(d.valid_equipment);
      })
      .catch((e) => setError(e instanceof Error ? e.message : "Failed to load profile."))
      .finally(() => setLoading(false));
  }, []);

  const toggleItem = (
    field: "preferred_exercises" | "available_equipment",
    value: string
  ) => {
    if (!profile) return;
    const cur = new Set(profile[field] ?? []);
    if (cur.has(value)) {
      if (cur.size > 1) cur.delete(value);
    } else {
      cur.add(value);
    }
    setProfile({ ...profile, [field]: Array.from(cur) });
  };

  const handleSave = async (e: FormEvent) => {
    e.preventDefault();
    if (!profile) return;
    setSaving(true);
    setSavedBanner(false);
    setError(null);
    try {
      const res = await apiRequest<{ profile: UserProfile }>("/api/profile", {
        method: "PUT",
        body: JSON.stringify({
          goal: profile.goal,
          experience_level: profile.experience_level,
          target_weekly_workouts: Number(profile.target_weekly_workouts),
          daily_calorie_target: Number(profile.daily_calorie_target),
          daily_protein_target: Number(profile.daily_protein_target),
          units: profile.units,
          voice_enabled: Boolean(profile.voice_enabled),
          notes: profile.notes || "",
          age: profile.age !== null && profile.age !== undefined && String(profile.age) !== "" ? Number(profile.age) : null,
          height_cm: profile.height_cm !== null && profile.height_cm !== undefined && String(profile.height_cm) !== "" ? Number(profile.height_cm) : null,
          weight_kg: profile.weight_kg !== null && profile.weight_kg !== undefined && String(profile.weight_kg) !== "" ? Number(profile.weight_kg) : null,
          preferred_exercises: profile.preferred_exercises ?? ["squat", "surya_namaskar"],
          available_equipment: profile.available_equipment ?? ["bodyweight"],
          limitations: profile.limitations || "",
        }),
      });
      setProfile(res.profile);
      onProfileSaved(res.profile);
      setSavedBanner(true);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to save profile.");
    } finally {
      setSaving(false);
    }
  };

  if (loading || !profile) {
    return (
      <div className="flex h-48 items-center justify-center text-slate-400">
        <Loader2 className="mr-2 h-5 w-5 animate-spin text-teal-400" />
        Loading profile...
      </div>
    );
  }

  return (
    <div className="space-y-6 max-w-3xl animate-fade-in-up">
      <div className="flex items-center gap-3">
        <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-teal-500/12 ring-1 ring-teal-400/25">
          <Settings className="h-5 w-5 text-teal-300" />
        </div>
        <div>
          <h1 className="font-display text-2xl font-bold tracking-tight text-white">
            Profile &amp; Settings
          </h1>
          <p className="text-sm text-slate-400">
            Customize body metrics, goals, equipment, limitations, and coaching preferences.
          </p>
        </div>
      </div>

      <form onSubmit={handleSave} className="glass-card rounded-3xl p-6 sm:p-7 space-y-6">
        {/* Goals & targets */}
        <div className="grid gap-4 sm:grid-cols-2">
          <div>
            <label className="label-dark">Primary Goal</label>
            <select
              value={profile.goal}
              onChange={(e) => setProfile({ ...profile, goal: e.target.value })}
              className="input-dark"
            >
              {goals.map((g) => (
                <option key={g} value={g}>
                  {g}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="label-dark">Experience Level</label>
            <select
              value={profile.experience_level}
              onChange={(e) => setProfile({ ...profile, experience_level: e.target.value })}
              className="input-dark"
            >
              {levels.map((lv) => (
                <option key={lv} value={lv}>
                  {lv}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="label-dark">Weekly Workouts Target</label>
            <input
              type="number"
              min={1}
              max={14}
              value={profile.target_weekly_workouts}
              onChange={(e) =>
                setProfile({ ...profile, target_weekly_workouts: Number(e.target.value) })
              }
              className="input-dark font-mono"
            />
          </div>
          <div>
            <label className="label-dark">Units</label>
            <select
              value={profile.units}
              onChange={(e) =>
                setProfile({ ...profile, units: e.target.value as "metric" | "imperial" })
              }
              className="input-dark"
            >
              <option value="metric">Metric</option>
              <option value="imperial">Imperial</option>
            </select>
          </div>
          <div>
            <label className="label-dark">Daily Calorie Target</label>
            <input
              type="number"
              min={800}
              max={10000}
              value={profile.daily_calorie_target}
              onChange={(e) =>
                setProfile({ ...profile, daily_calorie_target: Number(e.target.value) })
              }
              className="input-dark font-mono"
            />
          </div>
          <div>
            <label className="label-dark">Daily Protein Target (g)</label>
            <input
              type="number"
              min={0}
              max={500}
              step="any"
              value={profile.daily_protein_target}
              onChange={(e) =>
                setProfile({ ...profile, daily_protein_target: Number(e.target.value) })
              }
              className="input-dark font-mono"
            />
          </div>
        </div>

        {/* Extended body metrics */}
        <div className="border-t border-white/[0.07] pt-5">
          <p className="mb-3 text-[11px] font-semibold uppercase tracking-[0.14em] text-teal-300/90">
            Body Metrics (Optional)
          </p>
          <div className="grid gap-4 sm:grid-cols-3">
            <div>
              <label className="label-dark">Age (years)</label>
              <input
                type="number"
                min={10}
                max={110}
                placeholder="22"
                value={profile.age ?? ""}
                onChange={(e) =>
                  setProfile({
                    ...profile,
                    age: e.target.value === "" ? null : Number(e.target.value),
                  })
                }
                className="input-dark font-mono"
              />
            </div>
            <div>
              <label className="label-dark">Height (cm)</label>
              <input
                type="number"
                min={80}
                max={260}
                step="any"
                placeholder="172"
                value={profile.height_cm ?? ""}
                onChange={(e) =>
                  setProfile({
                    ...profile,
                    height_cm: e.target.value === "" ? null : Number(e.target.value),
                  })
                }
                className="input-dark font-mono"
              />
            </div>
            <div>
              <label className="label-dark">Weight (kg)</label>
              <input
                type="number"
                min={20}
                max={350}
                step="any"
                placeholder="68"
                value={profile.weight_kg ?? ""}
                onChange={(e) =>
                  setProfile({
                    ...profile,
                    weight_kg: e.target.value === "" ? null : Number(e.target.value),
                  })
                }
                className="input-dark font-mono"
              />
            </div>
          </div>
        </div>

        {/* Preferences & Equipment */}
        <div className="space-y-4 border-t border-white/[0.07] pt-5">
          <div>
            <p className="label-dark">Preferred Exercises</p>
            <div className="flex flex-wrap gap-2">
              {validExercises.map((ex) => {
                const selected = (profile.preferred_exercises ?? []).includes(ex);
                return (
                  <button
                    key={ex}
                    type="button"
                    onClick={() => toggleItem("preferred_exercises", ex)}
                    className={`rounded-xl border px-3.5 py-2 text-xs font-semibold transition ${
                      selected
                        ? "border-teal-400/45 bg-teal-500/15 text-teal-200 shadow-[0_0_14px_-6px_rgba(45,212,191,0.5)]"
                        : "border-white/10 bg-surface-950/60 text-slate-400 hover:text-white"
                    }`}
                  >
                    {PRETTY_LABEL[ex] || ex}
                  </button>
                );
              })}
            </div>
          </div>

          <div>
            <p className="label-dark">Available Equipment</p>
            <div className="flex flex-wrap gap-2">
              {validEquipment.map((eq) => {
                const selected = (profile.available_equipment ?? []).includes(eq);
                return (
                  <button
                    key={eq}
                    type="button"
                    onClick={() => toggleItem("available_equipment", eq)}
                    className={`rounded-xl border px-3.5 py-2 text-xs font-semibold transition ${
                      selected
                        ? "border-emerald-400/45 bg-emerald-500/15 text-emerald-200"
                        : "border-white/10 bg-surface-950/60 text-slate-400 hover:text-white"
                    }`}
                  >
                    {PRETTY_LABEL[eq] || eq}
                  </button>
                );
              })}
            </div>
          </div>

          <div>
            <label className="label-dark">Injuries / Movement Limitations</label>
            <textarea
              rows={2}
              value={profile.limitations || ""}
              onChange={(e) => setProfile({ ...profile, limitations: e.target.value })}
              placeholder="e.g. mild right knee discomfort, lower back stiffness, wrist sensitivity..."
              className="input-dark"
            />
            <p className="mt-1.5 text-[11px] text-slate-500">
              Used by the recommendation engine to avoid suggesting conflicting movements.
            </p>
          </div>
        </div>

        <label className="flex items-center gap-3 rounded-2xl border border-white/[0.08] bg-surface-950/65 px-4 py-3.5 text-sm text-slate-200 cursor-pointer transition hover:border-white/15">
          <input
            type="checkbox"
            checked={Boolean(profile.voice_enabled)}
            onChange={(e) => setProfile({ ...profile, voice_enabled: e.target.checked })}
            className="h-4 w-4 accent-teal-500"
          />
          Enable browser Web Speech voice coaching during live webcam sessions
        </label>

        <div>
          <label className="label-dark">Personal / Mobility Notes</label>
          <textarea
            rows={2}
            value={profile.notes || ""}
            onChange={(e) => setProfile({ ...profile, notes: e.target.value })}
            placeholder="Optional general training notes..."
            className="input-dark"
          />
        </div>

        {error && (
          <div className="rounded-xl border border-rose-500/35 bg-rose-500/10 px-4 py-2.5 text-xs text-rose-200">
            {error}
          </div>
        )}
        {savedBanner && (
          <div className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-400/35 bg-emerald-500/10 px-4 py-2 text-xs text-emerald-200">
            <Check className="h-4 w-4" />
            Profile saved successfully.
          </div>
        )}

        <div className="flex flex-wrap items-center justify-between gap-3 pt-3 border-t border-white/[0.07]">
          <button type="submit" disabled={saving} className="btn-primary">
            <Save className="h-4 w-4" />
            {saving ? "Saving..." : "Save Changes"}
          </button>
          <button type="button" onClick={onLogout} className="btn-danger">
            <LogOut className="h-4 w-4" />
            Sign Out
          </button>
        </div>
      </form>

      {/* Camera Device Selector */}
      <div className="glass-card rounded-3xl p-6 space-y-3">
        <div className="flex items-center gap-2">
          <Camera className="h-4 w-4 text-teal-400" />
          <h2 className="font-display text-sm font-bold text-white">Camera Device</h2>
        </div>
        <select
          value={selectedCameraId}
          onChange={(e) => handleCameraChange(e.target.value)}
          className="input-dark"
        >
          <option value="">System Default Camera</option>
          {cameras.map((cam, idx) => (
            <option key={cam.deviceId || idx} value={cam.deviceId}>
              {cam.label || `Camera ${idx + 1}`}
            </option>
          ))}
        </select>
        <p className="text-[11px] text-slate-500">
          Saved locally in your browser and automatically used by all 7 live exercise cameras.
        </p>
      </div>

      {/* Privacy & Data Controls */}
      <div className="glass-card rounded-3xl p-6 space-y-4">
        <div className="flex items-center gap-2">
          <ShieldCheck className="h-4 w-4 text-emerald-400" />
          <h2 className="font-display text-sm font-bold text-white">Privacy &amp; Stored Data</h2>
        </div>
        <p className="text-xs leading-relaxed text-slate-400">
          AYUSETU stores only your account profile, derived rep/pose metrics, session notes,
          nutrition logs, and recommendation history inside a local SQLite database.{" "}
          <strong className="text-slate-200">
            Raw webcam streams and uploaded video files are never retained after processing.
          </strong>
        </p>

        {privacyMsg && (
          <div className="rounded-xl border border-emerald-400/35 bg-emerald-500/10 px-4 py-2 text-xs text-emerald-200">
            {privacyMsg}
          </div>
        )}

        <div className="flex flex-wrap gap-3 pt-1">
          {!confirmClear ? (
            <button type="button" onClick={() => setConfirmClear(true)} className="btn-secondary text-xs">
              <Trash2 className="h-3.5 w-3.5 text-amber-400" />
              Clear Workout History
            </button>
          ) : (
            <div className="flex items-center gap-2 rounded-xl border border-amber-400/35 bg-amber-500/10 px-3 py-2 text-xs text-amber-100">
              <span>Clear all sessions?</span>
              <button onClick={handleClearHistory} className="font-bold text-amber-300 hover:underline">
                Confirm
              </button>
              <button onClick={() => setConfirmClear(false)} className="text-slate-400 hover:text-white">
                Cancel
              </button>
            </div>
          )}

          {!confirmDeleteAccount ? (
            <button
              type="button"
              onClick={() => setConfirmDeleteAccount(true)}
              className="btn-danger text-xs"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Delete Account
            </button>
          ) : (
            <div className="flex items-center gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-100">
              <span>Permanently delete account &amp; all data?</span>
              <button onClick={handleDeleteAccount} className="font-bold text-rose-300 hover:underline">
                Delete Forever
              </button>
              <button onClick={() => setConfirmDeleteAccount(false)} className="text-slate-400 hover:text-white">
                Cancel
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
