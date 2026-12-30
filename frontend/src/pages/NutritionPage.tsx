import { useCallback, useEffect, useState, type FormEvent } from "react";
import { CalendarDays, Loader2, Plus, Sparkles, Trash2, Utensils } from "lucide-react";
import { apiRequest } from "../api";
import { RadialProgressRing } from "../components/RadialProgressRing";
import { WellnessDisclaimerBanner } from "../components/ResearchBadge";
import type {
  MealType,
  NutritionHistoryResponse,
  NutritionLog,
  NutritionResponse,
  NutritionSuggestionsResponse,
  UserProfile,
} from "../types";

const MEAL_TYPE_OPTIONS: Array<{ key: MealType; label: string; badge: string }> = [
  { key: "breakfast", label: "Breakfast", badge: "border-amber-400/30 bg-amber-500/10 text-amber-200" },
  { key: "lunch", label: "Lunch", badge: "border-teal-400/30 bg-teal-500/10 text-teal-200" },
  { key: "dinner", label: "Dinner", badge: "border-cyan-400/30 bg-cyan-500/10 text-cyan-200" },
  { key: "snack", label: "Snack", badge: "border-emerald-400/30 bg-emerald-500/10 text-emerald-200" },
];

function getLocalDateString(): string {
  const now = new Date();
  const y = now.getFullYear();
  const m = String(now.getMonth() + 1).padStart(2, "0");
  const d = String(now.getDate()).padStart(2, "0");
  return `${y}-${m}-${d}`;
}

export function NutritionPage({ profile }: { profile: UserProfile | null }) {
  const today = getLocalDateString();
  const [date, setDate] = useState(today);
  const [logs, setLogs] = useState<NutritionLog[]>([]);
  const [totals, setTotals] = useState({ calories: 0, protein_g: 0, carbs_g: 0, fat_g: 0 });
  const [byMealType, setByMealType] = useState<Record<MealType, number>>({
    breakfast: 0,
    lunch: 0,
    dinner: 0,
    snack: 0,
  });
  const [historyData, setHistoryData] = useState<NutritionHistoryResponse | null>(null);
  const [suggestionsData, setSuggestionsData] = useState<NutritionSuggestionsResponse | null>(null);
  const [disclaimer, setDisclaimer] = useState<string>("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [mealName, setMealName] = useState("");
  const [mealType, setMealType] = useState<MealType>("breakfast");
  const [quantity, setQuantity] = useState("1 serving");
  const [calories, setCalories] = useState("");
  const [protein, setProtein] = useState("");
  const [carbs, setCarbs] = useState("");
  const [fat, setFat] = useState("");
  const [saving, setSaving] = useState(false);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const [d, hist, sug] = await Promise.all([
        apiRequest<NutritionResponse>(`/api/nutrition?meal_date=${date}`),
        apiRequest<NutritionHistoryResponse>("/api/nutrition/history?days=7"),
        apiRequest<NutritionSuggestionsResponse>("/api/nutrition/suggestions"),
      ]);
      setLogs(d.logs);
      setTotals(d.totals);
      if (d.by_meal_type) setByMealType(d.by_meal_type);
      setDisclaimer(d.disclaimer);
      setHistoryData(hist);
      setSuggestionsData(sug);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load nutrition logs.");
    } finally {
      setLoading(false);
    }
  }, [date]);

  useEffect(() => {
    load();
  }, [load]);

  const handleAdd = async (e: FormEvent) => {
    e.preventDefault();
    setSaving(true);
    setError(null);
    try {
      await apiRequest("/api/nutrition", {
        method: "POST",
        body: JSON.stringify({
          meal_name: mealName.trim(),
          meal_date: date,
          meal_type: mealType,
          quantity: quantity.trim() || "1 serving",
          calories: Number(calories) || 0,
          protein_g: Number(protein) || 0,
          carbs_g: Number(carbs) || 0,
          fat_g: Number(fat) || 0,
        }),
      });
      setMealName("");
      setQuantity("1 serving");
      setCalories("");
      setProtein("");
      setCarbs("");
      setFat("");
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to save meal.");
    } finally {
      setSaving(false);
    }
  };

  const handleDelete = async (id: number) => {
    try {
      await apiRequest(`/api/nutrition/${id}`, { method: "DELETE" });
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Delete failed.");
    }
  };

  const calTarget = profile?.daily_calorie_target ?? 2000;
  const proTarget = profile?.daily_protein_target ?? 90;
  const macroKcal = Math.max(totals.protein_g * 4 + totals.carbs_g * 4 + totals.fat_g * 9, 1);

  const calPct = Math.min(100, Math.round((totals.calories / Math.max(calTarget, 1)) * 100));
  const proPct = Math.min(100, Math.round((totals.protein_g / Math.max(proTarget, 1)) * 100));
  const carbSharePct =
    totals.carbs_g > 0 ? Math.round(((totals.carbs_g * 4) / macroKcal) * 100) : 0;
  const fatSharePct = totals.fat_g > 0 ? Math.round(((totals.fat_g * 9) / macroKcal) * 100) : 0;

  return (
    <div className="space-y-6 animate-fade-in-up">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-emerald-500/12 ring-1 ring-emerald-400/25">
            <Utensils className="h-5 w-5 text-emerald-300" />
          </div>
          <div>
            <h1 className="font-display text-2xl font-bold tracking-tight text-white">
              Nutrition Logging
            </h1>
            <p className="text-sm text-slate-400">
              Track meals by category, monitor 7-day trends, and view goal-aligned wellness ideas.
            </p>
          </div>
        </div>
        <input
          type="date"
          value={date}
          onChange={(e) => setDate(e.target.value)}
          className="input-dark w-auto py-2.5 font-mono text-xs"
        />
      </div>

      <WellnessDisclaimerBanner text={disclaimer} />

      {/* Radial Mini-Rings + Macro Totals */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="glass-card glass-card-hover flex items-center gap-4 rounded-2xl p-4">
          <RadialProgressRing
            value={calPct}
            size={74}
            strokeWidth={7}
            label={`${calPct}%`}
            colorFrom="#2dd4bf"
            colorTo="#10b981"
          />
          <div className="min-w-0">
            <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Calories
            </p>
            <p className="mt-0.5 font-mono text-xl font-bold text-white tabular-nums">
              {Math.round(totals.calories)}
            </p>
            <p className="text-[11px] text-slate-500 font-mono">
              / {Math.round(calTarget)} kcal
            </p>
          </div>
        </div>

        <div className="glass-card glass-card-hover flex items-center gap-4 rounded-2xl p-4">
          <RadialProgressRing
            value={proPct}
            size={74}
            strokeWidth={7}
            label={`${proPct}%`}
            colorFrom="#34d399"
            colorTo="#2dd4bf"
          />
          <div className="min-w-0">
            <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Protein
            </p>
            <p className="mt-0.5 font-mono text-xl font-bold text-white tabular-nums">
              {Math.round(totals.protein_g)}g
            </p>
            <p className="text-[11px] text-slate-500 font-mono">/ {Math.round(proTarget)}g goal</p>
          </div>
        </div>

        <div className="glass-card glass-card-hover flex flex-col justify-between rounded-2xl p-4">
          <div className="flex items-baseline justify-between">
            <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Carbs
            </p>
            <span className="font-mono text-[11px] text-cyan-300 tabular-nums">
              {carbSharePct}% kcal
            </span>
          </div>
          <p className="mt-2 font-mono text-2xl font-bold text-white tabular-nums">
            {Math.round(totals.carbs_g)}
            <span className="ml-1 text-xs font-medium text-slate-400">g</span>
          </p>
          <div className="mt-2.5 h-2 overflow-hidden rounded-full bg-white/[0.07]">
            <div
              className="h-full rounded-full bg-gradient-to-r from-cyan-400 to-sky-400 transition-all duration-700"
              style={{ width: `${Math.max(totals.carbs_g > 0 ? 6 : 0, carbSharePct)}%` }}
            />
          </div>
        </div>

        <div className="glass-card glass-card-hover flex flex-col justify-between rounded-2xl p-4">
          <div className="flex items-baseline justify-between">
            <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Fat
            </p>
            <span className="font-mono text-[11px] text-amber-300 tabular-nums">
              {fatSharePct}% kcal
            </span>
          </div>
          <p className="mt-2 font-mono text-2xl font-bold text-white tabular-nums">
            {Math.round(totals.fat_g)}
            <span className="ml-1 text-xs font-medium text-slate-400">g</span>
          </p>
          <div className="mt-2.5 h-2 overflow-hidden rounded-full bg-white/[0.07]">
            <div
              className="h-full rounded-full bg-gradient-to-r from-amber-400 to-orange-400 transition-all duration-700"
              style={{ width: `${Math.max(totals.fat_g > 0 ? 6 : 0, fatSharePct)}%` }}
            />
          </div>
        </div>
      </div>

      {/* Category summary chips */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        {MEAL_TYPE_OPTIONS.map((mt) => (
          <div
            key={mt.key}
            className="rounded-2xl border border-white/[0.07] bg-surface-900/70 px-4 py-3 flex items-center justify-between"
          >
            <span className="text-xs font-medium text-slate-400">{mt.label}</span>
            <span className="font-mono text-xs font-bold text-white tabular-nums">
              {Math.round(byMealType[mt.key] ?? 0)} kcal
            </span>
          </div>
        ))}
      </div>

      {/* Add meal form */}
      <form onSubmit={handleAdd} className="glass-card rounded-2xl p-6 space-y-4">
        <h2 className="font-display text-sm font-bold text-white">Log a Meal ({date})</h2>
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-8">
          <div className="lg:col-span-2">
            <label className="label-dark">Meal Name</label>
            <input
              required
              placeholder="e.g. Oats & whey"
              value={mealName}
              onChange={(e) => setMealName(e.target.value)}
              className="input-dark"
            />
          </div>
          <div>
            <label className="label-dark">Category</label>
            <select
              value={mealType}
              onChange={(e) => setMealType(e.target.value as MealType)}
              className="input-dark"
            >
              {MEAL_TYPE_OPTIONS.map((mt) => (
                <option key={mt.key} value={mt.key}>
                  {mt.label}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="label-dark">Quantity</label>
            <input
              placeholder="1 bowl"
              value={quantity}
              onChange={(e) => setQuantity(e.target.value)}
              className="input-dark"
            />
          </div>
          <div>
            <label className="label-dark">Calories</label>
            <input
              required
              type="number"
              min="0"
              step="any"
              placeholder="450"
              value={calories}
              onChange={(e) => setCalories(e.target.value)}
              className="input-dark font-mono"
            />
          </div>
          <div>
            <label className="label-dark">Protein (g)</label>
            <input
              type="number"
              min="0"
              step="any"
              placeholder="30"
              value={protein}
              onChange={(e) => setProtein(e.target.value)}
              className="input-dark font-mono"
            />
          </div>
          <div>
            <label className="label-dark">Carbs (g)</label>
            <input
              type="number"
              min="0"
              step="any"
              placeholder="55"
              value={carbs}
              onChange={(e) => setCarbs(e.target.value)}
              className="input-dark font-mono"
            />
          </div>
          <div>
            <label className="label-dark">Fat (g)</label>
            <input
              type="number"
              min="0"
              step="any"
              placeholder="12"
              value={fat}
              onChange={(e) => setFat(e.target.value)}
              className="input-dark font-mono"
            />
          </div>
        </div>
        <button type="submit" disabled={saving} className="btn-primary">
          <Plus className="h-4 w-4" />
          {saving ? "Saving..." : "Add Entry"}
        </button>
      </form>

      {error && (
        <div className="rounded-xl border border-rose-500/35 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
          {error}
        </div>
      )}

      {/* Logged meals */}
      <div className="glass-card rounded-2xl p-6">
        <h2 className="font-display text-sm font-bold text-white">Entries for {date}</h2>
        {loading ? (
          <div className="flex h-24 items-center justify-center text-slate-400">
            <Loader2 className="mr-2 h-4 w-4 animate-spin text-teal-400" />
            Loading...
          </div>
        ) : logs.length === 0 ? (
          <p className="mt-3 text-sm text-slate-400">No meals logged for this date.</p>
        ) : (
          <div className="mt-4 divide-y divide-white/[0.06]">
            {logs.map((l) => {
              const mtMeta =
                MEAL_TYPE_OPTIONS.find((m) => m.key === l.meal_type) || MEAL_TYPE_OPTIONS[3];
              return (
                <div
                  key={l.id}
                  className="flex items-center justify-between gap-4 py-3.5 text-sm transition hover:bg-white/[0.02] px-2 -mx-2 rounded-lg"
                >
                  <div>
                    <div className="flex flex-wrap items-center gap-2">
                      <p className="font-semibold text-white">{l.meal_name}</p>
                      <span
                        className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold ${mtMeta.badge}`}
                      >
                        {mtMeta.label}
                      </span>
                      {l.quantity && (
                        <span className="text-[11px] text-slate-500">{l.quantity}</span>
                      )}
                    </div>
                    <p className="mt-0.5 font-mono text-xs text-slate-400 tabular-nums">
                      {Math.round(l.calories)} kcal &middot; P {Math.round(l.protein_g)}g &middot; C{" "}
                      {Math.round(l.carbs_g)}g &middot; F {Math.round(l.fat_g)}g
                    </p>
                  </div>
                  <button
                    onClick={() => handleDelete(l.id)}
                    className="rounded-lg p-1.5 text-slate-500 transition hover:bg-rose-500/10 hover:text-rose-300"
                    aria-label="Delete meal"
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* 7-Day History + Goal-Aligned Meal Suggestions */}
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="glass-card rounded-2xl p-6">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <CalendarDays className="h-4 w-4 text-teal-400" />
              <h2 className="font-display text-sm font-bold text-white">7-Day History</h2>
            </div>
            {historyData && (
              <span className="font-mono text-[11px] text-slate-400">
                Avg {Math.round(historyData.averages.calories)} kcal &middot;{" "}
                {Math.round(historyData.averages.protein_g)}g P
              </span>
            )}
          </div>
          {!historyData || historyData.history.length === 0 ? (
            <p className="mt-4 text-xs text-slate-400">No entries recorded in the past 7 days.</p>
          ) : (
            <div className="mt-4 divide-y divide-white/[0.06] text-xs">
              {historyData.history.map((day) => (
                <div key={day.meal_date} className="flex items-center justify-between py-2.5">
                  <div>
                    <span className="font-mono font-semibold text-slate-200">{day.meal_date}</span>
                    <span className="ml-2 text-slate-500">({day.entries} item{day.entries === 1 ? "" : "s"})</span>
                  </div>
                  <span className="font-mono text-slate-300 tabular-nums">
                    {Math.round(day.calories)} kcal &middot; {Math.round(day.protein_g)}g P
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="glass-card rounded-2xl p-6">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Sparkles className="h-4 w-4 text-emerald-400" />
              <h2 className="font-display text-sm font-bold text-white">
                Goal-Aligned Meal Ideas
              </h2>
            </div>
            {suggestionsData && (
              <span className="text-[10px] font-medium text-emerald-300">
                {suggestionsData.goal}
              </span>
            )}
          </div>
          {suggestionsData && (
            <p className="mt-1 text-[11px] text-slate-500">
              Estimated remaining today:{" "}
              <span className="font-mono text-slate-300">
                {suggestionsData.remaining_calories_est} kcal &middot;{" "}
                {suggestionsData.remaining_protein_g_est}g protein
              </span>{" "}
              (general wellness only)
            </p>
          )}
          <div className="mt-4 space-y-2.5">
            {(suggestionsData?.suggestions ?? []).map((sg, idx) => {
              const mtMeta =
                MEAL_TYPE_OPTIONS.find((m) => m.key === sg.meal_type) || MEAL_TYPE_OPTIONS[3];
              return (
                <div
                  key={idx}
                  className="rounded-xl border border-white/[0.07] bg-surface-950/65 p-3 text-xs"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-white">{sg.title}</span>
                    <span className={`rounded-full border px-2 py-0.5 text-[10px] ${mtMeta.badge}`}>
                      {mtMeta.label}
                    </span>
                  </div>
                  <p className="mt-1 text-slate-400">{sg.reason}</p>
                  <p className="mt-1 font-mono text-[11px] text-teal-300">
                    ~{sg.approx_calories} kcal &middot; ~{sg.approx_protein_g}g protein
                  </p>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
}
