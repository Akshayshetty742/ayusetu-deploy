export type PageKey =
  | "dashboard"
  | "analyze"
  | "surya"
  | "exercises"
  | "history"
  | "reports"
  | "programs"
  | "nutrition"
  | "recommendations"
  | "settings";

export type RuleExerciseKey =
  | "pushups"
  | "bicep_curls"
  | "lunges"
  | "plank"
  | "jumping_jacks";

export interface RuleExerciseInfo {
  exercise_key: RuleExerciseKey;
  display_name: string;
  camera_tip: string;
  primary_metric: string;
  is_hold_exercise?: boolean;
  verifier_type: string;
}

export interface RuleExerciseRep {
  rep_number: number;
  start_frame: number;
  inflection_frame: number;
  end_frame: number;
  duration_seconds: number;
  min_primary_angle: number;
  depth_quality: string;
  warnings: string[];
  extra: Record<string, string | number | null | undefined>;
}

export interface RuleExerciseSummary {
  session_id?: number;
  exercise_name: string;
  verifier_type: string;
  source_type: string;
  duration_seconds: number;
  capture_fps?: number;
  total_reps: number;
  valid_reps: number;
  frames_seen?: number;
  frames_detected?: number;
  is_hold_exercise?: boolean;
  hold_seconds?: number;
  longest_hold_seconds?: number;
  reps?: RuleExerciseRep[];
  disclaimer: string;
}

export interface SuryaPoseDef {
  step: number;
  pose_key: string;
  sanskrit_name: string;
  english_name: string;
  side_note?: string | null;
  cue_hint: string;
}

export interface SuryaVerifiedStep {
  sequence_index: number;
  pose_step: number;
  pose_key: string;
  sanskrit_name: string;
  english_name: string;
  round_number: number;
  hold_seconds?: number;
  avg_confidence?: number;
  alignment_warnings?: string[];
}

export interface SuryaSessionSummary {
  session_id?: number;
  exercise_name: string;
  verifier_type: string;
  source_type: string;
  duration_seconds: number;
  capture_fps: number;
  completed_rounds: number;
  verified_pose_steps: number;
  final_expected_step: number;
  frames_seen: number;
  frames_detected: number;
  verified_steps: SuryaVerifiedStep[];
  disclaimer: string;
}

export interface User {
  id: number;
  email: string;
  full_name: string;
  role: string;
  is_active: boolean;
  created_at: string;
}

export interface UserProfile {
  user_id?: number;
  goal: string;
  experience_level: string;
  target_weekly_workouts: number;
  daily_calorie_target: number;
  daily_protein_target: number;
  units: "metric" | "imperial";
  voice_enabled: boolean | number;
  notes: string;
  age?: number | null;
  height_cm?: number | null;
  weight_kg?: number | null;
  preferred_exercises?: string[];
  available_equipment?: string[];
  preferred_days?: string[];
  limitations?: string;
  updated_at?: string;
}

export interface ReportSummaryResponse {
  period: "weekly" | "monthly";
  days: number;
  start_date: string;
  end_date: string;
  generated_at_utc: string;
  user: { full_name: string; email: string; goal: string };
  activity: {
    total_sessions: number;
    expected_sessions: number;
    goal_completion_pct: number;
    total_reps_or_rounds: number;
    total_duration_seconds: number;
    avg_reps_per_session: number;
    program_weeks_completed: number;
  };
  exercise_breakdown: Array<{
    exercise_name: string;
    sessions: number;
    total_reps: number;
    valid_reps: number;
    ml_scored_reps: number;
    avg_ml_prob_good: number | null;
  }>;
  trends: {
    squat_avg_ml_prob_good: number | null;
    squat_scored_reps: number;
    squat_low_confidence_reps: number;
    squat_abstained_reps: number;
    surya_completed_rounds: number;
    surya_verified_steps: number;
  };
  nutrition: {
    logged_days: number;
    avg_calories: number | null;
    avg_protein_g: number | null;
    avg_carbs_g: number | null;
    avg_fat_g: number | null;
  };
  data_quality_notes: string[];
  disclaimers: {
    squat_ml: string;
    rule_verifiers: string;
    nutrition: string;
  };
}

export interface PlannerDay {
  day: string;
  date: string;
  status: "completed" | "pending" | "missed" | "rest";
  is_today: boolean;
  planned_exercise: string | null;
  logged_sessions: Array<{ exercise_name: string; sessions: number }>;
}

export interface WeeklyPlannerResponse {
  week_start: string;
  week_end: string;
  target_weekly_workouts: number;
  completed_sessions: number;
  preferred_days: string[];
  preferred_exercises: string[];
  rationale: string;
  schedule: PlannerDay[];
}

export interface AuthMeResponse {
  user: User;
  profile: UserProfile | null;
}

export interface MLResult {
  status: "scored" | "insufficient_landmarks" | "unavailable";
  model_key: string;
  model_version: string;
  prob_good: number | null;
  label: "good" | "bad" | null;
  confidence_flag: "normal" | "low_confidence" | null;
  reason?: string | null;
  training_fps?: number;
  actual_fps?: number | null;
  fps_mismatch_warning?: boolean;
  fps_mismatch_message?: string | null;
  latency_ms?: number;
  disclaimer?: string;
}

export interface AnalyzedRep {
  rep_number: number;
  start_frame: number | null;
  inflection_frame: number | null;
  end_frame: number | null;
  duration_seconds: number | null;
  min_knee_angle: number | null;
  depth_quality: string | null;
  max_torso_incline: number | null;
  min_valgus_ratio: number | null;
  active_side?: string | null;
  fsm_warnings: string[];
  ml_result?: MLResult | null;
  // Flat fields returned by /api/sessions/{id}
  ml_status?: "scored" | "insufficient_landmarks" | "unavailable";
  ml_reason?: string | null;
  ml_prob_good?: number | null;
  ml_label?: "good" | "bad" | null;
  ml_confidence_flag?: "normal" | "low_confidence" | null;
  ml_model_key?: string | null;
}

export interface SessionSummary {
  id?: number;
  session_id?: number;
  exercise_name: string;
  source_type: "webcam" | "upload";
  started_at?: string;
  ended_at?: string | null;
  duration_seconds: number;
  capture_fps: number | null;
  total_reps: number;
  fsm_valid_reps: number;
  ml_scored_reps: number;
  avg_ml_prob_good: number | null;
  model_key: string | null;
  model_version?: string | null;
  fps_mismatch_warning: boolean | number;
  training_fps?: number;
  frames_seen?: number;
  frames_detected?: number;
  notes?: string;
  reps?: AnalyzedRep[];
  disclaimer?: string;
}

export interface RecommendationItem {
  id?: number;
  category: string;
  priority: "Low" | "Medium" | "High";
  title: string;
  message: string;
  rationale: string;
  acknowledged?: number;
  created_at?: string;
}

export interface DashboardData {
  user: User;
  profile: UserProfile | null;
  kpis: {
    total_sessions: number;
    total_reps: number;
    weekly_sessions: number;
    target_weekly_workouts: number;
    avg_ml_prob_good: number | null;
    program_weeks_completed: number;
  };
  nutrition_today: {
    date: string;
    calories: number;
    protein_g: number;
    carbs_g: number;
    fat_g: number;
  };
  recent_sessions: SessionSummary[];
  top_recommendations: RecommendationItem[];
  research_disclaimer: string;
}

export interface RehabProgram {
  id: number;
  slug: string;
  title: string;
  category: string;
  difficulty: string;
  duration_weeks: number;
  sessions_per_week: number;
  target_exercise: string;
  description: string;
  plan: Array<Record<string, unknown>>;
  completed_weeks: Array<{ week_number: number; completed_at: string; notes: string }>;
}

export type MealType = "breakfast" | "lunch" | "dinner" | "snack";

export interface NutritionLog {
  id: number;
  meal_name: string;
  meal_date: string;
  meal_type?: MealType;
  quantity?: string;
  calories: number;
  protein_g: number;
  carbs_g: number;
  fat_g: number;
  notes: string;
  created_at: string;
}

export interface NutritionResponse {
  logs: NutritionLog[];
  totals: { calories: number; protein_g: number; carbs_g: number; fat_g: number };
  by_meal_type?: Record<MealType, number>;
  valid_meal_types?: MealType[];
  disclaimer: string;
}

export interface NutritionHistoryDay {
  meal_date: string;
  entries: number;
  calories: number;
  protein_g: number;
  carbs_g: number;
  fat_g: number;
}

export interface NutritionHistoryResponse {
  days: number;
  logged_days: number;
  history: NutritionHistoryDay[];
  averages: { calories: number; protein_g: number; carbs_g: number; fat_g: number };
  disclaimer: string;
}

export interface NutritionSuggestion {
  meal_type: MealType;
  title: string;
  approx_protein_g: number;
  approx_calories: number;
  reason: string;
}

export interface NutritionSuggestionsResponse {
  goal: string;
  remaining_calories_est: number;
  remaining_protein_g_est: number;
  suggestions: NutritionSuggestion[];
  disclaimer: string;
}
