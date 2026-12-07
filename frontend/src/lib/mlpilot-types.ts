export type Phase = "understand" | "repair" | "model" | "explain";

export interface RunEvent {
  node: string;
  detail: string;
  pass: number;
}

export interface RunResult {
  rows: number;
  columns: number;
  problem_type: string;
  target: string;
  best_model_name: string;
  metrics: Record<string, number>;
  cv_results: Record<string, { mean_score: number; scores: number[] }>;
  tuning_history: { trial?: number; cv_score: number; accepted?: boolean }[];
  cleaned: boolean;
  tuned: boolean;
  dropped_columns: string[];
  numerical_columns: string[];
  categorical_columns: string[];
  missing_cells: number;
  issues: { type: string; column: string; severity: string; detail: string }[];
  insight: string;
  report: string;
  mlflow_run_id: string;
  severity?: { high: number; medium: number; low: number };
  correlated_pairs?: { columns: string[]; detail: string }[];
  target_profile?: Record<string, unknown>;
  train_rows?: number | null;
  test_rows?: number | null;
  preview?: { columns: string[]; rows: unknown[][] } | null;
  confusion_matrix?: number[][] | null;
  best_params?: Record<string, unknown>;
  mlflow_runs?: Record<string, unknown>[];
}

export interface Demo {
  id: string;
  label: string;
  file: string;
  target: string;
  blurb: string;
  columns: string[];
}

/** Maps each pipeline agent to one of four phases shown to people. */
export const NODE_PHASE: Record<string, Phase> = {
  data_upload: "understand",
  data_analysis: "understand",
  data_cleaning: "repair",
  problem_detection: "repair",
  data_preparation: "repair",
  model_selection: "model",
  model_experimentation: "model",
  training: "model",
  tuning: "model",
  evaluation: "model",
  insight: "explain",
  report: "explain",
};

export const PHASES: { id: Phase; title: string; caption: string }[] = [
  { id: "understand", title: "Profile", caption: "Inspects schema and data quality" },
  { id: "repair", title: "Prepare", caption: "Repairs data and defines the task" },
  { id: "model", title: "Evaluate", caption: "Compares, trains and optimizes" },
  { id: "explain", title: "Document", caption: "Generates interpretation and report" },
];

export const DEMOS: Demo[] = [
  {
    id: "iris",
    label: "Iris",
    file: "iris.csv",
    target: "target",
    blurb: "Clean flower measurement dataset",
    columns: ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)", "target"],
  },
  {
    id: "iris_messy",
    label: "Iris, messy",
    file: "iris_messy.csv",
    target: "target",
    blurb: "Missing values and unusable columns",
    columns: ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)", "target"],
  },
  {
    id: "customers",
    label: "Customers",
    file: "customers.csv",
    target: "churn",
    blurb: "Identifiers, dates and churn target",
    columns: ["customer_id", "signup_date", "age", "monthly_spend", "churn"],
  },
];
