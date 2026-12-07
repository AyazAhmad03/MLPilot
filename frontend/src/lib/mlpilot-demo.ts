import type { RunEvent, RunResult } from "./mlpilot-types";

export function demoTimeline(demo: string): RunEvent[] {
  const messy = demo !== "iris";
  const e: RunEvent[] = [
    { node: "data_upload", detail: "CSV loaded, schema captured", pass: 1 },
    { node: "data_analysis", detail: messy ? "6 quality issues found" : "No blocking issues", pass: 1 },
  ];
  if (messy) {
    e.push({ node: "data_cleaning", detail: "Dropped 1 column, imputed gaps", pass: 1 });
    e.push({ node: "data_analysis", detail: "Validation passed after repair", pass: 2 });
  }
  e.push(
    { node: "problem_detection", detail: "Classification detected", pass: 1 },
    { node: "data_preparation", detail: "80/20 stratified split", pass: 1 },
    { node: "model_selection", detail: "4 candidate models", pass: 1 },
    { node: "model_experimentation", detail: "5-fold cross-validation", pass: 1 },
    { node: "training", detail: "Selected model trained", pass: 1 },
    { node: "evaluation", detail: "Scored on held-out data", pass: 1 },
  );
  if (demo === "customers") {
    e.push(
      { node: "tuning", detail: "30 optimization trials completed", pass: 1 },
      { node: "training", detail: "Retrained with optimized parameters", pass: 2 },
      { node: "evaluation", detail: "Re-scored", pass: 2 },
    );
  }
  e.push(
    { node: "insight", detail: "Grounded interpretation generated", pass: 1 },
    { node: "report", detail: "Report compiled", pass: 1 },
  );
  return e;
}

export function demoResult(demo: string, target: string): RunResult {
  const churn = demo === "customers";
  return {
    rows: churn ? 1000 : 150,
    columns: churn ? 5 : 5,
    problem_type: "classification",
    target,
    best_model_name: churn ? "GradientBoosting" : "RandomForest",
    metrics: churn
      ? { accuracy: 0.8412, precision: 0.8237, recall: 0.8012, f1_score: 0.8109 }
      : { accuracy: 0.9667, precision: 0.9697, recall: 0.9667, f1_score: 0.9666 },
    cv_results: churn
      ? {
          LogisticRegression: { mean_score: 0.7621, scores: [] },
          RandomForest: { mean_score: 0.8044, scores: [] },
          GradientBoosting: { mean_score: 0.8217, scores: [] },
          KNN: { mean_score: 0.7135, scores: [] },
        }
      : {
          LogisticRegression: { mean_score: 0.9583, scores: [] },
          RandomForest: { mean_score: 0.9667, scores: [] },
          GradientBoosting: { mean_score: 0.9500, scores: [] },
          KNN: { mean_score: 0.9417, scores: [] },
        },
    tuning_history: churn ? [{ cv_score: 0.8391, accepted: true }] : [],
    cleaned: demo !== "iris",
    tuned: churn,
    dropped_columns: churn ? ["customer_id"] : demo === "iris_messy" ? ["notes"] : [],
    numerical_columns: churn ? ["age", "monthly_spend", "signup_days"] : ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"],
    categorical_columns: [],
    missing_cells: demo === "iris" ? 0 : 37,
    issues:
      demo === "iris"
        ? []
        : [
            { type: "missing", column: churn ? "monthly_spend" : "sepal width (cm)", severity: "medium", detail: "12% missing values" },
            { type: "identifier", column: churn ? "customer_id" : "notes", severity: "high", detail: "Unique per row, no signal" },
            churn
              ? { type: "datetime", column: "signup_date", severity: "low", detail: "Converted to days since signup" }
              : { type: "correlation", column: "petal length (cm)", severity: "low", detail: "0.96 correlated with petal width" },
          ],
    insight: churn
      ? "1. **Why it won:** GradientBoosting achieves 84.1% accuracy on held-out customer records. The initial score was below the performance threshold, so hyperparameter optimization was applied and the improved configuration was retained. Monthly spend and tenure provide the strongest predictive signal. 2. **Quality read:** The customer identifier was excluded because it identifies records rather than describing behavior. 3. **Next step:** Collect more churned customers to balance the classes."
      : "1. **Why it won:** RandomForest achieves 96.7% accuracy on the held-out Iris records. Petal measurements provide most of the predictive signal, and every candidate model scored above 94%, indicating strong class separation. 2. **Quality read:** Petal length and width are highly correlated (|r|=0.963). 3. **Next step:** Try dropping one petal feature to confirm the score holds.",
    report: `MLPILOT REPORT\n==============\nTarget: ${target}\nTask: classification\nBest model: ${churn ? "GradientBoosting" : "RandomForest"}\n\nThis is a sample run shown while the FastAPI server is offline.`,
    mlflow_run_id: "sample-run",
    severity: demo === "iris" ? { high: 0, medium: 0, low: 0 } : { high: 1, medium: 1, low: 1 },
    correlated_pairs: churn ? [] : [{ columns: ["petal length (cm)", "petal width (cm)"], detail: "|r|=0.963 - redundant pair" }],
    target_profile: { name: target, missing: 0, n_unique: churn ? 2 : 3, kind_hint: "classification" },
    train_rows: churn ? 800 : 120,
    test_rows: churn ? 200 : 30,
    preview: churn
      ? { columns: ["customer_id", "signup_date", "age", "monthly_spend", "churn"], rows: [["C001", "2023-01-04", 34, 52.1, 0], ["C002", "2022-11-19", 51, 88.4, 1], ["C003", "2023-03-02", 27, 31.0, 0], ["C004", "2021-07-28", 45, 64.9, 0], ["C005", "2022-05-13", 38, 102.3, 1]] }
      : { columns: ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)", "target"], rows: [[5.1, 3.5, 1.4, 0.2, 0], [4.9, 3, 1.4, 0.2, 0], [7, 3.2, 4.7, 1.4, 1], [6.4, 3.2, 4.5, 1.5, 1], [6.3, 3.3, 6, 2.5, 2]] },
    confusion_matrix: churn ? [[118, 14], [18, 50]] : [[10, 0, 0], [0, 9, 1], [0, 0, 10]],
    best_params: churn ? { n_estimators: 240, learning_rate: 0.08, max_depth: 3 } : {},
    mlflow_runs: [{ run_id: "sample-run", status: "FINISHED", start_time: "sample", "metrics.accuracy": churn ? 0.8412 : 0.9667, "metrics.f1_score": churn ? 0.8109 : 0.9666 }],
  };
}
