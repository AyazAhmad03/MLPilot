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
      ? "GradientBoosting achieves 84.1% accuracy on held-out customer records. The initial score was below the performance threshold, so hyperparameter optimization was applied and the improved configuration was retained. Monthly spend and tenure provide the strongest predictive signal; the customer identifier was excluded because it identifies records rather than describing behavior."
      : "RandomForest achieves 96.7% accuracy on the held-out Iris records. Petal measurements provide most of the predictive signal, and every candidate model scored above 94%, indicating strong class separation across the evaluation.",
    report: `MLPILOT REPORT\n==============\nTarget: ${target}\nTask: classification\nBest model: ${churn ? "GradientBoosting" : "RandomForest"}\n\nThis is a sample run shown while the FastAPI server is offline.`,
    mlflow_run_id: "sample-run",
  };
}
