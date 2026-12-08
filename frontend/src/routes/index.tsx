import { createFileRoute, Link } from "@tanstack/react-router";
import {
  ArrowRight,
  Database,
  FileCheck2,
  FileText,
  GitBranch,
  LineChart,
  ShieldCheck,
  Wrench,
} from "lucide-react";
import { RunSummary } from "../components/site/run-summary";

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "MLPilot — Deterministic AutoML for structured data" },
      {
        name: "description",
        content:
          "Upload a CSV, select a target, and produce a validated, evaluated and explained machine learning model.",
      },
      {
        property: "og:title",
        content: "MLPilot — Deterministic AutoML for structured data",
      },
      {
        property: "og:description",
        content:
          "Upload a CSV, select a target, and produce a validated, evaluated and explained machine learning model.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: Index,
});

const features = [
  {
    icon: Wrench,
    title: "Data quality before training",
    body: "Column types, missing values and identifier fields are assessed before repair. Cleaned data is validated again before model selection.",
    meta: "Profile · Repair · Validate",
  },
  {
    icon: GitBranch,
    title: "Measured iterative improvement",
    body: "Performance below the defined threshold initiates hyperparameter optimization. A revised model is retained only when its score improves.",
    meta: "Measure · Optimize · Compare",
  },
  {
    icon: ShieldCheck,
    title: "Deterministic decision logic",
    body: "Programmatic rules control every workflow decision. The language model explains recorded results and does not generate metrics.",
    meta: "Rules · Thresholds · Audit",
  },
  {
    icon: FileCheck2,
    title: "Evidence-based interpretation",
    body: "Each run concludes with a plain-language assessment grounded in its actual diagnostics, evaluation metrics and feature decisions.",
    meta: "Metrics · Features · Report",
  },
];

const stats = [
  { value: "4", label: "structured phases" },
  { value: "2", label: "validation gates" },
  { value: "1", label: "documented report" },
];

const deliverables = [
  {
    icon: Database,
    title: "Data diagnostics",
    body: "Row and column counts, missing-cell analysis, feature types, detected quality issues and excluded columns.",
  },
  {
    icon: LineChart,
    title: "Model evaluation",
    body: "Cross-validation scores, a candidate-model leaderboard, held-out metrics and the selected model configuration.",
  },
  {
    icon: FileText,
    title: "Run documentation",
    body: "A consolidated report containing the dataset summary, preprocessing decisions, evaluation results and model interpretation.",
  },
];

function Index() {
  return (
    <>
      <section className="mx-auto grid max-w-6xl items-center gap-14 px-5 pb-20 pt-16 lg:grid-cols-[1.05fr_1fr] lg:pt-24">
        <div className="animate-rise">
          <span className="inline-flex items-center gap-2 rounded-full border border-border bg-card/80 px-3 py-1.5 font-mono text-xs text-muted-foreground">
            <span className="h-2 w-2 animate-pulse-dot rounded-full bg-primary" />
            Deterministic AutoML · Structured data
          </span>

          <h1 className="mt-6 font-display text-5xl font-semibold leading-[1.04] sm:text-6xl lg:text-7xl">
            Machine learning,{" "}
            <span className="text-signal">with evidence.</span>
          </h1>

          <p className="mt-6 max-w-lg text-lg leading-relaxed text-muted-foreground">
            Upload a CSV and select the variable you want to predict. MLPilot
            profiles and repairs the data, evaluates candidate models, optimizes
            the strongest performer and produces an evidence-based report.
          </p>

          <div className="mt-9 flex flex-wrap gap-3">
            <Link
              to="/studio"
              className="inline-flex items-center gap-2 rounded-full bg-primary px-6 py-3 font-semibold text-primary-foreground shadow-soft transition-transform hover:-translate-y-0.5"
            >
              Open Studio <ArrowRight className="h-4 w-4" />
            </Link>

            <Link
              to="/how-it-works"
              className="inline-flex items-center gap-2 rounded-full border border-border bg-card px-6 py-3 font-semibold transition-colors hover:bg-secondary"
            >
              Explore the methodology
            </Link>
          </div>

          <dl className="mt-12 grid max-w-lg grid-cols-3 gap-6">
            {stats.map((stat) => (
              <div key={stat.label}>
                <dt className="font-display text-4xl font-semibold">
                  {stat.value}
                </dt>
                <dd className="mt-1 text-sm text-muted-foreground">
                  {stat.label}
                </dd>
              </div>
            ))}
          </dl>
        </div>

        <div className="relative animate-rise [animation-delay:150ms]">
          <div className="absolute -inset-5 -z-10 rounded-[2rem] border border-primary/15 bg-primary/[0.025]" />

          <span className="absolute -right-2 -top-9 font-mono text-[10px] uppercase tracking-[0.18em] text-primary/70">
            Evaluation summary · Example run
          </span>

          <RunSummary
            dataset="customers.csv"
            target="churn"
            model="Gradient Boosting"
            score="84%"
            scoreLabel="Accuracy"
            task="Classification"
            iterations="2 rounds"
            runId="#a91f"
          />

          <div className="mt-5 rounded-2xl border border-border bg-card/80 p-5 shadow-soft backdrop-blur-xl">
            <p className="font-mono text-[11px] uppercase tracking-widest text-accent">
              Run interpretation
            </p>
            <p className="mt-2 text-sm leading-relaxed text-muted-foreground">
              The initial model did not meet the performance threshold.
              Optimization improved the held-out score; monthly spend was the
              strongest predictor, and the customer identifier was excluded.
            </p>
          </div>
        </div>
      </section>

      {/* Updated engineering principles and feature cards */}
      <section className="border-y border-border bg-card/40">
        <div className="mx-auto max-w-6xl px-5 py-20">
          <div className="max-w-2xl">
            <p className="font-mono text-xs uppercase tracking-[0.2em] text-accent">
              Engineering principles
            </p>

            <h2 className="mt-3 font-display text-4xl font-semibold sm:text-5xl">
              A controlled workflow with validation at every stage.
            </h2>

            <p className="mt-5 max-w-xl text-base leading-7 text-muted-foreground">
              Four safeguards keep every run measurable, reproducible and
              grounded in recorded evidence.
            </p>
          </div>

          <div className="mt-12 grid gap-5 sm:grid-cols-2">
            {features.map((feature, index) => (
              <article
                key={feature.title}
                className="group relative overflow-hidden rounded-3xl border border-border/80 bg-background/80 p-7 shadow-soft transition-all duration-300 hover:-translate-y-1 hover:border-primary/35 sm:p-8"
              >
                <div
                  className="pointer-events-none absolute -right-12 -top-12 h-40 w-40 rounded-full bg-primary/[0.045] blur-3xl transition-colors group-hover:bg-primary/[0.08]"
                  aria-hidden="true"
                />

                <div className="relative flex items-start justify-between">
                  <span className="flex h-12 w-12 items-center justify-center rounded-2xl border border-accent/20 bg-accent/[0.08] text-accent transition-transform duration-300 group-hover:scale-105">
                    <feature.icon
                      className="h-5 w-5"
                      strokeWidth={1.8}
                    />
                  </span>

                  <span className="font-mono text-xs tracking-[0.18em] text-muted-foreground/50">
                    0{index + 1}
                  </span>
                </div>

                <h3 className="relative mt-7 font-display text-2xl font-semibold tracking-tight">
                  {feature.title}
                </h3>

                <p className="relative mt-3 max-w-lg text-[15px] leading-7 text-muted-foreground">
                  {feature.body}
                </p>

                <div className="relative mt-7 flex items-center gap-3 border-t border-border/70 pt-4 font-mono text-[10px] uppercase tracking-[0.14em] text-primary/70">
                  <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-signal" />
                  {feature.meta}
                </div>
              </article>
            ))}
          </div>
        </div>
      </section>

      <section className="mx-auto max-w-6xl px-5 pt-20">
        <div className="grid gap-8 md:grid-cols-[0.8fr_1.2fr]">
          <div>
            <p className="font-mono text-xs uppercase tracking-[0.2em] text-accent">
              Run outputs
            </p>
            <h2 className="mt-3 font-display text-3xl font-semibold sm:text-4xl">
              What every analysis includes
            </h2>
          </div>

          <div className="grid gap-4 sm:grid-cols-3">
            {deliverables.map((item) => (
              <article
                key={item.title}
                className="rounded-2xl border border-border bg-card/60 p-5"
              >
                <item.icon className="h-5 w-5 text-primary" />
                <h3 className="mt-4 font-display text-lg font-semibold">
                  {item.title}
                </h3>
                <p className="mt-2 text-sm leading-relaxed text-muted-foreground">
                  {item.body}
                </p>
              </article>
            ))}
          </div>
        </div>
      </section>

      <section className="mx-auto max-w-6xl px-5 pt-20">
        <div className="relative overflow-hidden rounded-[2rem] border border-primary/20 bg-ink px-8 py-16 text-ink-foreground sm:px-14">
          <div className="absolute inset-0 bg-grid-ink" aria-hidden="true" />

          <div className="relative grid items-center gap-8 md:grid-cols-[minmax(0,1fr)_auto]">
            <div>
              <h2 className="font-display text-4xl font-semibold sm:text-5xl">
                Start with a dataset. Finish with a documented model.
              </h2>
              <p className="mt-3 max-w-lg text-ink-foreground/70">
                Use a sample dataset to inspect the workflow, or upload your own
                CSV when the engine is connected.
              </p>
            </div>

            <Link
              to="/studio"
              className="inline-flex items-center gap-2 justify-self-start rounded-full bg-signal px-7 py-3.5 font-semibold text-signal-foreground transition-transform hover:-translate-y-0.5"
            >
              Open Studio <ArrowRight className="h-4 w-4" />
            </Link>
          </div>
        </div>
      </section>
    </>
  );
}
