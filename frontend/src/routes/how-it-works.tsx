import { createFileRoute, Link } from "@tanstack/react-router";
import { ArrowRight } from "lucide-react";

export const Route = createFileRoute("/how-it-works")({
  head: () => ({
    meta: [
      { title: "Methodology — MLPilot" },
      { name: "description", content: "Four structured phases and two validation gates take a raw CSV to an evaluated and documented model." },
      { property: "og:title", content: "Methodology — MLPilot" },
      { property: "og:description", content: "Four structured phases and two validation gates take a raw CSV to an evaluated and documented model." },
      { property: "og:type", content: "article" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: HowItWorks,
});

const stages = [
  { n: "01", title: "Profile the dataset", body: "The input file is inspected for row counts, column types, missing values, duplicate structures and fields that are unsuitable for learning.", gate: "Validation gate · Data quality", gateBody: "Detected quality issues initiate a repair step. The revised dataset is assessed again before processing continues." },
  { n: "02", title: "Prepare and frame", body: "Unusable columns are excluded, missing values are handled, features are typed, and the prediction task is identified as classification or regression.", gate: null, gateBody: "" },
  { n: "03", title: "Evaluate and optimize", body: "Candidate models are compared with cross-validation. The selected model is then evaluated on held-out data that was not used during training.", gate: "Validation gate · Performance", gateBody: "A score below the task threshold initiates hyperparameter optimization. Only a measurable improvement is retained." },
  { n: "04", title: "Interpret and document", body: "Recorded diagnostics and metrics are converted into a grounded interpretation, then compiled with the configuration and feature decisions into a final report.", gate: null, gateBody: "" },
];

function HowItWorks() {
  return (
    <div className="mx-auto max-w-5xl px-5 pt-16">
      <p className="font-mono text-xs uppercase tracking-[0.2em] text-accent">Methodology</p>
      <h1 className="mt-3 max-w-3xl font-display text-5xl font-semibold leading-tight sm:text-6xl">A structured workflow from raw data to a documented model.</h1>
      <p className="mt-5 max-w-2xl text-lg leading-relaxed text-muted-foreground">Each phase produces inspectable outputs. Validation gates prevent poor-quality data or underperforming models from proceeding without further processing.</p>
      <ol className="relative mt-16 space-y-10 border-l border-primary/30 pl-8 sm:pl-12">
        {stages.map((stage) => (
          <li key={stage.n} className="relative">
            <span className="absolute -left-[2.6rem] top-1 grid h-8 w-8 place-items-center rounded-lg bg-primary font-mono text-xs font-semibold text-primary-foreground sm:-left-[3.6rem]">{stage.n}</span>
            <article className="rounded-3xl border border-border bg-card/90 p-7 shadow-soft">
              <h2 className="font-display text-3xl font-semibold">{stage.title}</h2>
              <p className="mt-3 leading-relaxed text-muted-foreground">{stage.body}</p>
              {stage.gate && (
                <div className="mt-5 rounded-2xl border border-accent/40 bg-accent/5 p-4">
                  <p className="font-mono text-xs uppercase tracking-widest text-accent">{stage.gate}</p>
                  <p className="mt-2 text-sm leading-relaxed">{stage.gateBody}</p>
                </div>
              )}
            </article>
          </li>
        ))}
      </ol>
      <div className="mt-14 text-center">
        <Link to="/studio" className="inline-flex items-center gap-2 rounded-full bg-primary px-6 py-3 font-semibold text-primary-foreground shadow-soft">
          Open Studio <ArrowRight className="h-4 w-4" />
        </Link>
      </div>
    </div>
  );
}
