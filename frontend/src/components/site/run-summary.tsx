import { BadgeCheck } from "lucide-react";

interface Props {
  dataset: string;
  target: string;
  model: string;
  score: string;
  scoreLabel: string;
  task: string;
  iterations: string;
  runId: string;
}

/** A concise, formal summary of a completed model evaluation. */
export function RunSummary({ dataset, target, model, score, scoreLabel, task, iterations, runId }: Props) {
  return (
    <section aria-label="Model run summary" className="relative grid overflow-hidden rounded-3xl border border-primary/25 bg-card/90 text-card-foreground shadow-lift backdrop-blur-xl sm:grid-cols-[minmax(0,1fr)_11rem]">
      <div className="p-6 sm:p-7">
        <div className="flex items-center justify-between gap-4 font-mono text-[11px] uppercase tracking-[0.18em] text-muted-foreground">
          <span>Run summary</span>
          <span className="hidden sm:inline">{task}</span>
        </div>
        <dl className="mt-7 grid grid-cols-2 gap-5">
          <div className="min-w-0">
            <dt className="font-mono text-[11px] uppercase tracking-widest text-muted-foreground">Dataset</dt>
            <dd className="mt-1 truncate font-display text-lg font-semibold sm:text-xl">{dataset}</dd>
          </div>
          <div className="min-w-0">
            <dt className="font-mono text-[11px] uppercase tracking-widest text-muted-foreground">Target variable</dt>
            <dd className="mt-1 truncate font-display text-lg font-semibold sm:text-xl">{target}</dd>
          </div>
        </dl>
        <dl className="mt-7 grid grid-cols-[minmax(0,1.4fr)_minmax(0,0.8fr)_minmax(0,0.7fr)] gap-4 border-t border-border pt-5">
          <Field label="Selected model" value={model} />
          <Field label="Tuning" value={iterations} />
          <Field label="Run ID" value={runId} />
        </dl>
      </div>
      <div className="relative flex flex-col justify-between border-t border-signal-foreground/25 bg-signal p-6 text-signal-foreground sm:border-l sm:border-t-0">
        <span className="absolute -left-3 -top-3 hidden h-6 w-6 rounded-full bg-background sm:block" />
        <span className="absolute -bottom-3 -left-3 hidden h-6 w-6 rounded-full bg-background sm:block" />
        <p className="font-mono text-[11px] uppercase tracking-widest opacity-70">{scoreLabel}</p>
        <p className="mt-3 font-display text-5xl font-semibold leading-none tracking-tight">{score}</p>
        <div className="mt-5 flex items-center gap-2 border-t border-signal-foreground/20 pt-4 text-xs font-semibold">
          <BadgeCheck className="h-4 w-4" /> Evaluation complete
        </div>
      </div>
    </section>
  );
}

function Field({ label, value }: { label: string; value: string }) {
  return (
    <div className="min-w-0">
      <dt className="font-mono text-[10px] uppercase tracking-widest text-muted-foreground">{label}</dt>
      <dd className="mt-1 truncate text-sm font-semibold">{value}</dd>
    </div>
  );
}
