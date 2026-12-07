import { Check, Copy, Info } from "lucide-react";
import { useState, type ReactNode } from "react";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "../ui/tabs";
import type { RunResult } from "../../lib/mlpilot-types";

const fmt = (v: unknown) => (typeof v === "number" ? (Number.isInteger(v) ? String(v) : v.toFixed(4)) : v == null ? "—" : String(v));

export function RunDetails({ result }: { result: RunResult }) {
  return (
    <section className="rounded-3xl border border-border bg-card/90 p-6 shadow-soft sm:p-8">
      <Tabs defaultValue="diagnostics">
        <TabsList className="h-auto flex-wrap">
          <TabsTrigger value="diagnostics">Diagnostics</TabsTrigger>
          <TabsTrigger value="data">Data & preparation</TabsTrigger>
          <TabsTrigger value="model">Model internals</TabsTrigger>
          <TabsTrigger value="tracking">Tracking & tuning</TabsTrigger>
          <TabsTrigger value="report">Full report</TabsTrigger>
        </TabsList>
        <TabsContent value="diagnostics" className="mt-7"><Diagnostics r={result} /></TabsContent>
        <TabsContent value="data" className="mt-7"><DataPrep r={result} /></TabsContent>
        <TabsContent value="model" className="mt-7"><ModelInternals r={result} /></TabsContent>
        <TabsContent value="tracking" className="mt-7"><Tracking r={result} /></TabsContent>
        <TabsContent value="report" className="mt-7"><Report text={result.report} /></TabsContent>
      </Tabs>
    </section>
  );
}

function H({ title, sub }: { title: string; sub?: string }) {
  return (
    <div className="mb-4">
      <h3 className="font-display text-lg font-semibold">{title}</h3>
      {sub && <p className="text-xs text-muted-foreground">{sub}</p>}
    </div>
  );
}

function Stat({ k, v, tone }: { k: string; v: ReactNode; tone?: "high" | "medium" | "low" }) {
  const c = tone === "high" ? "text-destructive" : tone === "medium" ? "text-accent" : tone === "low" ? "text-primary" : "";
  return (
    <div className="rounded-2xl border border-border bg-background/60 p-4">
      <p className="font-mono text-[10px] uppercase tracking-widest text-muted-foreground">{k}</p>
      <p className={`mt-1.5 font-display text-2xl font-semibold ${c}`}>{v}</p>
    </div>
  );
}

function Note({ children }: { children: ReactNode }) {
  return (
    <p className="flex items-start gap-2 rounded-xl border border-primary/20 bg-primary/5 px-4 py-3 text-sm text-muted-foreground">
      <Info className="mt-0.5 h-4 w-4 shrink-0 text-primary" /> <span>{children}</span>
    </p>
  );
}

function Table({ head, rows, numericFrom = 0 }: { head: string[]; rows: ReactNode[][]; numericFrom?: number }) {
  return (
    <div className="overflow-x-auto rounded-2xl border border-border">
      <table className="w-full text-sm">
        <thead className="bg-muted/60">
          <tr>{head.map((h, i) => <th key={i} className={`whitespace-nowrap px-4 py-2.5 font-mono text-[11px] font-medium uppercase tracking-wider text-muted-foreground ${i >= numericFrom && numericFrom > 0 ? "text-right" : "text-left"}`}>{h}</th>)}</tr>
        </thead>
        <tbody className="divide-y divide-border">
          {rows.map((r, i) => (
            <tr key={i} className="hover:bg-muted/30">
              {r.map((c, j) => <td key={j} className={`whitespace-nowrap px-4 py-2.5 ${j >= numericFrom && numericFrom > 0 ? "text-right font-mono" : ""}`}>{c}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const Chip = ({ children }: { children: ReactNode }) => (
  <span className="mr-1.5 inline-block rounded-full border border-border bg-background px-2.5 py-0.5 font-mono text-[11px]">{children}</span>
);

function SevPill({ s }: { s: string }) {
  const c = s === "high" ? "bg-destructive/15 text-destructive" : s === "medium" ? "bg-accent/15 text-accent" : "bg-primary/10 text-primary";
  return <span className={`rounded-full px-2.5 py-0.5 font-mono text-[10px] uppercase ${c}`}>{s}</span>;
}

function Diagnostics({ r }: { r: RunResult }) {
  const sev = r.severity ?? {
    high: r.issues.filter((i) => i.severity === "high").length,
    medium: r.issues.filter((i) => i.severity === "medium").length,
    low: r.issues.filter((i) => i.severity === "low").length,
  };
  const tp = r.target_profile ?? {};
  return (
    <div className="space-y-8">
      <div>
        <H title="Dataset overview" sub="Profiler findings from the analysis phase" />
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
          <Stat k="Rows profiled" v={r.rows} />
          <Stat k="Columns profiled" v={r.columns} />
          <Stat k="Missing cells" v={r.missing_cells} />
          <Stat k="Quality issues" v={r.issues.length} />
        </div>
      </div>
      <div>
        <H title="Issue severity" />
        <div className="grid grid-cols-3 gap-3">
          <Stat k="High" v={sev.high} tone="high" />
          <Stat k="Medium" v={sev.medium} tone="medium" />
          <Stat k="Low" v={sev.low} tone="low" />
        </div>
      </div>
      <div>
        <H title="Detected data-quality issues" />
        {r.issues.length === 0 ? <Note>No quality issues were found in this dataset.</Note> : (
          <Table head={["Type", "Column", "Severity", "Detail"]} rows={r.issues.map((i) => [
            <span className="font-mono text-xs">{i.type || "—"}</span>,
            i.column && i.column !== "None" ? i.column.split("|").map((c) => <Chip key={c}>{c}</Chip>) : <span className="text-muted-foreground">—</span>,
            <SevPill s={i.severity} />,
            i.detail,
          ])} />
        )}
      </div>
      {(r.correlated_pairs?.length ?? 0) > 0 && (
        <div>
          <H title="Highly correlated feature pairs" />
          <Table head={["Columns", "Detail"]} rows={(r.correlated_pairs ?? []).map((p) => [p.columns.map((c) => <Chip key={c}>{c}</Chip>), p.detail])} />
        </div>
      )}
      {Object.keys(tp).length > 0 && (
        <div>
          <H title="Target profile" />
          <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
            {Object.entries(tp).filter(([, v]) => typeof v !== "object").slice(0, 8).map(([k, v]) => <Stat key={k} k={k.replace(/_/g, " ")} v={fmt(v)} />)}
          </div>
        </div>
      )}
    </div>
  );
}

function DataPrep({ r }: { r: RunResult }) {
  return (
    <div className="space-y-8">
      <Note>{r.cleaned ? "The quality gate sent the data through cleaning before modelling." : "The quality gate was skipped, so nothing needed cleaning."}</Note>
      <div>
        <H title="Preparation overview" />
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
          <Stat k="Training rows" v={r.train_rows ?? "—"} />
          <Stat k="Testing rows" v={r.test_rows ?? "—"} />
          <Stat k="Numerical features" v={r.numerical_columns.length} />
          <Stat k="Categorical features" v={r.categorical_columns.length} />
        </div>
      </div>
      <div className="grid gap-5 md:grid-cols-3">
        {[["Numerical", r.numerical_columns], ["Categorical", r.categorical_columns], ["Dropped", r.dropped_columns]].map(([t, items]) => (
          <div key={t as string} className="rounded-2xl border border-border p-4">
            <p className="font-mono text-[10px] uppercase tracking-widest text-muted-foreground">{t as string}</p>
            <div className="mt-2 flex flex-wrap gap-y-1.5">{(items as string[]).length ? (items as string[]).map((c) => <Chip key={c}>{c}</Chip>) : <span className="text-sm text-muted-foreground">None</span>}</div>
          </div>
        ))}
      </div>
      {r.preview && (
        <div>
          <H title="Data preview" sub="First rows of the source file" />
          <Table head={["#", ...r.preview.columns]} numericFrom={1} rows={r.preview.rows.map((row, i) => [<span className="text-muted-foreground">{i}</span>, ...row.map(fmt)])} />
        </div>
      )}
    </div>
  );
}

function ModelInternals({ r }: { r: RunResult }) {
  const board = Object.entries(r.cv_results).sort((a, b) => b[1].mean_score - a[1].mean_score);
  const max = Math.max(...board.map(([, v]) => Math.abs(v.mean_score)), 0.0001);
  const cm = r.confusion_matrix;
  const cmMax = cm ? Math.max(...cm.flat(), 1) : 1;
  return (
    <div className="space-y-8">
      <div>
        <H title="Cross-validation scores" sub="Mean score across folds, best first" />
        <ul className="space-y-3">
          {board.map(([name, v], i) => (
            <li key={name} className="grid grid-cols-[9rem_minmax(0,1fr)_4.5rem] items-center gap-3 text-sm">
              <span className={`truncate ${i === 0 ? "font-semibold" : "text-muted-foreground"}`}>{name}</span>
              <div className="h-7 rounded-lg bg-muted">
                <div className={`h-full rounded-lg ${i === 0 ? "bg-linear-to-r from-accent/70 to-accent" : "bg-primary/35"}`} style={{ width: `${(Math.abs(v.mean_score) / max) * 100}%` }} />
              </div>
              <span className="text-right font-mono text-xs">{v.mean_score.toFixed(4)}</span>
            </li>
          ))}
        </ul>
      </div>
      {cm && cm.length > 0 && (
        <div>
          <H title="Confusion matrix (test set)" sub="Rows are true classes, columns are predictions" />
          <div className="overflow-x-auto">
            <div className="inline-grid gap-1.5" style={{ gridTemplateColumns: `4rem repeat(${cm.length}, minmax(4rem, 1fr))` }}>
              <span />
              {cm.map((_, j) => <span key={j} className="text-center font-mono text-[11px] text-muted-foreground">pred {j}</span>)}
              {cm.map((row, i) => [
                <span key={`l${i}`} className="self-center font-mono text-[11px] text-muted-foreground">true {i}</span>,
                ...row.map((v, j) => (
                  <span key={`${i}-${j}`} className={`grid h-14 place-items-center rounded-xl border font-mono text-base font-semibold ${i === j ? "border-primary/40" : "border-border"}`}
                    style={{ background: `color-mix(in oklab, var(${i === j ? "--primary" : "--accent"}) ${Math.round((v / cmMax) * (i === j ? 45 : 60))}%, transparent)` }}>
                    {v}
                  </span>
                )),
              ])}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function Tracking({ r }: { r: RunResult }) {
  const runs = r.mlflow_runs ?? [];
  const cols = runs[0] ? Object.keys(runs[0]) : [];
  const params = Object.entries(r.best_params ?? {});
  return (
    <div className="space-y-8">
      <div>
        <H title="MLflow experiment tracking" sub="Recent runs logged by the evaluation phase" />
        {runs.length === 0 ? <Note>No MLflow runs could be read from the local store.</Note> : (
          <Table head={cols.map((c) => c.replace("metrics.", ""))} rows={runs.map((x) => cols.map((c) => fmt(x[c])))} />
        )}
      </div>
      <div>
        <H title="Hyperparameter tuning" />
        {!r.tuned ? <Note>The tuning loop did not run. The first pass satisfied the performance gate.</Note> : (
          <div className="space-y-4">
            {r.tuning_history.length > 0 && (
              <Table head={["Attempt", "CV score", "Outcome"]} rows={r.tuning_history.map((h, i) => [String(i + 1), h.cv_score.toFixed(4), h.accepted ? <span className="text-primary">Accepted</span> : <span className="text-muted-foreground">Rejected</span>])} />
            )}
            {params.length > 0 && <Table head={["Parameter", "Value"]} rows={params.map(([k, v]) => [<span className="font-mono text-xs">{k}</span>, fmt(v)])} />}
          </div>
        )}
      </div>
    </div>
  );
}

function Report({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <div className="relative">
      <button
        onClick={() => void navigator.clipboard.writeText(text).then(() => { setCopied(true); setTimeout(() => setCopied(false), 1500); })}
        className="absolute right-3 top-3 inline-flex items-center gap-1.5 rounded-lg border border-ink-foreground/15 bg-ink px-2.5 py-1.5 text-xs text-ink-foreground"
      >
        {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />} {copied ? "Copied" : "Copy"}
      </button>
      <pre className="max-h-[32rem] overflow-auto rounded-2xl bg-ink p-6 font-mono text-xs leading-relaxed text-ink-foreground">{text}</pre>
    </div>
  );
}
