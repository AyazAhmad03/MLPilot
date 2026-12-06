import { createFileRoute } from "@tanstack/react-router";
import { useEffect, useMemo, useRef, useState } from "react";
import { Check, FileUp, Loader2, Play, RotateCcw, Upload } from "lucide-react";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "../components/ui/tabs";
import { RunSummary } from "../components/site/run-summary";
import { checkApi, runPipeline, uploadCsv, API_URL } from "../lib/mlpilot-api";
import { DEMOS, NODE_PHASE, PHASES, type RunEvent, type RunResult } from "../lib/mlpilot-types";

export const Route = createFileRoute("/studio")({
  head: () => ({
    meta: [
      { title: "Studio — MLPilot" },
      { name: "description", content: "Pick a dataset and a target, then watch MLPilot build and explain your model." },
      { property: "og:title", content: "Studio — MLPilot" },
      { property: "og:description", content: "Pick a dataset and a target, then watch MLPilot build and explain your model." },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: Studio,
});

type Stage = "setup" | "running" | "done" | "error";

function pretty(k: string) {
  return k.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

function Studio() {
  const [live, setLive] = useState<boolean | null>(null);
  const [demo, setDemo] = useState<string | null>("iris");
  const [upload, setUpload] = useState<{ name: string; file_id: string; columns: string[] } | null>(null);
  const [target, setTarget] = useState("target");
  const [stage, setStage] = useState<Stage>("setup");
  const [events, setEvents] = useState<RunEvent[]>([]);
  const [result, setResult] = useState<RunResult | null>(null);
  const [error, setError] = useState("");
  const [uploading, setUploading] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    void checkApi().then(setLive);
  }, []);

  const columns = upload ? upload.columns : (DEMOS.find((d) => d.id === demo)?.columns ?? []);
  const sourceName = upload ? upload.name : (DEMOS.find((d) => d.id === demo)?.file ?? "data.csv");

  function pickDemo(id: string) {
    const d = DEMOS.find((x) => x.id === id);
    setDemo(id);
    setUpload(null);
    if (d) setTarget(d.target);
  }

  async function onFile(f: File | undefined) {
    if (!f) return;
    if (!live) {
      setError("Uploading your own file needs the MLPilot server running. Try a sample dataset meanwhile.");
      return;
    }
    setUploading(true);
    setError("");
    try {
      const r = await uploadCsv(f);
      setUpload({ name: f.name, ...r });
      setDemo(null);
      setTarget(r.columns[r.columns.length - 1] ?? "");
    } catch {
      setError("That file could not be read. Make sure it is a CSV.");
    } finally {
      setUploading(false);
    }
  }

  async function launch() {
    setStage("running");
    setEvents([]);
    setResult(null);
    setError("");
    try {
      const input = upload ? { file_id: upload.file_id, target } : { demo: demo ?? "iris", target };
      const r = await runPipeline(input, live === true, (e) => setEvents((prev) => [...prev, e]));
      setResult(r);
      setStage("done");
    } catch (e) {
      setError(e instanceof Error ? e.message : "The run stopped unexpectedly.");
      setStage("error");
    }
  }

  return (
    <div className="mx-auto max-w-6xl px-5 pt-12">
      <div className="grid grid-cols-[minmax(0,1fr)_auto] items-end gap-4">
        <div className="min-w-0">
          <p className="font-mono text-xs uppercase tracking-[0.2em] text-accent">Studio</p>
          <h1 className="mt-2 font-display text-4xl font-semibold sm:text-5xl">Configure your analysis</h1>
        </div>
        <ConnectionBadge live={live} />
      </div>

      {stage === "setup" || stage === "error" ? (
        <div className="mt-10 grid gap-6 lg:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
          <section className="rounded-3xl border border-border bg-card/90 p-6 shadow-soft sm:p-8">
            <StepLabel n="1" title="Choose your data" />
            <div className="mt-5 grid gap-3 sm:grid-cols-3">
              {DEMOS.map((d) => {
                const on = demo === d.id && !upload;
                return (
                  <button
                    key={d.id}
                    onClick={() => pickDemo(d.id)}
                    className={`rounded-2xl border p-4 text-left transition-all ${on ? "border-primary bg-primary text-primary-foreground shadow-lift" : "border-border bg-background hover:border-primary/50"}`}
                  >
                    <p className="font-display text-lg font-semibold">{d.label}</p>
                    <p className={`mt-1 text-xs ${on ? "text-primary-foreground/70" : "text-muted-foreground"}`}>{d.blurb}</p>
                  </button>
                );
              })}
            </div>
            <button
              onClick={() => fileRef.current?.click()}
              className={`mt-3 flex w-full items-center justify-center gap-3 rounded-2xl border-2 border-dashed p-6 text-sm transition-colors ${upload ? "border-accent bg-accent/10" : "border-border hover:border-accent"}`}
            >
              {uploading ? <Loader2 className="h-5 w-5 animate-spin" /> : upload ? <FileUp className="h-5 w-5 text-accent" /> : <Upload className="h-5 w-5 text-muted-foreground" />}
              <span className="font-medium">{upload ? upload.name : "Or upload your own CSV"}</span>
            </button>
            <input ref={fileRef} type="file" accept=".csv" className="hidden" onChange={(e) => void onFile(e.target.files?.[0])} />

            <div className="mt-8">
              <StepLabel n="2" title="Select the target variable" />
              <div className="mt-4 flex flex-wrap gap-2">
                {columns.map((c) => (
                  <button
                    key={c}
                    onClick={() => setTarget(c)}
                    className={`rounded-full border px-3.5 py-1.5 font-mono text-xs transition-colors ${target === c ? "border-accent bg-accent text-accent-foreground" : "border-border bg-background hover:border-accent"}`}
                  >
                    {c}
                  </button>
                ))}
              </div>
            </div>
            {error && <p className="mt-6 rounded-xl bg-destructive/10 p-3 text-sm text-destructive">{error}</p>}
          </section>

          <aside className="flex flex-col justify-between rounded-3xl bg-ink p-7 text-ink-foreground">
            <div>
              <StepLabel n="3" title="Run configuration" dark />
              <dl className="mt-6 space-y-4 text-sm">
                <Row k="Source" v={sourceName} />
                <Row k="Target" v={target || "—"} />
                <Row k="Workflow" v="4 phases · 2 validation gates" />
                <Row k="Mode" v={live ? "Live engine" : "Sample run"} />
              </dl>
            </div>
            <button
              disabled={!target || uploading}
              onClick={() => void launch()}
              className="mt-8 inline-flex items-center justify-center gap-2 rounded-full bg-signal px-6 py-3.5 font-semibold text-signal-foreground transition-transform hover:-translate-y-0.5 disabled:opacity-50"
            >
              <Play className="h-4 w-4" /> Run analysis
            </button>
          </aside>
        </div>
      ) : null}

      {stage !== "setup" && events.length > 0 && <RunProgress events={events} done={stage === "done"} />}

      {stage === "done" && result && <Results result={result} source={sourceName} onReset={() => setStage("setup")} />}
    </div>
  );
}

function ConnectionBadge({ live }: { live: boolean | null }) {
  return (
    <span title={API_URL} className="inline-flex shrink-0 items-center gap-2 rounded-full border border-border bg-card px-3 py-1.5 font-mono text-xs">
      <span className={`h-2 w-2 rounded-full ${live ? "bg-chart-3" : live === false ? "bg-accent" : "bg-muted-foreground animate-pulse-dot"}`} />
      {live === null ? "Checking engine" : live ? "Engine online" : "Sample mode"}
    </span>
  );
}

function StepLabel({ n, title, dark = false }: { n: string; title: string; dark?: boolean }) {
  return (
    <div className="flex items-center gap-3">
      <span className={`grid h-7 w-7 place-items-center rounded-full font-mono text-xs ${dark ? "bg-signal text-signal-foreground" : "bg-primary text-primary-foreground"}`}>{n}</span>
      <h2 className="font-display text-2xl font-semibold">{title}</h2>
    </div>
  );
}

function Row({ k, v }: { k: string; v: string }) {
  return (
    <div className="grid grid-cols-[6rem_minmax(0,1fr)] gap-3 border-b border-ink-foreground/10 pb-3">
      <dt className="font-mono text-xs uppercase tracking-widest text-ink-foreground/55">{k}</dt>
      <dd className="truncate font-medium">{v}</dd>
    </div>
  );
}

function RunProgress({ events, done }: { events: RunEvent[]; done: boolean }) {
  const last = events[events.length - 1];
  const current = last ? NODE_PHASE[last.node] : undefined;
  const reached = PHASES.findIndex((p) => p.id === current);
  const pct = done ? 100 : Math.min(95, ((reached + 0.5) / PHASES.length) * 100);
  const loops = events.filter((e) => e.pass > 1 && (e.node === "data_analysis" || e.node === "training")).length;

  return (
    <section className="mt-10 rounded-3xl border border-border bg-card/90 p-6 shadow-soft sm:p-8">
      <div className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-4">
        <h2 className="truncate font-display text-2xl font-semibold">{done ? "Analysis complete" : "Analysis in progress"}</h2>
        <span className="font-mono text-xs text-muted-foreground">{loops > 0 ? `${loops} optimization round${loops > 1 ? "s" : ""}` : "No additional optimization"}</span>
      </div>
      <div className="relative mt-10 h-1.5 rounded-full bg-muted">
        <div className="h-full rounded-full bg-linear-to-r from-primary to-accent transition-all duration-700" style={{ width: `${pct}%` }} />
      </div>
      <div className="mt-6 grid grid-cols-2 gap-4 md:grid-cols-4">
        {PHASES.map((p, i) => {
          const state = done || i < reached ? "done" : i === reached ? "on" : "idle";
          return (
            <div key={p.id} className={`rounded-2xl border p-4 transition-colors ${state === "on" ? "border-accent bg-accent/10" : state === "done" ? "border-primary/30 bg-primary/5" : "border-border"}`}>
              <div className="flex items-center gap-2">
                {state === "done" ? <Check className="h-4 w-4 text-primary" /> : state === "on" ? <Loader2 className="h-4 w-4 animate-spin text-accent" /> : <span className="h-4 w-4 rounded-full border border-border" />}
                <p className="font-semibold">{p.title}</p>
              </div>
              <p className="mt-1 text-xs text-muted-foreground">{p.caption}</p>
            </div>
          );
        })}
      </div>
      {last && (
        <p className="mt-6 truncate rounded-xl bg-muted px-4 py-3 font-mono text-xs">
          <span className="text-accent">›</span> {last.detail || pretty(last.node)}
        </p>
      )}
    </section>
  );
}

function Results({ result, source, onReset }: { result: RunResult; source: string; onReset: () => void }) {
  const metricEntries = Object.entries(result.metrics);
  const headline = metricEntries[0];
  const isPct = result.problem_type === "classification";
  const leaderboard = useMemo(
    () => Object.entries(result.cv_results).sort((a, b) => b[1].mean_score - a[1].mean_score),
    [result.cv_results],
  );
  const maxCv = Math.max(...leaderboard.map(([, r]) => Math.abs(r.mean_score)), 0.0001);

  return (
    <div className="mt-10 space-y-6 animate-rise">
      <RunSummary
        dataset={source}
        target={pretty(result.target)}
        model={result.best_model_name}
        score={headline ? (isPct ? `${(headline[1] * 100).toFixed(1)}%` : headline[1].toFixed(3)) : "—"}
        scoreLabel={headline ? pretty(headline[0]) : "Score"}
        task={result.problem_type}
        iterations={result.tuned ? "Applied" : "Not required"}
        runId={result.mlflow_run_id ? `#${result.mlflow_run_id.slice(0, 6)}` : "—"}
      />

      <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        {result.insight && (
          <section className="rounded-3xl border border-border bg-card/90 p-7 shadow-soft">
            <p className="font-mono text-xs uppercase tracking-widest text-accent">Model interpretation</p>
            <p className="mt-3 font-display text-xl leading-relaxed">{result.insight}</p>
          </section>
        )}
        <section className="rounded-3xl border border-border bg-card/90 p-7 shadow-soft">
          <p className="font-mono text-xs uppercase tracking-widest text-accent">Model leaderboard</p>
          <ul className="mt-5 space-y-4">
            {leaderboard.map(([name, r], i) => (
              <li key={name}>
                <div className="grid grid-cols-[minmax(0,1fr)_auto] gap-3 text-sm">
                  <span className={`truncate ${i === 0 ? "font-semibold" : ""}`}>{name}</span>
                  <span className="font-mono">{r.mean_score.toFixed(4)}</span>
                </div>
                <div className="mt-1.5 h-2 rounded-full bg-muted">
                  <div className={`h-full rounded-full ${i === 0 ? "bg-accent" : "bg-primary/40"}`} style={{ width: `${(Math.abs(r.mean_score) / maxCv) * 100}%` }} />
                </div>
              </li>
            ))}
          </ul>
        </section>
      </div>

      <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
        {metricEntries.map(([k, v]) => (
          <div key={k} className="rounded-2xl border border-border bg-background p-5">
            <p className="text-xs text-muted-foreground">{pretty(k)}</p>
            <p className="mt-1 font-display text-3xl font-semibold">{v.toFixed(4)}</p>
          </div>
        ))}
      </div>

      <section className="rounded-3xl border border-border bg-card/90 p-6 shadow-soft sm:p-8">
        <Tabs defaultValue="data">
          <TabsList>
            <TabsTrigger value="data">Data health</TabsTrigger>
            <TabsTrigger value="features">Features</TabsTrigger>
            <TabsTrigger value="report">Full report</TabsTrigger>
          </TabsList>
          <TabsContent value="data" className="mt-6">
            <div className="grid grid-cols-3 gap-4">
              <Mini k="Rows" v={String(result.rows)} />
              <Mini k="Missing cells" v={String(result.missing_cells)} />
              <Mini k="Columns dropped" v={String(result.dropped_columns.length)} />
            </div>
            {result.issues.length === 0 ? (
              <p className="mt-6 text-sm text-muted-foreground">No quality issues were found in this dataset.</p>
            ) : (
              <ul className="mt-6 divide-y divide-border">
                {result.issues.map((iss, i) => (
                  <li key={i} className="grid grid-cols-[5rem_minmax(0,1fr)] gap-4 py-3 text-sm">
                    <span className={`h-fit rounded-full px-2 py-0.5 text-center font-mono text-[11px] uppercase ${iss.severity === "high" ? "bg-destructive/15 text-destructive" : iss.severity === "medium" ? "bg-accent/15 text-accent" : "bg-muted text-muted-foreground"}`}>{iss.severity}</span>
                    <span className="min-w-0"><b className="font-semibold">{iss.column}</b> — {iss.detail}</span>
                  </li>
                ))}
              </ul>
            )}
          </TabsContent>
          <TabsContent value="features" className="mt-6 space-y-5">
            <Chips title="Numerical" items={result.numerical_columns} />
            <Chips title="Categorical" items={result.categorical_columns} />
            <Chips title="Dropped" items={result.dropped_columns} />
          </TabsContent>
          <TabsContent value="report" className="mt-6">
            <pre className="max-h-[28rem] overflow-auto rounded-2xl bg-ink p-5 font-mono text-xs leading-relaxed text-ink-foreground">{result.report}</pre>
          </TabsContent>
        </Tabs>
      </section>

      <div className="flex justify-center">
        <button onClick={onReset} className="inline-flex items-center gap-2 rounded-full border border-border bg-card px-6 py-3 font-semibold hover:bg-secondary">
          <RotateCcw className="h-4 w-4" /> Start a new analysis
        </button>
      </div>
    </div>
  );
}

function Mini({ k, v }: { k: string; v: string }) {
  return (
    <div className="rounded-2xl bg-muted p-4">
      <p className="text-xs text-muted-foreground">{k}</p>
      <p className="mt-1 font-display text-2xl font-semibold">{v}</p>
    </div>
  );
}

function Chips({ title, items }: { title: string; items: string[] }) {
  return (
    <div>
      <p className="font-mono text-xs uppercase tracking-widest text-muted-foreground">{title}</p>
      <div className="mt-2 flex flex-wrap gap-2">
        {items.length === 0 ? <span className="text-sm text-muted-foreground">None</span> : items.map((c) => <span key={c} className="rounded-full border border-border bg-background px-3 py-1 font-mono text-xs">{c}</span>)}
      </div>
    </div>
  );
}
