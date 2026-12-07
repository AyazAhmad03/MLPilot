import { Fragment } from "react";
import { Lightbulb, ShieldCheck, ArrowRight, Sparkles } from "lucide-react";

const ICONS = [Lightbulb, ShieldCheck, ArrowRight];

/** Renders **bold** and `code` spans from the insight agent's markdown. */
function Inline({ text }: { text: string }) {
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return (
    <>
      {parts.map((p, i) =>
        p.startsWith("**") ? (
          <strong key={i} className="font-semibold text-foreground">{p.slice(2, -2)}</strong>
        ) : p.startsWith("`") ? (
          <code key={i} className="rounded-md bg-muted px-1.5 py-0.5 font-mono text-[0.85em] text-primary">{p.slice(1, -1)}</code>
        ) : (
          <Fragment key={i}>{p}</Fragment>
        ),
      )}
    </>
  );
}

/** Splits "1. **Title:** body 2. **Title:** body" into titled sections. */
export function parseInsight(text: string): { title: string; body: string }[] {
  const chunks = text.split(/(?:^|\s)(?=\d+\.\s+\*\*)/).map((c) => c.trim()).filter(Boolean);
  return chunks.map((c) => {
    const m = /^\d+\.\s+\*\*([^*]+?):?\*\*:?\s*([\s\S]*)$/.exec(c);
    return m ? { title: (m[1] ?? "").replace(/:$/, ""), body: m[2] ?? "" } : { title: "", body: c };
  });
}

export function InsightCard({ text }: { text: string }) {
  const sections = parseInsight(text);
  return (
    <section className="rounded-3xl border border-border bg-card/90 p-7 shadow-soft">
      <div className="flex items-center gap-2">
        <Sparkles className="h-4 w-4 text-accent" />
        <p className="font-mono text-xs uppercase tracking-widest text-accent">Model interpretation</p>
      </div>
      <ol className="mt-5 space-y-4">
        {sections.map((s, i) => {
          const Icon = ICONS[i % ICONS.length] ?? Lightbulb;
          return (
            <li key={i} className="grid grid-cols-[2.25rem_minmax(0,1fr)] gap-3">
              <span className="grid h-9 w-9 place-items-center rounded-xl border border-primary/30 bg-primary/10 text-primary">
                <Icon className="h-4 w-4" />
              </span>
              <div className="min-w-0">
                {s.title && <p className="font-display text-base font-semibold">{s.title}</p>}
                <p className="mt-1 text-sm leading-relaxed text-muted-foreground"><Inline text={s.body} /></p>
              </div>
            </li>
          );
        })}
      </ol>
    </section>
  );
}
