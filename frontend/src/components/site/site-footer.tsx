import { Link } from "@tanstack/react-router";
import { Logo } from "./logo";

export function SiteFooter() {
  return (
    <footer className="mt-24 bg-ink text-ink-foreground">
      <div className="bg-grid-ink">
        <div className="mx-auto grid max-w-6xl gap-10 px-5 py-14 md:grid-cols-[2fr_1fr_1fr]">
          <div>
            <div className="flex items-center gap-2.5">
              <Logo className="h-8 w-8" />
              <span className="font-display text-xl">MLPilot</span>
            </div>
            <p className="mt-4 max-w-sm text-sm text-ink-foreground/70">
              From a raw CSV to a tuned, evaluated and explained model. Deterministic decisions, honest explanations.
            </p>
          </div>
          <div className="space-y-2 text-sm">
            <p className="font-mono text-xs uppercase tracking-widest text-signal">Product</p>
            <Link to="/studio" className="block text-ink-foreground/80 hover:text-ink-foreground">Studio</Link>
            <Link to="/how-it-works" className="block text-ink-foreground/80 hover:text-ink-foreground">How it works</Link>
          </div>
          <div className="space-y-2 text-sm">
            <p className="font-mono text-xs uppercase tracking-widest text-signal">Built with</p>
            <p className="text-ink-foreground/80">LangGraph · scikit-learn</p>
            <p className="text-ink-foreground/80">Optuna · MLflow · FastAPI</p>
          </div>
        </div>
        <div className="border-t border-ink-foreground/10 py-5 text-center font-mono text-xs text-ink-foreground/50">
          © {new Date().getFullYear()} MLPilot
        </div>
      </div>
    </footer>
  );
}
