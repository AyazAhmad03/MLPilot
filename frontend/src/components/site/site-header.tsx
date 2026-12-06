import { Link } from "@tanstack/react-router";
import { Logo } from "./logo";

const links = [
  { to: "/", label: "Overview" },
  { to: "/how-it-works", label: "How it works" },
  { to: "/studio", label: "Studio" },
] as const;

export function SiteHeader() {
  return (
    <header className="sticky top-0 z-40 border-b border-border/60 bg-background/75 backdrop-blur-md">
      <div className="mx-auto flex h-16 max-w-6xl items-center justify-between gap-4 px-5">
        <Link to="/" className="flex shrink-0 items-center gap-2.5">
          <Logo className="h-8 w-8" />
          <span className="font-display text-xl font-semibold">MLPilot</span>
        </Link>
        <nav className="hidden items-center gap-1 rounded-full border border-border bg-card/70 p-1 md:flex">
          {links.map((l) => (
            <Link
              key={l.to}
              to={l.to}
              activeOptions={{ exact: true }}
              className="rounded-full px-4 py-1.5 text-sm font-medium text-muted-foreground transition-colors hover:text-foreground"
              activeProps={{ className: "bg-primary !text-primary-foreground" }}
            >
              {l.label}
            </Link>
          ))}
        </nav>
        <Link
          to="/studio"
          className="shrink-0 rounded-full bg-accent px-4 py-2 text-sm font-semibold text-accent-foreground shadow-soft transition-transform hover:-translate-y-0.5"
        >
          Open Studio
        </Link>
      </div>
    </header>
  );
}
