import { Link } from "@tanstack/react-router";
import { ArrowUpRight, Github, Mail } from "lucide-react";
import { Logo } from "./logo";

const socialLinks = [
  {
    label: "Email",
    handle: "ayazahmad5652@gmail.com",
    href: "mailto:ayazahmad5652@gmail.com",
    icon: Mail,
  },
  {
    label: "GitHub",
    handle: "@AyazAhmad03",
    href: "https://github.com/AyazAhmad03",
    icon: Github,
  },
];

export function SiteFooter() {
  return (
    <footer className="relative mt-24 overflow-hidden border-t border-ink-foreground/10 bg-ink text-ink-foreground">
      <div
        className="pointer-events-none absolute inset-0 bg-grid-ink opacity-60"
        aria-hidden="true"
      />
      <div
        className="pointer-events-none absolute -left-24 top-0 h-64 w-64 rounded-full bg-primary/[0.055] blur-3xl"
        aria-hidden="true"
      />

      <div className="relative mx-auto max-w-6xl px-5 pb-7 pt-14 sm:pt-16">
        <div className="grid gap-12 pb-12 md:grid-cols-[1.25fr_0.65fr_1.1fr] md:gap-10">
          <div>
            <Link
              to="/"
              className="inline-flex items-center gap-3"
              aria-label="MLPilot home"
            >
              <Logo className="h-10 w-10" />
              <span>
                <span className="block font-display text-2xl font-semibold tracking-tight">
                  MLPilot
                </span>
                <span className="mt-0.5 block font-mono text-[9px] uppercase tracking-[0.2em] text-primary/70">
                  Deterministic AutoML
                </span>
              </span>
            </Link>

            <p className="mt-5 max-w-sm text-sm leading-6 text-ink-foreground/65">
              From a raw CSV to a tuned, evaluated and explained model.
              Deterministic decisions, honest explanations.
            </p>

            <div className="mt-6 inline-flex items-center gap-2 rounded-full border border-ink-foreground/10 px-3 py-1.5 font-mono text-[10px] uppercase tracking-wider text-ink-foreground/50">
              <span className="h-1.5 w-1.5 rounded-full bg-signal" />
              Evidence over guesswork
            </div>
          </div>

          <nav aria-label="Footer navigation">
            <p className="font-mono text-[11px] uppercase tracking-[0.2em] text-signal">
              Explore
            </p>
            <div className="mt-5 space-y-3.5 text-sm">
              <Link
                to="/"
                className="block w-fit text-ink-foreground/65 transition-colors hover:text-primary"
              >
                Home
              </Link>
              <Link
                to="/studio"
                className="block w-fit text-ink-foreground/65 transition-colors hover:text-primary"
              >
                Studio
              </Link>
              <Link
                to="/how-it-works"
                className="block w-fit text-ink-foreground/65 transition-colors hover:text-primary"
              >
                How it works
              </Link>
            </div>
          </nav>

          <div>
            <p className="font-mono text-[11px] uppercase tracking-[0.2em] text-signal">
              Connect
            </p>
            <p className="mt-3 text-sm text-ink-foreground/50">
              Follow the project or get in touch.
            </p>

            <div className="mt-5 grid gap-2.5">
              {socialLinks.map((link) => {
                const Icon = link.icon;
                const external = !link.href.startsWith("mailto:");

                return (
                  <a
                    key={link.label}
                    href={link.href}
                    target={external ? "_blank" : undefined}
                    rel={external ? "noopener noreferrer" : undefined}
                    aria-label={`${link.label}: ${link.handle}`}
                    className="group flex items-center gap-3 rounded-xl border border-ink-foreground/10 bg-ink-foreground/[0.025] px-3.5 py-3 transition-colors hover:border-primary/35 hover:bg-primary/[0.06] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal/70"
                  >
                    <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-ink-foreground/[0.05] text-primary">
                      <Icon className="h-4 w-4" />
                    </span>

                    <span className="min-w-0">
                      <span className="block text-sm font-medium">
                        {link.label}
                      </span>
                      <span className="block truncate font-mono text-[10px] text-ink-foreground/45">
                        {link.handle}
                      </span>
                    </span>

                    <ArrowUpRight className="ml-auto h-3.5 w-3.5 shrink-0 text-ink-foreground/35 transition-all group-hover:-translate-y-0.5 group-hover:translate-x-0.5 group-hover:text-signal" />
                  </a>
                );
              })}
            </div>
          </div>
        </div>

        <div className="flex flex-col gap-3 border-t border-ink-foreground/10 pt-6 font-mono text-[10px] uppercase tracking-wider text-ink-foreground/40 sm:flex-row sm:items-center sm:justify-between">
          <p>© {new Date().getFullYear()} MLPilot. All rights reserved.</p>
          <p>
            CSV in
            <span className="mx-2 text-primary/50">/</span>
            Evidence out
          </p>
        </div>
      </div>
    </footer>
  );
}
