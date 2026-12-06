export function Logo({ className = "" }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" className={className} aria-hidden="true">
      <rect x="0.5" y="0.5" width="31" height="31" rx="8.5" fill="var(--card)" stroke="var(--primary)" strokeOpacity="0.28" />
      {/* Funnel M: two inputs converge into a single validated output. */}
      <path
        d="M7.6 24.2 V8.4 L16 19 L24.4 8.4 V24.2"
        fill="none"
        stroke="var(--primary)"
        strokeWidth="2.9"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="16" cy="23" r="2.8" fill="var(--accent)" />
    </svg>
  );
}
