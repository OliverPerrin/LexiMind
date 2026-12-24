import Link from "next/link";

/**
 * The LexiMind mark: an open book standing in for the back of a wingback
 * armchair, with a ribbon bookmark marking the place.
 */
export function LogoMark({ size = 32 }: { size?: number }) {
  return (
    <svg
      className="logo-mark"
      width={size}
      height={size}
      viewBox="0 0 48 48"
      aria-hidden="true"
    >
      <g stroke="var(--logo-edge, transparent)" strokeWidth=".8">
        <path d="M24 12C19 8.2 13 7.8 8.5 10v21H24Z" fill="#f3e6cc" />
        <path d="M24 12c5-3.8 11-4.2 15.5-2v21H24Z" fill="#e6d5b4" />
      </g>
      <path
        d="M12 15.5c3-.9 6-.6 9 .9M12 20c3-.9 6-.6 9 .9M27 16.4c3-1.5 6-1.8 9-.9M27 20.9c3-1.5 6-1.8 9-.9"
        stroke="#b79f7a"
        strokeWidth=".9"
        fill="none"
        strokeLinecap="round"
      />
      <path d="M24 12v19" stroke="#8f3a20" strokeWidth="1.2" />
      <path d="M31.5 9.3h2.6V17l-1.3-1-1.3 1Z" fill="#e8904a" />
      <rect x="10" y="27.5" width="28" height="8.5" rx="3.5" fill="#d9633a" />
      <rect
        x="3.5"
        y="22.5"
        width="8.5"
        height="16.5"
        rx="4.2"
        fill="#c4552f"
      />
      <rect x="36" y="22.5" width="8.5" height="16.5" rx="4.2" fill="#c4552f" />
      <rect x="8" y="35.5" width="32" height="4.5" rx="1.5" fill="#8f3a20" />
      <path
        d="M10.5 40v4M37.5 40v4"
        stroke="#e0a458"
        strokeWidth="2.2"
        strokeLinecap="round"
      />
    </svg>
  );
}

export function Wordmark() {
  return <span className="brand-word">LexiMind</span>;
}

export function Logo() {
  return (
    <Link href="/" prefetch={false} className="brand" aria-label="LexiMind home">
      <LogoMark />
      <Wordmark />
    </Link>
  );
}
