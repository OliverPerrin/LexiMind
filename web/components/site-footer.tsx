import Link from "next/link";
import { Icon } from "./icons";
import { LogoMark, Wordmark } from "./logo";

export function SiteFooter() {
  return (
    <footer className="site-footer page-width">
      <span className="footer-brand">
        <LogoMark size={22} />
        <Wordmark />
      </span>
      <p>An independent project for curious readers.</p>
      <Link href="/about">
        Sources &amp; the story behind it
        <Icon name="arrow" width="15" height="15" />
      </Link>
    </footer>
  );
}
