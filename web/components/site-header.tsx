import { Logo } from "./logo";
import { ThemeToggle } from "./theme-toggle";

export function SiteHeader({ children }: { children?: React.ReactNode }) {
  return (
    <header className="site-header">
      <div className="page-width header-inner">
        <Logo />
        {children}
        <ThemeToggle />
      </div>
    </header>
  );
}
