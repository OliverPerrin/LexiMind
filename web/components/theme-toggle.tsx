"use client";

import { useEffect, useSyncExternalStore } from "react";
import { Icon } from "./icons";

export const THEME_KEY = "leximind.theme";
type Theme = "dark" | "light";

function subscribe(onChange: () => void) {
  const observer = new MutationObserver(onChange);
  observer.observe(document.documentElement, {
    attributes: true,
    attributeFilter: ["data-theme"],
  });
  const followOtherTabs = (event: StorageEvent) => {
    if (event.key === THEME_KEY)
      document.documentElement.dataset.theme =
        event.newValue === "light" ? "light" : "dark";
  };
  window.addEventListener("storage", followOtherTabs);
  return () => {
    observer.disconnect();
    window.removeEventListener("storage", followOtherTabs);
  };
}
function currentTheme(): Theme {
  return document.documentElement.dataset.theme === "light" ? "light" : "dark";
}

/** Dark is the default; a reader's choice of light is kept in this browser. */
export function ThemeToggle() {
  const theme = useSyncExternalStore<Theme>(
    subscribe,
    currentTheme,
    () => "dark",
  );
  const next: Theme = theme === "dark" ? "light" : "dark";
  useEffect(() => {
    // Browsers that colour their toolbar from the page should match the theme.
    document
      .querySelector('meta[name="theme-color"]')
      ?.setAttribute(
        "content",
        getComputedStyle(document.documentElement).getPropertyValue("--bg"),
      );
  }, [theme]);
  return (
    <button
      className="theme-toggle"
      aria-label={`Switch to ${next} mode`}
      title={`Switch to ${next} mode`}
      onClick={() => {
        document.documentElement.dataset.theme = next;
        try {
          localStorage.setItem(THEME_KEY, next);
        } catch {
          // The choice still applies for this visit.
        }
      }}
    >
      <Icon name={theme === "dark" ? "sun" : "moon"} width="18" height="18" />
    </button>
  );
}
