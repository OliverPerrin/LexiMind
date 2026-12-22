import type { Metadata, Viewport } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "LexiMind — Find your next book",
  description:
    "Find your next book through ideas, genres, and the books you already love. A small, thoughtfully sourced library for curious readers.",
  applicationName: "LexiMind",
};
export const viewport: Viewport = { themeColor: "#171615" };

// Dark is the default. A saved choice of light is applied before first paint.
const themeScript = `(function(){try{if(localStorage.getItem("leximind.theme")==="light")document.documentElement.setAttribute("data-theme","light")}catch(e){}})()`;

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" data-theme="dark" suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: themeScript }} />
      </head>
      <body>{children}</body>
    </html>
  );
}
