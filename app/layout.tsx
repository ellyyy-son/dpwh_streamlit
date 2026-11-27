import type { Metadata } from "next";
import { IBM_Plex_Mono, IBM_Plex_Sans, Special_Elite } from "next/font/google";
import Link from "next/link";
import { MagnifierIcon } from "@/components/icons";
import { Nav } from "@/components/Nav";
import { ThemeToggle, themeInitScript } from "@/components/ThemeToggle";
import "./globals.css";

const body = IBM_Plex_Sans({ variable: "--font-body", subsets: ["latin"], weight: ["400", "500", "600", "700"] });
const mono = IBM_Plex_Mono({ variable: "--font-mono-face", subsets: ["latin"], weight: ["400", "500"] });
const typewriter = Special_Elite({ variable: "--font-typewriter", subsets: ["latin"], weight: "400" });

export const metadata: Metadata = {
  title: { default: "DPWH Case Files", template: "%s · DPWH Case Files" },
  description:
    "Risk and anomaly dashboard for DPWH infrastructure projects. Check projects, regions and contractors for unusual patterns.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      suppressHydrationWarning
      className={`${body.variable} ${mono.variable} ${typewriter.variable} h-full antialiased`}
    >
      <head>
        <script dangerouslySetInnerHTML={{ __html: themeInitScript }} />
      </head>
      <body className="flex min-h-full flex-col">
        <header className="border-b border-line-strong bg-folder/40">
          <div className="mx-auto flex max-w-7xl items-center justify-between gap-3 px-4 pb-3 pt-4 sm:px-6">
            <Link href="/" className="flex items-center gap-2.5 text-ink no-underline">
              <span className="grid size-9 place-items-center rounded-full border-2 border-ink">
                <MagnifierIcon width={18} height={18} />
              </span>
              <span className="leading-tight">
                <span className="font-display block text-lg sm:text-xl">DPWH Case Files</span>
                <span className="block text-xs text-muted">Project risk &amp; anomaly bureau</span>
              </span>
            </Link>
            <ThemeToggle />
          </div>
          <div className="mx-auto max-w-7xl">
            <Nav />
          </div>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-8 sm:px-6">{children}</main>

        <footer className="border-t border-line-strong bg-paper-2/60">
          <div className="mx-auto flex max-w-7xl flex-col gap-2 px-4 py-6 text-sm text-muted sm:flex-row sm:items-center sm:justify-between sm:px-6">
            <p>
              <span className="font-display text-ink">A flag is a lead, not a verdict.</span> Scores come from
              statistical models and point to projects worth a closer look. They are not findings of wrongdoing.
            </p>
            <p className="shrink-0">Developed by Elly Olegario</p>
          </div>
        </footer>
      </body>
    </html>
  );
}
