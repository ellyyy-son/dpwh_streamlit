import type { Metadata } from "next";
import { Geist, Geist_Mono, Instrument_Serif } from "next/font/google";
import Link from "next/link";
import { LogoMark } from "@/components/icons";
import { Nav } from "@/components/Nav";
import { ThemeToggle, themeInitScript } from "@/components/ThemeToggle";
import "./globals.css";

const body = Geist({ variable: "--font-body", subsets: ["latin"] });
const mono = Geist_Mono({ variable: "--font-mono-face", subsets: ["latin"] });
const serif = Instrument_Serif({ variable: "--font-serif", subsets: ["latin"], weight: "400", style: ["normal", "italic"] });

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
      className={`${body.variable} ${mono.variable} ${serif.variable} h-full antialiased`}
    >
      <head>
        <script dangerouslySetInnerHTML={{ __html: themeInitScript }} />
      </head>
      <body className="flex min-h-full flex-col">
        <header className="sticky top-0 z-[1100] border-b border-line bg-[color-mix(in_srgb,var(--bg)_82%,transparent)] backdrop-blur-md">
          <div className="tape" aria-hidden />
          <div className="mx-auto flex max-w-7xl items-center gap-4 px-4 py-3 sm:px-6">
            <Link href="/" className="flex shrink-0 items-center gap-2.5 no-underline">
              <LogoMark className="size-8" />
              <span className="flex items-baseline gap-2">
                <span className="font-display text-[1.45rem] leading-none">Case Files</span>
                <span className="label-mono hidden rounded border border-line-strong px-1.5 py-0.5 text-[0.6rem] sm:inline">
                  DPWH
                </span>
              </span>
            </Link>
            <div className="hidden min-w-0 flex-1 justify-center lg:flex">
              <Nav />
            </div>
            <div className="ml-auto lg:ml-0">
              <ThemeToggle />
            </div>
          </div>
          <div className="border-t border-line px-2 py-2 lg:hidden">
            <Nav />
          </div>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-10 sm:px-6 sm:py-14">{children}</main>

        <footer className="border-t border-line">
          <div className="mx-auto flex max-w-7xl flex-col gap-3 px-4 py-8 text-sm text-muted sm:flex-row sm:items-center sm:justify-between sm:px-6">
            <p className="max-w-2xl">
              <span className="font-display text-lg text-ink">A flag is a lead, not a verdict.</span>{" "}
              Scores come from statistical models and point to projects worth a closer look. They are not findings of
              wrongdoing.
            </p>
            <p className="label-mono shrink-0">Developed by Elly Olegario</p>
          </div>
        </footer>
      </body>
    </html>
  );
}
