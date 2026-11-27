import type { Metadata } from "next";
import { Archivo_Narrow, IBM_Plex_Mono, Public_Sans } from "next/font/google";
import Link from "next/link";
import { LogoMark } from "@/components/icons";
import { Nav } from "@/components/Nav";
import { ThemeToggle, themeInitScript } from "@/components/ThemeToggle";
import "./globals.css";

const body = Public_Sans({ variable: "--font-body", subsets: ["latin"] });
const headline = Archivo_Narrow({ variable: "--font-headline", subsets: ["latin"], weight: ["600", "700"] });
const mono = IBM_Plex_Mono({ variable: "--font-mono-face", subsets: ["latin"], weight: ["400", "500"] });

const DESCRIPTION =
  "Risk scores and anomaly flags for 206,053 DPWH infrastructure projects. Check projects, regions and contractors for unusual patterns.";

/** Public URL used for absolute links in previews. Override with NEXT_PUBLIC_SITE_URL. */
const SITE_URL = process.env.NEXT_PUBLIC_SITE_URL ?? "https://dpwh.ellyson.dev";

export const metadata: Metadata = {
  metadataBase: new URL(SITE_URL),
  title: { default: "DPWH Case Files", template: "%s · DPWH Case Files" },
  description: DESCRIPTION,
  applicationName: "DPWH Case Files",
  openGraph: {
    type: "website",
    siteName: "DPWH Case Files",
    locale: "en_PH",
    title: "DPWH Case Files",
    description: DESCRIPTION,
    url: "/",
  },
  twitter: {
    card: "summary_large_image",
    title: "DPWH Case Files",
    description: DESCRIPTION,
  },
};

export const viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#faf9f6" },
    { media: "(prefers-color-scheme: dark)", color: "#121212" },
  ],
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      suppressHydrationWarning
      className={`${body.variable} ${headline.variable} ${mono.variable} h-full antialiased`}
    >
      <head>
        <script dangerouslySetInnerHTML={{ __html: themeInitScript }} />
      </head>
      <body className="flex min-h-full flex-col">
        <header className="border-b border-ink">
          <div className="mx-auto max-w-6xl px-4 sm:px-6">
            <div className="flex items-center justify-between gap-4 py-4">
              <Link href="/" className="flex items-center gap-3 no-underline">
                <LogoMark className="size-9 shrink-0" />
                <span>
                  <span className="font-display block whitespace-nowrap text-[1.4rem] uppercase leading-none tracking-tight sm:text-[1.7rem]">
                    DPWH Case Files
                  </span>
                  <span className="mt-0.5 block text-xs text-muted">Project risk and anomaly tracker</span>
                </span>
              </Link>
              <ThemeToggle />
            </div>
            <Nav />
          </div>
        </header>

        <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-10 sm:px-6 sm:py-12">{children}</main>

        <footer className="border-t border-ink">
          <div className="mx-auto flex max-w-6xl flex-col gap-3 px-4 py-6 text-sm text-muted sm:flex-row sm:justify-between sm:px-6">
            <p className="max-w-2xl">
              <strong className="text-ink">A flag is a lead, not a verdict.</strong> Scores come from statistical models
              and point to projects worth a closer look. They are not findings of wrongdoing.
            </p>
            <p className="shrink-0">Developed by Elly Olegario</p>
          </div>
        </footer>
      </body>
    </html>
  );
}
