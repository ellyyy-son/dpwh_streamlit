import { NextResponse } from "next/server";
import type { NextRequest } from "next/server";

/**
 * Turns bots away before any page is rendered, so crawler traffic doesn't
 * burn Vercel's Fast Origin Transfer. robots.ts asks politely; this enforces it.
 *
 * - AI crawlers and scrapers: blocked everywhere.
 * - Other bots (search engines etc.): allowed on the main pages only, blocked
 *   from the 206k case files, the API, and any URL with a query string.
 * - Link-preview bots: always allowed, so shared links still unfurl.
 */

const PREVIEW_BOTS =
  /facebookexternalhit|facebookcatalog|twitterbot|slackbot|discordbot|linkedinbot|telegrambot|whatsapp|skypeuripreview/i;

const ALWAYS_BLOCK =
  /gptbot|chatgpt-user|oai-searchbot|claudebot|claude-web|anthropic-ai|ccbot|google-extended|perplexitybot|bytespider|amazonbot|applebot-extended|meta-externalagent|cohere-ai|diffbot|imagesiftbot|omgilibot|timpibot|petalbot|semrushbot|ahrefsbot|mj12bot|dotbot|dataforseobot|blexbot|serpstatbot|python-requests|python-urllib|aiohttp|httpx|scrapy|curl\/|wget|go-http-client|java\/|okhttp|node-fetch|axios|headlesschrome|phantomjs|puppeteer|playwright/i;

const ANY_BOT = /bot|crawl|spider|slurp|scrape|fetch|archiver|monitor/i;

const blocked = () =>
  new NextResponse("Automated access is not allowed on this page.", {
    status: 403,
    headers: { "Content-Type": "text/plain", "X-Robots-Tag": "noindex" },
  });

export function proxy(request: NextRequest) {
  const ua = request.headers.get("user-agent") ?? "";

  // No user agent at all is almost always a script
  if (!ua) return blocked();
  if (PREVIEW_BOTS.test(ua)) return NextResponse.next();
  if (ALWAYS_BLOCK.test(ua)) return blocked();

  if (ANY_BOT.test(ua)) {
    const { pathname, search } = request.nextUrl;
    const expensive = pathname.startsWith("/projects/") || pathname.startsWith("/api/") || search.length > 0;
    if (expensive) return blocked();
  }

  return NextResponse.next();
}

export const config = {
  // Skip static files, images and metadata files (robots.txt must stay readable)
  matcher: ["/((?!_next/static|_next/image|favicon.ico|icon.svg|apple-icon.png|robots.txt|sitemap.xml).*)"],
};
