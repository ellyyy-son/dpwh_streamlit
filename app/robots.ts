import type { MetadataRoute } from "next";

/**
 * Keeps crawlers out of the parts of the site that would cost server CPU at
 * scale: 206k case files, filtered/paginated reports (an endless space of
 * query strings), CSV exports and the JSON API.
 *
 * Link-preview bots stay allowed everywhere so shared links still unfurl.
 */
const AI_CRAWLERS = [
  "GPTBot",
  "ChatGPT-User",
  "OAI-SearchBot",
  "ClaudeBot",
  "Claude-Web",
  "anthropic-ai",
  "CCBot",
  "Google-Extended",
  "PerplexityBot",
  "Bytespider",
  "Amazonbot",
  "Applebot-Extended",
  "meta-externalagent",
  "cohere-ai",
  "Diffbot",
  "ImagesiftBot",
  "Omgilibot",
  "Timpibot",
];

const PREVIEW_BOTS = [
  "facebookexternalhit",
  "facebookcatalog",
  "Twitterbot",
  "Slackbot",
  "Slackbot-LinkExpanding",
  "Discordbot",
  "LinkedInBot",
  "TelegramBot",
  "WhatsApp",
  "SkypeUriPreview",
];

export default function robots(): MetadataRoute.Robots {
  return {
    rules: [
      { userAgent: PREVIEW_BOTS, allow: "/" },
      { userAgent: AI_CRAWLERS, disallow: "/" },
      {
        userAgent: "*",
        allow: ["/", "/check", "/projects$", "/regions$", "/contractors$"],
        disallow: ["/api/", "/projects/", "/*?"],
      },
    ],
  };
}
