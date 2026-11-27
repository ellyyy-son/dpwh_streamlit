import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  cacheComponents: true,
  partialPrefetching: true,
  // Files read from disk at runtime (dataset, preview-image fonts) must ship with every server function.
  outputFileTracingIncludes: {
    "/**": ["./data/projects.json.gz", "./assets/fonts/*.ttf"],
  },
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
