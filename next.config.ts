import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  cacheComponents: true,
  partialPrefetching: true,
  // The preprocessed dataset is read from disk at runtime; make sure it ships with every server function.
  outputFileTracingIncludes: {
    "/**": ["./data/projects.json.gz"],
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
