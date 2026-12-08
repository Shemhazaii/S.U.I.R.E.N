import type { NextConfig } from "next";

// Desktop (Tauri) build: NEXT_PUBLIC_SERVICE_URL points the static app at the
// Rust service, so no Next server features are needed → static export.
// Browser build keeps the full Next server (route-handler proxy, prefetching).
const DESKTOP = !!process.env.NEXT_PUBLIC_SERVICE_URL;

const shared = {
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

const nextConfig: NextConfig = DESKTOP
  ? {
      ...shared,
      output: "export",
      // keep the desktop export fully apart from the browser build so
      // `next start` (:3005) is never poisoned by export artifacts
      distDir: ".next-desktop",
      // Tauri's asset resolver maps "/" → index.html and "/jobs/" →
      // jobs/index.html deterministically with trailing slashes.
      trailingSlash: true,
    }
  : {
      ...shared,
      cacheComponents: true,
      partialPrefetching: true,
      // allow big manga ZIP uploads through proxy/middleware (service allows 500MB)
      experimental: {
        proxyClientMaxBodySize: 500 * 1024 * 1024,
      },
    };

export default nextConfig;
