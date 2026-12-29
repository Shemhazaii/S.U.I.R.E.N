import type { MetadataRoute } from "next";

export default function manifest(): MetadataRoute.Manifest {
  return {
    name: "Suiren Translate",
    short_name: "Suiren",
    description: "Manga translator",
    start_url: "/",
    display: "standalone",
    background_color: "#F4F7F6",
    theme_color: "#14334A",
    icons: [
      { src: "/icon-192.png", sizes: "192x192", type: "image/png" },
      { src: "/icon-512.png", sizes: "512x512", type: "image/png" },
      { src: "/icon-512.png", sizes: "512x512", type: "image/png", purpose: "maskable" },
    ],
  };
}
