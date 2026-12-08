import { defineConfig } from "vitest/config";
import { loadEnv } from "vite";
import react from "@vitejs/plugin-react";
import basicSsl from "@vitejs/plugin-basic-ssl";
import { VitePWA } from "vite-plugin-pwa";

const network = {
  host: true,
  port: 5173,
  strictPort: true,
  proxy: { "/api": "http://127.0.0.1:8000", "/health": "http://127.0.0.1:8000" },
};
export default defineConfig(({ mode }) => ({
  plugins: [
    react(),
    ...(loadEnv(mode, ".", "VITE_").VITE_LAN_HTTPS !== "0" ? [basicSsl()] : []),
    VitePWA({
      registerType: "autoUpdate",
      manifest: {
        name: "Harvest Lens",
        short_name: "Harvest Lens",
        description: "Check vegetables for harvest readiness.",
        theme_color: "#10251a",
        background_color: "#10251a",
        display: "standalone",
        start_url: "/",
        icons: [192, 512].map((size) => ({
          src: "/icon-" + size + ".png",
          sizes: size + "x" + size,
          type: "image/png",
          purpose: "any maskable",
        })),
      },
      workbox: {
        globPatterns: ["**/*.{js,css,html,jpg,png,webp,woff2,webmanifest}"],
        navigateFallbackDenylist: [/^\/api\//, /^\/health(?:\?|$)/],
      },
    }),
  ],
  server: network,
  preview: network,
  test: {
    env: { VITE_MOCK: "0", VITE_USE_MOCK: "false", VITE_API_URL: "", VITE_API_BASE: "" },
    include: ["src/test/*.test.ts"],
  },
}));
