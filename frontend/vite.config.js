import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  build: {
    outDir: "dist",
    emptyOutDir: true,
  },
  server: {
    // Same-origin requests during local development use the Dev API only.
    proxy: Object.fromEntries(
      ["/ui/config", "/auth/", "/chat/", "/work/", "/sources/", "/api/surveys/", "/health"]
        .map(path => [path, "http://127.0.0.1:8002"]),
    ),
  },
});
