import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const backend = process.env.GREYMIRROR_BACKEND ?? "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5180, // 5173 is often taken by other Vite projects
    proxy: {
      "/api": backend,
      "/ws": { target: backend.replace(/^http/, "ws"), ws: true },
    },
  },
});
