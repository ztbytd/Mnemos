import path from "path";

import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const apiTarget = process.env.MNEMOS_API_PROXY_TARGET ?? "http://localhost:8000";

// 对话助手 dev server 固定 3001 端口 (后端 CORS 白名单已含 localhost:3001)
// 运营后台 (frontend-admin) 使用 3000, 两者共用同一后端 8000
export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: { "@": path.resolve(__dirname, "./src") },
  },
  server: {
    port: 3001,
    proxy: {
      "/api": { target: apiTarget, changeOrigin: true },
      "/health": { target: apiTarget, changeOrigin: true },
    },
  },
  preview: {
    port: 3001,
    proxy: {
      "/api": { target: apiTarget, changeOrigin: true },
      "/health": { target: apiTarget, changeOrigin: true },
    },
  },
});
