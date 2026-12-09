import path from "path";

import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const apiTarget = process.env.MNEMOS_API_PROXY_TARGET ?? "http://localhost:8000";

// 运营后台 dev server 固定 3000 端口 (后端 CORS 白名单已含 localhost:3000)
// 对话助手 (frontend-chat) 将使用 3001, 两者共用同一后端 8000
export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: { "@": path.resolve(__dirname, "./src") },
  },
  server: {
    port: 3000,
    proxy: {
      "/api": { target: apiTarget, changeOrigin: true },
      "/health": { target: apiTarget, changeOrigin: true },
    },
  },
  preview: {
    port: 3000,
    proxy: {
      "/api": { target: apiTarget, changeOrigin: true },
      "/health": { target: apiTarget, changeOrigin: true },
    },
  },
});
