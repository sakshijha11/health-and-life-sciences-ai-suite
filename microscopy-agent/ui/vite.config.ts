// Copyright © 2026 Intel Corporation. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// `npm run dev` proxies the API to the FastAPI server; `npm run build` emits ui/dist,
// which server.py serves on the same origin (no CORS needed in production).
export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy: { "/api": "http://127.0.0.1:8090" } },
  build: { outDir: "dist", sourcemap: false },
});
