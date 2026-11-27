import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// React plugin enables fast refresh (state-preserving hot reload) during development.
export default defineConfig({
  plugins: [react()],
  server: { host: "127.0.0.1", port: 5173 },
});
