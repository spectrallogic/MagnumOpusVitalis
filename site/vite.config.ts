import { defineConfig } from "vite";

// GitHub Pages serves the repo at /MagnumOpusVitalis/. Override for local preview.
export default defineConfig({
  // Relative URLs work on GitHub project pages and in a local preview.
  base: "./",
  optimizeDeps: {
    exclude: ["@huggingface/transformers"],
  },
  worker: {
    format: "es",
  },
  build: {
    outDir: "dist",
    assetsDir: "assets",
    sourcemap: false,
  },
});
