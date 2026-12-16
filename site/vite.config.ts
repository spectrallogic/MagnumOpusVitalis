import { defineConfig } from "vite";

// GitHub Pages serves the repo at /MagnumOpusVitalis/. Override for local preview.
export default defineConfig({
  // Relative URLs work on GitHub project pages and in a local preview.
  base: "./",
  build: {
    outDir: "dist",
    assetsDir: "assets",
    sourcemap: false,
  },
});
