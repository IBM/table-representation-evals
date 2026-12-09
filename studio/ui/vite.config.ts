import { defineConfig } from 'vite';

export default defineConfig(({ mode }) => ({
  base: mode === 'static' ? './' : '/',
  server: {
    port: 5173,
    strictPort: true,
    proxy: {
      '/api': 'http://127.0.0.1:8000',
      '/docs': 'http://127.0.0.1:8000',
    },
  },
  build: { outDir: mode === 'static' ? 'dist-static' : 'dist', emptyOutDir: true },
}));
