import { defineConfig } from 'vite';

export default defineConfig({
  server: {
    host: '127.0.0.1',
    proxy: {
      '^/api(?:/|$)': {
        target: 'http://127.0.0.1:8000',
        // The API compares the browser Origin with the incoming Host.
        changeOrigin: false,
        rewrite: (path) => path.replace(/^\/api/, '') || '/',
      },
    },
  },
  preview: { host: '127.0.0.1' },
});
