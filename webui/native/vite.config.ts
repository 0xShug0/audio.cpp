import { sveltekit } from '@sveltejs/kit/vite';
import { defineConfig } from 'vite';
import { modelHistoryPlugin } from './scripts/model_history_plugin.mjs';

export default defineConfig({
  plugins: [modelHistoryPlugin(), sveltekit()],
  server: {
    proxy: {
      '/health': 'http://127.0.0.1:8080',
      '/v1': 'http://127.0.0.1:8080'
    }
  },
  build: {
    target: 'es2022'
  }
});
