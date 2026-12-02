import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Project site: https://zkaibin.github.io/website/
// https://vite.dev/config/
export default defineConfig({
  base: '/website/',
  plugins: [react()],
  worker: {
    format: 'es',
  },
  optimizeDeps: {
    exclude: ['@huggingface/transformers', 'onnxruntime-web'],
  },
  server: {
    headers: {
      // Helpful for multi-threaded WASM when available
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'credentialless',
    },
  },
  preview: {
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'credentialless',
    },
  },
  assetsInclude: ['**/*.onnx', '**/*.wasm'],
})
