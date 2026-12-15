import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

// tasks-vision 1.3 在定时刷新和关闭模型时自动上报日志，没有公开的关闭选项。
// 仅在构建该模块时移除指定日志请求，保留队列清空逻辑和模型加载所需的网络接口。
function offlineVision(): Plugin {
  return {
    name: 'offline-mediapipe-vision',
    enforce: 'pre',
    transform(code, id) {
      if (!id.split('?')[0].endsWith('/@mediapipe/tasks-vision/vision_bundle.mjs')) return;
      const send = /this\.\w+\.send\(\{url:"https:\/\/odml\.pa\.googleapis\.com\/v1\/log"/g;
      const local = code.replace(send, 'void({url:""');
      if (local.includes('odml.pa.googleapis.com')) {
        this.error('MediaPipe 日志接口已变化，请检查离线构建配置。');
      }
      return { code: local, map: null };
    },
  };
}

export default defineConfig({
  base: './',
  plugins: [offlineVision(), react(), tailwindcss()],
  server: {
    watch: {
      ignored: ['**/docs/reference/**'],
    },
  },
  optimizeDeps: {
    entries: ['index.html', 'src/**/*.{ts,tsx}'],
    exclude: ['@mediapipe/tasks-vision'],
  },
  worker: {
    format: 'es',
  },
  build: {
    outDir: 'dist',
    assetsDir: 'assets',
    sourcemap: false,
    // The lazy face-api browser bundle includes TensorFlow.js in a single vendor file.
    chunkSizeWarningLimit: 1400,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes('node_modules/@vladmandic/face-api')) {
            return 'face-api';
          }
          if (id.includes('node_modules/zrender')) {
            return 'zrender';
          }
          if (id.includes('node_modules/katex')) {
            return 'katex';
          }
          if (id.includes('node_modules/echarts')) {
            return 'echarts';
          }
          if (
            id.includes('node_modules/react') ||
            id.includes('node_modules/react-dom') ||
            id.includes('node_modules/react-router') ||
            id.includes('node_modules/framer-motion')
          ) {
            return 'framework';
          }
        },
      },
    },
  },
});
