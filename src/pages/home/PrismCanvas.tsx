import React, { useEffect, useRef } from 'react';
import { setupCanvas, startLoop } from './canvasUtils';

/** 全站统一的 6 种语义色：白光经棱镜色散后一一对应 */
const RAYS = [
  { c: '#4F46E5', name: '靛紫' },
  { c: '#06B6D4', name: '棱镜青' },
  { c: '#059669', name: '内点' },
  { c: '#E11D48', name: '外点' },
  { c: '#D97706', name: '锚框' },
  { c: '#7C3AED', name: '掩码' },
];

/** 光学取景器内的棱镜色散动画 */
export const PrismCanvas: React.FC = () => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const { ctx, state, resize } = setupCanvas(canvas);
    if (!resize()) return;

    const stop = startLoop(canvas, (now) => {
      const { w, h } = state;
      if (w < 10) return;
      const t = now * 0.001;
      ctx.clearRect(0, 0, w, h);

      const s = Math.min(w * 0.2, h * 0.32);
      const px = w * 0.36;
      const py = h * 0.5;
      const A = [px, py - s];
      const B = [px - s * 0.95, py + s * 0.74];
      const C = [px + s * 0.95, py + s * 0.74];
      const E = [A[0] + (B[0] - A[0]) * 0.52, A[1] + (B[1] - A[1]) * 0.52];
      const X = [A[0] + (C[0] - A[0]) * 0.46, A[1] + (C[1] - A[1]) * 0.46];
      const src = [-4, E[1] + h * 0.2];

      // 入射白光
      ctx.save();
      ctx.lineCap = 'round';
      ctx.shadowColor = 'rgba(255, 255, 255, 0.85)';
      ctx.shadowBlur = 12;
      ctx.strokeStyle = 'rgba(248, 250, 252, 0.92)';
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.moveTo(src[0], src[1]);
      ctx.lineTo(E[0], E[1]);
      ctx.stroke();
      ctx.restore();

      // 沿入射光运动的光子
      for (let i = 0; i < 3; i++) {
        const k = (t * 0.55 + i / 3) % 1;
        const gx = src[0] + (E[0] - src[0]) * k;
        const gy = src[1] + (E[1] - src[1]) * k;
        ctx.beginPath();
        ctx.arc(gx, gy, 2.6, 0, Math.PI * 2);
        ctx.fillStyle = '#FFFFFF';
        ctx.shadowColor = '#FFFFFF';
        ctx.shadowBlur = 10;
        ctx.fill();
        ctx.shadowBlur = 0;
      }

      // 棱镜内部折射
      ctx.strokeStyle = 'rgba(226, 232, 240, 0.7)';
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(E[0], E[1]);
      ctx.lineTo(X[0], X[1]);
      ctx.stroke();

      // 出射色散：右侧留出标签列，光线终点与色名一一对应
      const labelX = w - 62;
      const rayEndX = labelX - 8;
      const top = 22;
      const gap = (h - 44) / (RAYS.length - 1);
      RAYS.forEach((ray, i) => {
        const yEnd = top + i * gap + Math.sin(t * 1.4 + i) * 1.2;

        ctx.save();
        ctx.shadowColor = ray.c;
        ctx.shadowBlur = 12;
        ctx.strokeStyle = ray.c;
        ctx.lineWidth = 2;
        ctx.setLineDash([7, 5]);
        ctx.lineDashOffset = -t * 34;
        ctx.beginPath();
        ctx.moveTo(X[0], X[1]);
        ctx.lineTo(rayEndX, yEnd);
        ctx.stroke();
        ctx.restore();

        ctx.beginPath();
        ctx.arc(rayEndX, yEnd, 3, 0, Math.PI * 2);
        ctx.fillStyle = ray.c;
        ctx.fill();

        ctx.font = '700 10px sans-serif';
        ctx.textAlign = 'left';
        ctx.fillStyle = ray.c;
        ctx.fillText(ray.name, labelX, yEnd + 3.5);
      });

      // 棱镜玻璃体
      const grad = ctx.createLinearGradient(A[0], A[1], C[0], C[1]);
      grad.addColorStop(0, 'rgba(148, 163, 184, 0.26)');
      grad.addColorStop(0.5, 'rgba(99, 102, 241, 0.14)');
      grad.addColorStop(1, 'rgba(6, 182, 212, 0.22)');
      ctx.beginPath();
      ctx.moveTo(A[0], A[1]);
      ctx.lineTo(C[0], C[1]);
      ctx.lineTo(B[0], B[1]);
      ctx.closePath();
      ctx.fillStyle = grad;
      ctx.fill();
      ctx.strokeStyle = 'rgba(226, 232, 240, 0.72)';
      ctx.lineWidth = 1.6;
      ctx.lineJoin = 'round';
      ctx.stroke();

      // 高光
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.5)';
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(A[0] - 2, A[1] + s * 0.3);
      ctx.lineTo(A[0] - s * 0.34, A[1] + s * 0.86);
      ctx.stroke();

      ctx.font = '700 9px monospace';
      ctx.textAlign = 'center';
      ctx.fillStyle = 'rgba(148, 163, 184, 0.9)';
      ctx.fillText('PRISM', px, B[1] + 14);
    });

    const onResize = () => resize();
    window.addEventListener('resize', onResize);
    return () => {
      stop();
      window.removeEventListener('resize', onResize);
    };
  }, []);

  return <canvas ref={canvasRef} className="ha-prism-canvas" aria-hidden="true" />;
};
