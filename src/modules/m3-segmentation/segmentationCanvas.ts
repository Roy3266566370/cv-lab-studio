import { getCannyNmsNeighborPositions, renderCannyStepRgba, type CannyPipelineResult, type CannyPixelInspection } from '../../core/algorithms/canny';
import type { Point2D } from '../../core/algorithms/clustering';
import type { SlicFrame, measureSlicDisplacement } from './slicInspection';

// 滞后连接逐圈扩散渲染：hop 内点亮强边缘种子与连通弱边缘，孤立弱边灰化熄灭
export function renderHysteresisDiffusion(
  res: CannyPipelineResult,
  hop: number,
  dark: boolean,
): Uint8ClampedArray {
  const n = res.width * res.height;
  const out = new Uint8ClampedArray(n * 4);
  const bg = dark ? [15, 21, 38] : [243, 246, 252];
  for (let i = 0; i < n; i++) {
    const cls = res.edgeClass[i];
    const o = i * 4;
    let c: number[] = bg;
    if (cls === 2) {
      c = dark ? [16, 235, 160] : [5, 150, 105];
    } else if (cls === 1) {
      c =
        res.edgeHop[i] <= hop
          ? dark
            ? [251, 191, 36]
            : [217, 119, 6]
          : dark
            ? [58, 64, 88]
            : [210, 218, 230];
    } else if (cls === 3) {
      c = dark ? [86, 40, 58] : [224, 200, 210];
    }
    out[o] = c[0];
    out[o + 1] = c[1];
    out[o + 2] = c[2];
    out[o + 3] = 255;
  }
  return out;
}

interface CanvasState {
  subAlgo: 'canny' | 'slic';
  step: number;
  srcImg: ImageData;
  cannyResult: CannyPipelineResult;
  showTriColor: boolean;
  slicSpacing: number;
  slicSeeds: Point2D[];
  slicDisplacement: ReturnType<typeof measureSlicDisplacement> | null;
  slicState: SlicFrame;
  showCenters: boolean;
  probe: CannyPixelInspection;
  darkSlot: boolean;
  effectiveHystHop: number;
  slicProbe: Point2D | null;
  slicDecomp: { center: Point2D } | null;
}

export function drawSegmentation(c: HTMLCanvasElement, {
  subAlgo, step, srcImg, cannyResult, showTriColor, slicSpacing, slicSeeds, slicDisplacement,
  slicState, showCenters, probe, darkSlot, effectiveHystHop, slicProbe, slicDecomp,
}: CanvasState) {
  const w = srcImg.width;
  const h = srcImg.height;
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  if (!ctx) return;

  if (subAlgo === 'canny') {
    const buf =
      step === 4 && showTriColor
        ? renderHysteresisDiffusion(cannyResult, effectiveHystHop, darkSlot)
        : renderCannyStepRgba(cannyResult, step, showTriColor);
    ctx.putImageData(new ImageData(new Uint8ClampedArray(buf), w, h), 0, 0);

    const px = probe.x;
    const py = probe.y;
    ctx.save();
    ctx.strokeStyle = '#22D3EE';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(px + 0.5, Math.max(0, py - 8));
    ctx.lineTo(px + 0.5, Math.min(h - 1, py + 8));
    ctx.moveTo(Math.max(0, px - 8), py + 0.5);
    ctx.lineTo(Math.min(w - 1, px + 8), py + 0.5);
    ctx.stroke();
    ctx.strokeStyle = 'rgba(34, 211, 238, 0.9)';
    ctx.strokeRect(px - 4.5, py - 4.5, 9, 9);

    // 滞后扩散：探针为弱保留边缘时绘制指向父像素的连接方向
    if (step === 4 && probe.edgeClass === 1 && probe.edgeParentXY) {
      ctx.save();
      ctx.strokeStyle = 'rgba(251, 191, 36, 0.95)';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(px + 0.5, py + 0.5);
      ctx.lineTo(probe.edgeParentXY[0] + 0.5, probe.edgeParentXY[1] + 0.5);
      ctx.stroke();
      ctx.restore();
    }

    if (step === 3) {
      const positions = getCannyNmsNeighborPositions(w, h, px, py, probe.dirBucket);
      ctx.fillStyle = '#F59E0B';
      for (const [nx, ny] of positions) {
        ctx.beginPath();
        ctx.arc(nx + 0.5, ny + 0.5, 3.1, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.restore();
  } else {
    ctx.putImageData(srcImg, 0, 0);
    if (step === 0) {
      ctx.strokeStyle = 'rgba(6, 182, 212, 0.72)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let x = slicSpacing; x < w; x += slicSpacing) {
        ctx.moveTo(x, 0);
        ctx.lineTo(x, h);
      }
      for (let y = slicSpacing; y < h; y += slicSpacing) {
        ctx.moveTo(0, y);
        ctx.lineTo(w, y);
      }
      ctx.stroke();
      ctx.fillStyle = '#F59E0B';
      for (const seed of slicSeeds) {
        ctx.beginPath();
        ctx.arc(seed.x, seed.y, 2, 0, Math.PI * 2);
        ctx.fill();
      }
    } else if (step === 1 && slicState.labels && slicState.centers.length > 0) {
      const probeX = Math.max(0, Math.min(w - 1, slicProbe?.x ?? Math.floor(w / 2)));
      const probeY = Math.max(0, Math.min(h - 1, slicProbe?.y ?? Math.floor(h / 2)));
      const label = slicState.labels[probeY * w + probeX];
      const center = slicState.centers[label] ?? slicDecomp?.center ?? slicState.centers[0];
      const focusLabel = label >= 0 ? label : Math.max(0, slicState.centers.indexOf(center));
      const pixels = new Uint8ClampedArray(srcImg.data);
      for (let i = 0; i < slicState.labels.length; i++) {
        const offset = i * 4;
        const active = slicState.labels[i] === focusLabel;
        pixels[offset] = pixels[offset] * (active ? 0.53 : 0.58);
        pixels[offset + 1] = pixels[offset + 1] * (active ? 0.53 : 0.58) + (active ? 86 : 0);
        pixels[offset + 2] = pixels[offset + 2] * (active ? 0.53 : 0.58) + (active ? 100 : 0);
      }
      ctx.putImageData(new ImageData(pixels, w, h), 0, 0);
      ctx.strokeStyle = '#FBBF24';
      ctx.lineWidth = 1.5;
      ctx.strokeRect(center.x - slicSpacing, center.y - slicSpacing, slicSpacing * 2, slicSpacing * 2);
      ctx.fillStyle = '#FBBF24';
      ctx.beginPath();
      ctx.arc(center.x, center.y, 3, 0, Math.PI * 2);
      ctx.fill();
    } else if (step === 2 && slicState.rgba && slicDisplacement) {
      ctx.putImageData(new ImageData(new Uint8ClampedArray(slicState.rgba), w, h), 0, 0);
      ctx.fillStyle = darkSlot ? 'rgba(15,23,42,0.67)' : 'rgba(255,255,255,0.72)';
      ctx.fillRect(0, 0, w, h);
      for (const { seed, center, distance } of slicDisplacement.vectors) {
        ctx.strokeStyle = darkSlot ? '#CBD5E1' : '#64748B';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.arc(seed.x, seed.y, 2.4, 0, Math.PI * 2);
        ctx.stroke();
        ctx.strokeStyle = darkSlot ? '#22D3EE' : '#0891B2';
        ctx.beginPath();
        ctx.moveTo(seed.x, seed.y);
        ctx.lineTo(center.x, center.y);
        if (distance > 6) {
          const angle = Math.atan2(center.y - seed.y, center.x - seed.x);
          ctx.lineTo(center.x - 4 * Math.cos(angle - 0.45), center.y - 4 * Math.sin(angle - 0.45));
          ctx.moveTo(center.x, center.y);
          ctx.lineTo(center.x - 4 * Math.cos(angle + 0.45), center.y - 4 * Math.sin(angle + 0.45));
        }
        ctx.stroke();
        ctx.fillStyle = darkSlot ? '#22D3EE' : '#0891B2';
        ctx.beginPath();
        ctx.arc(center.x, center.y, 2, 0, Math.PI * 2);
        ctx.fill();
      }
    } else if (step === 3 && slicState.rgba) {
      ctx.putImageData(new ImageData(new Uint8ClampedArray(slicState.rgba), w, h), 0, 0);
    }

    if (step === 3 && showCenters) {
      ctx.fillStyle = '#F59E0B';
      for (const pt of slicState.centers) {
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, 2.2, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // 点击超像素：黄色取样环 + 指向所属簇心的青色连线（5D 距离分解可视化）
    if ((step === 1 || step === 3) && slicProbe && slicState.rgba) {
      ctx.save();
      ctx.strokeStyle = '#FDE047';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(slicProbe.x + 0.5, slicProbe.y + 0.5, 6, 0, Math.PI * 2);
      ctx.stroke();
      if (slicDecomp) {
        ctx.setLineDash([3, 2]);
        ctx.strokeStyle = '#22D3EE';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(slicProbe.x + 0.5, slicProbe.y + 0.5);
        ctx.lineTo(slicDecomp.center.x + 0.5, slicDecomp.center.y + 0.5);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = '#22D3EE';
        ctx.beginPath();
        ctx.arc(slicDecomp.center.x + 0.5, slicDecomp.center.y + 0.5, 3, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }
  }
}
