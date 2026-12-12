import type { Point2D, SlicCenter } from '../../core/algorithms/clustering';

export interface SlicFrame {
  rgba: Uint8ClampedArray | null;
  labels?: Int32Array;
  centers: SlicCenter[];
  count: number;
  ms: number;
}

export const EMPTY_SLIC_FRAME: SlicFrame = { rgba: null, centers: [], count: 0, ms: 0 };

export function measureSlicDisplacement(labels: Int32Array, seeds: Point2D[], width: number) {
  const sums = seeds.map(() => ({ x: 0, y: 0, count: 0 }));
  for (let i = 0; i < labels.length; i++) {
    const sum = sums[labels[i]];
    if (!sum) continue;
    sum.x += i % width;
    sum.y += Math.floor(i / width);
    sum.count++;
  }

  const vectors = seeds.map((seed, index) => {
    const sum = sums[index];
    const center = sum.count ? { x: sum.x / sum.count, y: sum.y / sum.count } : seed;
    return { seed, center, distance: Math.hypot(center.x - seed.x, center.y - seed.y) };
  });
  let sumDistance = 0;
  let farthest = 0;
  for (let i = 0; i < vectors.length; i++) {
    sumDistance += vectors[i].distance;
    if (vectors[i].distance > vectors[farthest].distance) farthest = i;
  }
  return { vectors, average: sumDistance / Math.max(1, vectors.length), farthest };
}

// 简化 sRGB → CIELAB 转换，供 SLIC 5D 距离分解实时演算
function rgbToLab(r: number, g: number, b: number): [number, number, number] {
  const toLinear = (c: number) => {
    const v = c / 255;
    return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
  };
  const rl = toLinear(r);
  const gl = toLinear(g);
  const bl = toLinear(b);
  let x = (rl * 0.4124 + gl * 0.3576 + bl * 0.1805) / 0.95047;
  let y = rl * 0.2126 + gl * 0.7152 + bl * 0.0722;
  let z = (rl * 0.0193 + gl * 0.1192 + bl * 0.9505) / 1.08883;
  const f = (t: number) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  x = f(x);
  y = f(y);
  z = f(z);
  return [116 * y - 16, 500 * (x - y), 200 * (y - z)];
}

export function inspectSlicPixel(
  slicProbe: Point2D | null, slicState: SlicFrame, srcImg: ImageData, compactness: number, slicSpacing: number,
) {
  if (!slicProbe || !slicState.rgba) return null;
  const { width: w, height: h } = srcImg;
  const px = Math.max(0, Math.min(w - 1, slicProbe.x));
  const py = Math.max(0, Math.min(h - 1, slicProbe.y));
  const pIdx = (py * w + px) * 4;
  const pr = srcImg.data[pIdx];
  const pg = srcImg.data[pIdx + 1];
  const pb = srcImg.data[pIdx + 2];
  const assigned = slicState.centers[slicState.labels?.[pIdx / 4] ?? -1];
  if (!assigned) return null;
  const { r: cr, g: cg, b: cb } = assigned;
  const [l1, a1, b1] = rgbToLab(pr, pg, pb);
  const [l2, a2, b2] = rgbToLab(cr, cg, cb);
  const dc = Math.hypot(l1 - l2, a1 - a2, b1 - b2);
  const center = assigned;
  const ds = Math.hypot(px - center.x, py - center.y);
  const S = slicSpacing;
  const m = compactness;
  const D = Math.sqrt(dc * dc + Math.pow(ds / S, 2) * m * m);
  return {
    px,
    py,
    pixel: [pr, pg, pb] as [number, number, number],
    cluster: [cr, cg, cb] as [number, number, number],
    center,
    dc,
    ds,
    S,
    m,
    D,
  };
}
