import { clampByte } from './imageOps';

export interface Point2D {
  x: number;
  y: number;
}

export interface MeanShift2DResult {
  trajectories: Point2D[][];
  centers: Point2D[];
  labels: number[];
  maxSteps: number;
}

/**
 * 2D 样本点高斯/平顶核密度估计质心漂移完整轨迹记录
 */
export function runMeanShift2D(
  points: Point2D[],
  bandwidth: number,
  maxIter = 25,
): MeanShift2DResult {
  if (points.length === 0) {
    return { trajectories: [], centers: [], labels: [], maxSteps: 0 };
  }

  const r = Math.max(8, bandwidth);
  const rSq = r * r;
  const sigmaSq = (r * 0.55) * (r * 0.55);
  const trajectories: Point2D[][] = [];
  const convergedPts: Point2D[] = [];
  let maxSteps = 1;

  for (const pt of points) {
    let cx = pt.x;
    let cy = pt.y;
    const path: Point2D[] = [{ x: cx, y: cy }];

    for (let it = 0; it < maxIter; it++) {
      let sumW = 0;
      let sumX = 0;
      let sumY = 0;

      for (const q of points) {
        const dx = q.x - cx;
        const dy = q.y - cy;
        const dSq = dx * dx + dy * dy;
        if (dSq <= rSq) {
          const w = Math.exp(-dSq / (2 * sigmaSq));
          sumW += w;
          sumX += q.x * w;
          sumY += q.y * w;
        }
      }

      if (sumW <= 1e-8) break;
      const nx = sumX / sumW;
      const ny = sumY / sumW;
      const shift = Math.hypot(nx - cx, ny - cy);
      cx = nx;
      cy = ny;
      path.push({ x: cx, y: cy });
      if (shift < 0.35) break;
    }

    trajectories.push(path);
    convergedPts.push(path[path.length - 1]);
    if (path.length > maxSteps) maxSteps = path.length;
  }

  // 合并收敛至相近峰值的簇中心
  const mergeThresh = r * 0.42;
  const centers: Point2D[] = [];
  const labels: number[] = [];

  for (const cp of convergedPts) {
    let foundIdx = -1;
    for (let i = 0; i < centers.length; i++) {
      if (Math.hypot(cp.x - centers[i].x, cp.y - centers[i].y) <= mergeThresh) {
        foundIdx = i;
        break;
      }
    }
    if (foundIdx === -1) {
      foundIdx = centers.length;
      centers.push({ x: cp.x, y: cp.y });
    }
    labels.push(foundIdx);
  }

  return { trajectories, centers, labels, maxSteps };
}

/**
 * 轻量级空间+色彩联合特征空间 Mean Shift 图像平滑与区域合并
 */
export function runImageMeanShift(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  spatialRadius = 8,
  colorRadius = 28,
  maxIter = 5,
): { segmentedRgba: Uint8ClampedArray; clusterCount: number } {
  const sr = Math.max(2, Math.min(18, Math.round(spatialRadius)));
  const crSq = Math.max(16, colorRadius * colorRadius);
  const srSq = sr * sr;
  const out = new Uint8ClampedArray(width * height * 4);

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const baseIdx = (y * width + x) * 4;
      let cx = x;
      let cy = y;
      let cr = rgba[baseIdx];
      let cg = rgba[baseIdx + 1];
      let cb = rgba[baseIdx + 2];

      for (let it = 0; it < maxIter; it++) {
        let sumX = 0;
        let sumY = 0;
        let sumR = 0;
        let sumG = 0;
        let sumB = 0;
        let count = 0;

        const ix = Math.round(cx);
        const iy = Math.round(cy);
        const y0 = Math.max(0, iy - sr);
        const y1 = Math.min(height - 1, iy + sr);
        const x0 = Math.max(0, ix - sr);
        const x1 = Math.min(width - 1, ix + sr);

        for (let ny = y0; ny <= y1; ny += 2) {
          for (let nx = x0; nx <= x1; nx += 2) {
            const ds = (nx - cx) * (nx - cx) + (ny - cy) * (ny - cy);
            if (ds > srSq) continue;
            const o = (ny * width + nx) * 4;
            const nr = rgba[o];
            const ng = rgba[o + 1];
            const nb = rgba[o + 2];
            const dc = (nr - cr) * (nr - cr) + (ng - cg) * (ng - cg) + (nb - cb) * (nb - cb);
            if (dc <= crSq) {
              sumX += nx;
              sumY += ny;
              sumR += nr;
              sumG += ng;
              sumB += nb;
              count++;
            }
          }
        }

        if (count === 0) break;
        const ncx = sumX / count;
        const ncy = sumY / count;
        const ncr = sumR / count;
        const ncg = sumG / count;
        const ncb = sumB / count;
        const shift = Math.abs(ncr - cr) + Math.abs(ncg - cg) + Math.abs(ncb - cb);
        cx = ncx;
        cy = ncy;
        cr = ncr;
        cg = ncg;
        cb = ncb;
        if (shift < 1.5) break;
      }

      out[baseIdx] = clampByte(cr);
      out[baseIdx + 1] = clampByte(cg);
      out[baseIdx + 2] = clampByte(cb);
      out[baseIdx + 3] = 255;
    }
  }

  // 量化统计主色调簇数量
  const colorBins = new Set<number>();
  for (let i = 0; i < width * height; i++) {
    const o = i * 4;
    const key = ((out[o] >> 4) << 8) | ((out[o + 1] >> 4) << 4) | (out[o + 2] >> 4);
    colorBins.add(key);
  }

  return { segmentedRgba: out, clusterCount: colorBins.size };
}

export interface SlicCenter {
  x: number;
  y: number;
  r: number;
  g: number;
  b: number;
}

export interface SlicResult {
  width: number;
  height: number;
  labels: Int32Array;
  centers: SlicCenter[];
  segmentedRgba: Uint8ClampedArray;
  superpixelCount: number;
}

/**
 * SLIC 超像素局部 2S×2S 搜索聚类迭代算法
 */
export function runSlicSuperpixels(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  options: { K: number; compactness: number; iterations: number },
): SlicResult {
  const K = Math.max(4, Math.min(400, Math.round(options.K)));
  const compactness = Math.max(1, Math.min(80, options.compactness));
  const iterations = Math.max(1, Math.min(12, Math.round(options.iterations)));

  const n = width * height;
  const step = Math.max(4, Math.round(Math.sqrt(n / K)));
  const centers: SlicCenter[] = [];

  for (let y = Math.floor(step / 2); y < height; y += step) {
    for (let x = Math.floor(step / 2); x < width; x += step) {
      // 在 3x3 邻域选择最小梯度点初始化种子，防止落在噪声/强边缘上
      let bestX = x;
      let bestY = y;
      let minGrad = Infinity;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = Math.max(1, Math.min(height - 2, y + dy));
        for (let dx = -1; dx <= 1; dx++) {
          const nx = Math.max(1, Math.min(width - 2, x + dx));
          const ox1 = (ny * width + (nx + 1)) * 4;
          const ox0 = (ny * width + (nx - 1)) * 4;
          const oy1 = ((ny + 1) * width + nx) * 4;
          const oy0 = ((ny - 1) * width + nx) * 4;
          const gx = rgba[ox1] - rgba[ox0];
          const gy = rgba[oy1] - rgba[oy0];
          const g = gx * gx + gy * gy;
          if (g < minGrad) {
            minGrad = g;
            bestX = nx;
            bestY = ny;
          }
        }
      }
      const o = (bestY * width + bestX) * 4;
      centers.push({
        x: bestX,
        y: bestY,
        r: rgba[o],
        g: rgba[o + 1],
        b: rgba[o + 2],
      });
    }
  }

  const labels = new Int32Array(n).fill(-1);
  const dists = new Float32Array(n);
  const invSpatialWeight = Math.pow(compactness / step, 2);

  for (let it = 0; it < iterations; it++) {
    dists.fill(Infinity);

    for (let ci = 0; ci < centers.length; ci++) {
      const c = centers[ci];
      const x0 = Math.max(0, Math.floor(c.x - step));
      const x1 = Math.min(width - 1, Math.ceil(c.x + step));
      const y0 = Math.max(0, Math.floor(c.y - step));
      const y1 = Math.min(height - 1, Math.ceil(c.y + step));

      for (let y = y0; y <= y1; y++) {
        for (let x = x0; x <= x1; x++) {
          const idx = y * width + x;
          const o = idx * 4;
          const dr = rgba[o] - c.r;
          const dg = rgba[o + 1] - c.g;
          const db = rgba[o + 2] - c.b;
          const dcSq = (dr * dr + dg * dg + db * db) * 0.33;
          const dsSq = (x - c.x) * (x - c.x) + (y - c.y) * (y - c.y);
          const d = dcSq + dsSq * invSpatialWeight;
          if (d < dists[idx]) {
            dists[idx] = d;
            labels[idx] = ci;
          }
        }
      }
    }

    // 更新簇中心
    const sumX = new Float64Array(centers.length);
    const sumY = new Float64Array(centers.length);
    const sumR = new Float64Array(centers.length);
    const sumG = new Float64Array(centers.length);
    const sumB = new Float64Array(centers.length);
    const cnt = new Int32Array(centers.length);

    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = y * width + x;
        const lbl = labels[idx];
        if (lbl < 0) continue;
        const o = idx * 4;
        sumX[lbl] += x;
        sumY[lbl] += y;
        sumR[lbl] += rgba[o];
        sumG[lbl] += rgba[o + 1];
        sumB[lbl] += rgba[o + 2];
        cnt[lbl]++;
      }
    }

    for (let ci = 0; ci < centers.length; ci++) {
      if (cnt[ci] > 0) {
        centers[ci] = {
          x: sumX[ci] / cnt[ci],
          y: sumY[ci] / cnt[ci],
          r: sumR[ci] / cnt[ci],
          g: sumG[ci] / cnt[ci],
          b: sumB[ci] / cnt[ci],
        };
      }
    }
  }

  // 合成均值着色与超像素轮廓叠加图
  const segmentedRgba = new Uint8ClampedArray(n * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      const lbl = Math.max(0, labels[idx]);
      const o = idx * 4;
      const isBorder =
        (x < width - 1 && labels[idx + 1] !== lbl) ||
        (y < height - 1 && labels[idx + width] !== lbl);
      if (isBorder) {
        segmentedRgba[o] = 6;
        segmentedRgba[o + 1] = 182;
        segmentedRgba[o + 2] = 212;
      } else {
        const c = centers[lbl];
        segmentedRgba[o] = clampByte(c.r);
        segmentedRgba[o + 1] = clampByte(c.g);
        segmentedRgba[o + 2] = clampByte(c.b);
      }
      segmentedRgba[o + 3] = 255;
    }
  }

  return {
    width,
    height,
    labels,
    centers,
    segmentedRgba,
    superpixelCount: centers.length,
  };
}

export interface KMeansStep2D {
  iter: number;
  centers: Point2D[];
  labels: number[];
  inertia: number;
}

/**
 * 2D K-Means 迭代过程白盒记录（供 BoVW 视觉词典聚类过程动画复用）
 */
export function runKMeans2DTrace(
  points: Point2D[],
  K: number,
  maxIter = 10,
  seed = 42,
): KMeansStep2D[] {
  if (points.length === 0 || K <= 0) return [];
  const kSafe = Math.min(K, points.length);

  // 确定性等距/随机种子初始化
  let s = seed >>> 0;
  const nextRand = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };

  const chosen = new Set<number>();
  let centers: Point2D[] = [];
  while (centers.length < kSafe) {
    const idx = Math.floor(nextRand() * points.length);
    if (!chosen.has(idx)) {
      chosen.add(idx);
      centers.push({ x: points[idx].x, y: points[idx].y });
    }
  }

  const history: KMeansStep2D[] = [];

  for (let it = 0; it < maxIter; it++) {
    const labels: number[] = [];
    let inertia = 0;

    for (const p of points) {
      let bestC = 0;
      let bestD = Infinity;
      for (let c = 0; c < kSafe; c++) {
        const dx = p.x - centers[c].x;
        const dy = p.y - centers[c].y;
        const d = dx * dx + dy * dy;
        if (d < bestD) {
          bestD = d;
          bestC = c;
        }
      }
      labels.push(bestC);
      inertia += bestD;
    }

    history.push({
      iter: it + 1,
      centers: centers.map((c) => ({ ...c })),
      labels,
      inertia: Number(inertia.toFixed(2)),
    });

    const nextCenters = centers.map((c) => ({ ...c }));
    const sx = new Float64Array(kSafe);
    const sy = new Float64Array(kSafe);
    const cnt = new Int32Array(kSafe);

    for (let i = 0; i < points.length; i++) {
      const c = labels[i];
      sx[c] += points[i].x;
      sy[c] += points[i].y;
      cnt[c]++;
    }

    let moved = 0;
    for (let c = 0; c < kSafe; c++) {
      if (cnt[c] > 0) {
        const nx = sx[c] / cnt[c];
        const ny = sy[c] / cnt[c];
        moved += Math.hypot(nx - centers[c].x, ny - centers[c].y);
        nextCenters[c] = { x: nx, y: ny };
      }
    }
    centers = nextCenters;
    if (moved < 0.05) break;
  }

  return history;
}
