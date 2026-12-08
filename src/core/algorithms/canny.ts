import { clampByte, rgbaToGrayscale } from './imageOps';

export interface CannyOptions {
  sigma: number;
  lowThreshold: number;
  highThreshold: number;
}

/**
 * edgeClass 编码规范：
 * 0 = 非边缘背景
 * 1 = 弱边缘经由 8 邻域连接到强边缘（滞后保留）
 * 2 = 强边缘（>= highThreshold）
 * 3 = 孤立弱边缘（在 [low, high) 之间但未连接强边缘，被抑制）
 */
export interface CannyPipelineResult {
  width: number;
  height: number;
  gray: Uint8ClampedArray;
  smoothed: Uint8ClampedArray;
  gradMag: Float32Array;
  gradDirBucket: Uint8Array; // 0: 0°, 1: 45°, 2: 90°, 3: 135°
  nms: Float32Array;
  edgeClass: Uint8Array;
  edgeParent: Int32Array;
  edgeHop: Uint16Array;
  counts: {
    strong: number;
    weakKept: number;
    weakSuppressed: number;
  };
}

export function buildGaussianKernel1D(sigma: number): Float32Array {
  const s = Math.max(0.3, Math.min(5.0, sigma));
  const radius = Math.max(1, Math.min(6, Math.ceil(2.5 * s)));
  const size = radius * 2 + 1;
  const k = new Float32Array(size);
  let sum = 0;
  const twoSigmaSq = 2 * s * s;
  for (let i = -radius; i <= radius; i++) {
    const v = Math.exp(-(i * i) / twoSigmaSq);
    k[i + radius] = v;
    sum += v;
  }
  for (let i = 0; i < size; i++) k[i] /= sum;
  return k;
}

export function gaussianBlurSeparable(
  gray: Uint8ClampedArray,
  width: number,
  height: number,
  sigma: number,
): Uint8ClampedArray {
  const k = buildGaussianKernel1D(sigma);
  const radius = (k.length - 1) >> 1;
  const tmp = new Float32Array(width * height);
  const out = new Uint8ClampedArray(width * height);

  // 水平一维卷积
  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      let acc = 0;
      for (let i = -radius; i <= radius; i++) {
        const sx = Math.max(0, Math.min(width - 1, x + i));
        acc += gray[rowOff + sx] * k[i + radius];
      }
      tmp[rowOff + x] = acc;
    }
  }

  // 垂直一维卷积
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let acc = 0;
      for (let i = -radius; i <= radius; i++) {
        const sy = Math.max(0, Math.min(height - 1, y + i));
        acc += tmp[sy * width + x] * k[i + radius];
      }
      out[y * width + x] = clampByte(acc);
    }
  }

  return out;
}

export function runCanny5Steps(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  options: CannyOptions,
): CannyPipelineResult {
  const low = Math.min(options.lowThreshold, options.highThreshold);
  const high = Math.max(options.lowThreshold, options.highThreshold);

  // Step 1: 灰度化
  const gray = rgbaToGrayscale(rgba, width, height);

  // Step 2: 可分离高斯滤波去噪
  const smoothed = gaussianBlurSeparable(gray, width, height, options.sigma);

  // Step 3: Sobel 梯度幅值与 4 方向量化
  const n = width * height;
  const gradMag = new Float32Array(n);
  const gradDirBucket = new Uint8Array(n);

  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const tl = smoothed[(y - 1) * width + (x - 1)];
      const tc = smoothed[(y - 1) * width + x];
      const tr = smoothed[(y - 1) * width + (x + 1)];
      const ml = smoothed[y * width + (x - 1)];
      const mr = smoothed[y * width + (x + 1)];
      const bl = smoothed[(y + 1) * width + (x - 1)];
      const bc = smoothed[(y + 1) * width + x];
      const br = smoothed[(y + 1) * width + (x + 1)];

      const gx = -tl + tr - 2 * ml + 2 * mr - bl + br;
      const gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
      const idx = y * width + x;
      gradMag[idx] = Math.hypot(gx, gy) * 0.35; // 缩放至约 0..255 区间便于直观设置阈值

      let angle = (Math.atan2(gy, gx) * 180) / Math.PI;
      if (angle < 0) angle += 180;

      if (angle < 22.5 || angle >= 157.5) {
        gradDirBucket[idx] = 0; // 0° 左右邻域比较
      } else if (angle < 67.5) {
        gradDirBucket[idx] = 1; // 45° 对角比较
      } else if (angle < 112.5) {
        gradDirBucket[idx] = 2; // 90° 上下邻域比较
      } else {
        gradDirBucket[idx] = 3; // 135° 反对角比较
      }
    }
  }

  // Step 4: 沿梯度方向非极大值抑制 (NMS)
  const nms = new Float32Array(n);
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const idx = y * width + x;
      const mag = gradMag[idx];
      if (mag <= 0) continue;

      const dir = gradDirBucket[idx];
      let m1 = 0;
      let m2 = 0;
      if (dir === 0) {
        m1 = gradMag[idx - 1];
        m2 = gradMag[idx + 1];
      } else if (dir === 1) {
        m1 = gradMag[(y - 1) * width + (x - 1)];
        m2 = gradMag[(y + 1) * width + (x + 1)];
      } else if (dir === 2) {
        m1 = gradMag[(y - 1) * width + x];
        m2 = gradMag[(y + 1) * width + x];
      } else {
        m1 = gradMag[(y - 1) * width + (x + 1)];
        m2 = gradMag[(y + 1) * width + (x - 1)];
      }

      if (mag >= m1 && mag >= m2) {
        nms[idx] = mag;
      }
    }
  }

  // Step 5: 双阈值分类与 BFS 滞后边缘连接
  const edgeClass = new Uint8Array(n);
  const edgeParent = new Int32Array(n);
  edgeParent.fill(-1);
  const edgeHop = new Uint16Array(n);
  const queue: number[] = [];
  let strong = 0;

  for (let i = 0; i < n; i++) {
    const val = nms[i];
    if (val >= high) {
      edgeClass[i] = 2;
      queue.push(i);
      strong++;
    } else if (val >= low) {
      edgeClass[i] = 3; // 暂标为待连接弱边缘
    }
  }

  let head = 0;
  let weakKept = 0;
  while (head < queue.length) {
    const curr = queue[head++];
    const cx = curr % width;
    const cy = (curr - cx) / width;

    for (let dy = -1; dy <= 1; dy++) {
      const ny = cy + dy;
      if (ny < 0 || ny >= height) continue;
      for (let dx = -1; dx <= 1; dx++) {
        if (dx === 0 && dy === 0) continue;
        const nx = cx + dx;
        if (nx < 0 || nx >= width) continue;
        const nIdx = ny * width + nx;
        if (edgeClass[nIdx] === 3) {
          edgeClass[nIdx] = 1; // 激活为滞后连接边缘
          edgeParent[nIdx] = curr;
          edgeHop[nIdx] = edgeHop[curr] + 1;
          weakKept++;
          queue.push(nIdx);
        }
      }
    }
  }

  let weakSuppressed = 0;
  for (let i = 0; i < n; i++) {
    if (edgeClass[i] === 3) weakSuppressed++;
  }

  return {
    width,
    height,
    gray,
    smoothed,
    gradMag,
    gradDirBucket,
    nms,
    edgeClass,
    edgeParent,
    edgeHop,
    counts: { strong, weakKept, weakSuppressed },
  };
}


export interface CannyPixelInspection {
  x: number;
  y: number;
  index: number;
  r: number;
  g: number;
  b: number;
  gray: number;
  smoothed: number;
  gx: number;
  gy: number;
  magnitudeRaw: number;
  magnitude: number;
  angleDeg: number;
  dirBucket: number;
  dirLabel: string;
  nms: number;
  nmsNeighbors: Array<{ x: number; y: number; magnitude: number }>;
  isInterior: boolean;
  isLocalMax: boolean;
  edgeClass: number;
  edgeParentXY: [number, number] | null;
  edgeHop: number;
}

export function getCannyNmsNeighborPositions(
  width: number,
  height: number,
  x: number,
  y: number,
  dirBucket: number,
): Array<[number, number]> {
  if (x <= 0 || x >= width - 1 || y <= 0 || y >= height - 1) return [];
  if (dirBucket === 0) return [[x - 1, y], [x + 1, y]];
  if (dirBucket === 1) return [[x - 1, y - 1], [x + 1, y + 1]];
  if (dirBucket === 2) return [[x, y - 1], [x, y + 1]];
  return [[x + 1, y - 1], [x - 1, y + 1]];
}

export function inspectCannyPixel(
  res: CannyPipelineResult,
  rgba: Uint8ClampedArray,
  x: number,
  y: number,
): CannyPixelInspection {
  const cx = Math.max(0, Math.min(res.width - 1, Math.round(x)));
  const cy = Math.max(0, Math.min(res.height - 1, Math.round(y)));
  const idx = cy * res.width + cx;
  const rgbaIdx = idx * 4;
  const isInterior = cx > 0 && cx < res.width - 1 && cy > 0 && cy < res.height - 1;

  let gx = 0;
  let gy = 0;
  if (isInterior) {
    const w = res.width;
    const tl = res.smoothed[(cy - 1) * w + (cx - 1)];
    const tc = res.smoothed[(cy - 1) * w + cx];
    const tr = res.smoothed[(cy - 1) * w + (cx + 1)];
    const ml = res.smoothed[cy * w + (cx - 1)];
    const mr = res.smoothed[cy * w + (cx + 1)];
    const bl = res.smoothed[(cy + 1) * w + (cx - 1)];
    const bc = res.smoothed[(cy + 1) * w + cx];
    const br = res.smoothed[(cy + 1) * w + (cx + 1)];
    gx = -tl + tr - 2 * ml + 2 * mr - bl + br;
    gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
  }

  const magnitudeRaw = Math.hypot(gx, gy);
  let angleDeg = (Math.atan2(gy, gx) * 180) / Math.PI;
  if (angleDeg < 0) angleDeg += 180;
  if (!isInterior || magnitudeRaw <= 0) angleDeg = 0;

  const dirBucket = res.gradDirBucket[idx];
  const positions = getCannyNmsNeighborPositions(res.width, res.height, cx, cy, dirBucket);
  const nmsNeighbors = positions.map(([nx, ny]) => ({
    x: nx,
    y: ny,
    magnitude: res.gradMag[ny * res.width + nx],
  }));
  const isLocalMax =
    isInterior &&
    res.gradMag[idx] > 0 &&
    nmsNeighbors.length === 2 &&
    res.gradMag[idx] >= nmsNeighbors[0].magnitude &&
    res.gradMag[idx] >= nmsNeighbors[1].magnitude;

  const parentIdx = res.edgeParent[idx];
  const edgeParentXY =
    parentIdx >= 0 ? ([parentIdx % res.width, Math.floor(parentIdx / res.width)] as [number, number]) : null;

  return {
    x: cx,
    y: cy,
    index: idx,
    r: rgba[rgbaIdx] ?? 0,
    g: rgba[rgbaIdx + 1] ?? 0,
    b: rgba[rgbaIdx + 2] ?? 0,
    gray: res.gray[idx],
    smoothed: res.smoothed[idx],
    gx,
    gy,
    magnitudeRaw,
    magnitude: res.gradMag[idx],
    angleDeg,
    dirBucket,
    dirLabel: ['0°', '45°', '90°', '135°'][dirBucket] ?? `${dirBucket}`,
    nms: res.nms[idx],
    nmsNeighbors,
    isInterior,
    isLocalMax,
    edgeClass: res.edgeClass[idx],
    edgeParentXY,
    edgeHop: res.edgeHop[idx],
  };
}

export function renderCannyStepRgba(
  res: CannyPipelineResult,
  stepIndex: number,
  showTriColorHysteresis = true,
): Uint8ClampedArray {
  const { width, height } = res;
  const n = width * height;
  const out = new Uint8ClampedArray(n * 4);

  if (stepIndex === 0 || stepIndex === 1) {
    const src = stepIndex === 0 ? res.gray : res.smoothed;
    for (let i = 0; i < n; i++) {
      const v = src[i];
      const o = i * 4;
      out[o] = v;
      out[o + 1] = v;
      out[o + 2] = v;
      out[o + 3] = 255;
    }
    return out;
  }

  if (stepIndex === 2) {
    // 梯度幅值与 4 方向伪彩色编码
    const dirColors: [number, number, number][] = [
      [6, 182, 212], // 0° 青
      [16, 185, 129], // 45° 绿
      [139, 92, 246], // 90° 紫
      [245, 158, 11], // 135° 橙
    ];
    for (let i = 0; i < n; i++) {
      const mag = Math.min(1, res.gradMag[i] / 140);
      const [cr, cg, cb] = dirColors[res.gradDirBucket[i]];
      const o = i * 4;
      out[o] = clampByte(cr * mag);
      out[o + 1] = clampByte(cg * mag);
      out[o + 2] = clampByte(cb * mag);
      out[o + 3] = 255;
    }
    return out;
  }

  if (stepIndex === 3) {
    // NMS 细化单像素脊线
    for (let i = 0; i < n; i++) {
      const v = clampByte(res.nms[i] * 1.35);
      const o = i * 4;
      out[o] = v;
      out[o + 1] = v;
      out[o + 2] = v;
      out[o + 3] = 255;
    }
    return out;
  }

  // Step 4 (第 5 步): 双阈值滞后连接（支持强/弱连接/孤立抑制三色解剖）
  for (let i = 0; i < n; i++) {
    const cls = res.edgeClass[i];
    const o = i * 4;
    if (cls === 2) {
      // 强边缘: 明亮荧光绿/白
      out[o] = showTriColorHysteresis ? 16 : 255;
      out[o + 1] = showTriColorHysteresis ? 235 : 255;
      out[o + 2] = showTriColorHysteresis ? 160 : 255;
    } else if (cls === 1) {
      // 滞后保留弱边缘: 琥珀金
      out[o] = showTriColorHysteresis ? 251 : 255;
      out[o + 1] = showTriColorHysteresis ? 191 : 255;
      out[o + 2] = showTriColorHysteresis ? 36 : 255;
    } else if (cls === 3 && showTriColorHysteresis) {
      // 被抑制的孤立弱边缘: 暗玫红
      out[o] = 225;
      out[o + 1] = 29;
      out[o + 2] = 72;
    } else {
      out[o] = 15;
      out[o + 1] = 21;
      out[o + 2] = 38;
    }
    out[o + 3] = 255;
  }
  return out;
}
