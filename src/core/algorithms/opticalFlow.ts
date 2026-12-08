/**
 * 上机 7 · L1 纯前端 Lucas-Kanade 稀疏光流白盒引擎
 *
 * 约定：
 * - 灰度图为一维 Uint8Array（长度 = width * height），行优先；
 * - 图像坐标系 y 轴向下，因此光流角度 angleDeg = atan2(v, u) 的正方向为「向右为 0°、向下为 +90°」。
 */

export interface LkFlowOptions {
  /** 窗口半径（像素），窗口边长 = 2 * winRadius + 1 */
  winRadius: number;
  /** 网格采样步长（像素） */
  gridStep: number;
  /** 最小特征值阈值，低于该值判定为不可解点（平坦区 / 孔径问题） */
  minEigThresh: number;
  /** 速率上限（像素/帧），超过则截断异常尖峰，默认 40 */
  maxFlow?: number;
}

export type LkPointStatus =
  | 'ok'
  | 'flat'
  | 'aperture'
  | 'border'
  | 'singular'
  | 'clamped';

export interface LkFlowVector {
  x: number;
  y: number;
  u: number;
  v: number;
  speed: number;
  angleDeg: number;
  valid: boolean;
  lambdaMin: number;
  lambdaMax: number;
  status: LkPointStatus;
}

export interface LkFlowStats {
  totalCount: number;
  validCount: number;
  meanSpeed: number;
  maxSpeed: number;
  /** 低纹理平坦区被剔除的点数 */
  rejectedFlat: number;
  /** 一维边缘（孔径问题）被剔除的点数 */
  rejectedAperture: number;
  /** 窗口越界被剔除的点数 */
  rejectedBorder: number;
  /** 因速率超限被截断的点数 */
  clampedCount: number;
}

export interface LkFlowResult {
  width: number;
  height: number;
  winRadius: number;
  gridStep: number;
  minEigThresh: number;
  maxFlow: number;
  vectors: LkFlowVector[];
  stats: LkFlowStats;
  /** 时间差分 I_t 热力图（红 = 变亮，青 = 变暗） */
  itRgba: Uint8ClampedArray;
}

export interface LkPointInspection {
  x: number;
  y: number;
  winRadius: number;
  /** 窗口内参与累加的像素数 */
  pixelCount: number;
  sxx: number;
  syy: number;
  sxy: number;
  sxt: number;
  syt: number;
  det: number;
  lambdaMin: number;
  lambdaMax: number;
  u: number;
  v: number;
  speed: number;
  angleDeg: number;
  valid: boolean;
  status: LkPointStatus;
}

/** RGBA 图像数据转灰度（BT.601 亮度） */
export function rgbaToGray(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
): Uint8Array {
  const out = new Uint8Array(width * height);
  for (let i = 0, p = 0; i < out.length; i++, p += 4) {
    out[i] = Math.round(0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2]);
  }
  return out;
}

/** 在窗口内累加结构张量 M 与右端向量 [-s_xt, -s_yt] */
function accumulateWindow(
  ix: Float32Array,
  iy: Float32Array,
  it: Float32Array,
  width: number,
  height: number,
  cx: number,
  cy: number,
  winRadius: number,
): {
  pixelCount: number;
  sxx: number;
  syy: number;
  sxy: number;
  sxt: number;
  syt: number;
} {
  // 梯度需要左右/上下各 1 像素邻居，故窗口被夹紧到 [1, width-2] × [1, height-2]
  const x0 = Math.max(1, cx - winRadius);
  const x1 = Math.min(width - 2, cx + winRadius);
  const y0 = Math.max(1, cy - winRadius);
  const y1 = Math.min(height - 2, cy + winRadius);

  let pixelCount = 0;
  let sxx = 0;
  let syy = 0;
  let sxy = 0;
  let sxt = 0;
  let syt = 0;
  if (x0 <= x1 && y0 <= y1) {
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const i = y * width + x;
        const gx = ix[i];
        const gy = iy[i];
        const dt = it[i];
        sxx += gx * gx;
        syy += gy * gy;
        sxy += gx * gy;
        sxt += gx * dt;
        syt += gy * dt;
        pixelCount++;
      }
    }
  }
  return { pixelCount, sxx, syy, sxy, sxt, syt };
}

/** 由结构张量求解 (u, v) 并给出可解性判定 */
function solveFlow(
  acc: { pixelCount: number; sxx: number; syy: number; sxy: number; sxt: number; syt: number },
  minEigThresh: number,
  maxFlow: number,
): {
  u: number;
  v: number;
  speed: number;
  angleDeg: number;
  det: number;
  lambdaMin: number;
  lambdaMax: number;
  valid: boolean;
  status: LkPointStatus;
} {
  const { sxx, syy, sxy, sxt, syt } = acc;
  const det = sxx * syy - sxy * sxy;
  const trace = sxx + syy;
  const disc = Math.sqrt(Math.max(0, (sxx - syy) * (sxx - syy) + 4 * sxy * sxy));
  const lambdaMin = 0.5 * (trace - disc);
  const lambdaMax = 0.5 * (trace + disc);

  if (acc.pixelCount === 0) {
    return {
      u: 0, v: 0, speed: 0, angleDeg: 0, det, lambdaMin, lambdaMax, valid: false, status: 'border',
    };
  }
  if (lambdaMin < minEigThresh) {
    // 两个特征值都极小 → 低纹理平坦区；仅一个方向有梯度 → 一维边缘孔径问题
    const status: LkPointStatus = lambdaMax < minEigThresh * 2 ? 'flat' : 'aperture';
    return {
      u: 0, v: 0, speed: 0, angleDeg: 0, det, lambdaMin, lambdaMax, valid: false, status,
    };
  }
  if (Math.abs(det) < 1e-9) {
    return {
      u: 0, v: 0, speed: 0, angleDeg: 0, det, lambdaMin, lambdaMax, valid: false, status: 'singular',
    };
  }

  let u = (-syy * sxt + sxy * syt) / det;
  let v = (sxy * sxt - sxx * syt) / det;
  let speed = Math.hypot(u, v);
  let status: LkPointStatus = 'ok';
  if (speed > maxFlow) {
    const k = maxFlow / speed;
    u *= k;
    v *= k;
    speed = maxFlow;
    status = 'clamped';
  }
  const angleDeg = (Math.atan2(v, u) * 180) / Math.PI;
  return { u, v, speed, angleDeg, det, lambdaMin, lambdaMax, valid: true, status };
}

/**
 * 纯前端 Lucas-Kanade 稀疏光流求解
 *
 * 空间梯度取两帧中心差分的平均 Ix(x,y) = 1/2·[ (I1(x+1,y)-I1(x-1,y))/2 + (I2(x+1,y)-I2(x-1,y))/2 ]，
 * Iy 同理；时间差分 It = I2 - I1；在窗口内累加 2×2 结构张量 M 与右端 [-s_xt, -s_yt]^T 后求解 (u, v)。
 */
export function computeLucasKanadeFlow(
  prevGray: Uint8Array,
  nextGray: Uint8Array,
  width: number,
  height: number,
  opts: LkFlowOptions,
): LkFlowResult {
  const winRadius = Math.max(1, Math.round(opts.winRadius));
  const gridStep = Math.max(1, Math.round(opts.gridStep));
  const minEigThresh = Math.max(0, opts.minEigThresh);
  const maxFlow = opts.maxFlow ?? 40;

  const size = width * height;
  const ix = new Float32Array(size);
  const iy = new Float32Array(size);
  const it = new Float32Array(size);
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const i = y * width + x;
      // 两帧中心差分的平均：Ix = 1/2·[ (I1(x+1)-I1(x-1))/2 + (I2(x+1)-I2(x-1))/2 ]
      ix[i] =
        0.25 * (prevGray[i + 1] - prevGray[i - 1] + (nextGray[i + 1] - nextGray[i - 1]));
      iy[i] =
        0.25 *
        (prevGray[i + width] - prevGray[i - width] + (nextGray[i + width] - nextGray[i - width]));
      it[i] = nextGray[i] - prevGray[i];
    }
  }

  const vectors: LkFlowVector[] = [];
  const stats: LkFlowStats = {
    totalCount: 0,
    validCount: 0,
    meanSpeed: 0,
    maxSpeed: 0,
    rejectedFlat: 0,
    rejectedAperture: 0,
    rejectedBorder: 0,
    clampedCount: 0,
  };

  const offset = Math.floor(gridStep / 2);
  let speedSum = 0;
  for (let gy = offset; gy < height; gy += gridStep) {
    for (let gx = offset; gx < width; gx += gridStep) {
      const acc = accumulateWindow(ix, iy, it, width, height, gx, gy, winRadius);
      const solved = solveFlow(acc, minEigThresh, maxFlow);
      vectors.push({
        x: gx,
        y: gy,
        u: solved.u,
        v: solved.v,
        speed: solved.speed,
        angleDeg: solved.angleDeg,
        valid: solved.valid,
        lambdaMin: solved.lambdaMin,
        lambdaMax: solved.lambdaMax,
        status: solved.status,
      });

      stats.totalCount++;
      if (solved.valid) {
        stats.validCount++;
        speedSum += solved.speed;
        if (solved.speed > stats.maxSpeed) stats.maxSpeed = solved.speed;
        if (solved.status === 'clamped') stats.clampedCount++;
      } else if (solved.status === 'flat') {
        stats.rejectedFlat++;
      } else if (solved.status === 'aperture') {
        stats.rejectedAperture++;
      } else {
        stats.rejectedBorder++;
      }
    }
  }
  stats.meanSpeed = stats.validCount > 0 ? speedSum / stats.validCount : 0;

  return {
    width,
    height,
    winRadius,
    gridStep,
    minEigThresh,
    maxFlow,
    vectors,
    stats,
    itRgba: buildTemporalDiffRgba(prevGray, nextGray, width, height),
  };
}

/** 时间差分热力图：红 = 该像素变亮，青 = 该像素变暗 */
export function buildTemporalDiffRgba(
  prevGray: Uint8Array,
  nextGray: Uint8Array,
  width: number,
  height: number,
): Uint8ClampedArray {
  const size = width * height;
  const out = new Uint8ClampedArray(size * 4);
  for (let i = 0, p = 0; i < size; i++, p += 4) {
    const d = nextGray[i] - prevGray[i];
    const amp = Math.min(255, Math.abs(d) * 4);
    if (d > 0) {
      out[p] = amp;
      out[p + 1] = 0;
      out[p + 2] = 0;
    } else if (d < 0) {
      out[p] = 0;
      out[p + 1] = amp;
      out[p + 2] = amp;
    }
    out[p + 3] = 255;
  }
  return out;
}

/** 单点白盒数值解剖：供公式卡片 liveSubstitution 实时代入 */
export function inspectLkPoint(
  prevGray: Uint8Array,
  nextGray: Uint8Array,
  width: number,
  height: number,
  cx: number,
  cy: number,
  winRadius: number,
  minEigThresh = 0,
  maxFlow = 40,
): LkPointInspection {
  const r = Math.max(1, Math.round(winRadius));
  const px = Math.max(0, Math.min(width - 1, Math.round(cx)));
  const py = Math.max(0, Math.min(height - 1, Math.round(cy)));

  const size = width * height;
  const ix = new Float32Array(size);
  const iy = new Float32Array(size);
  const it = new Float32Array(size);
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const i = y * width + x;
      // 两帧中心差分的平均：Ix = 1/2·[ (I1(x+1)-I1(x-1))/2 + (I2(x+1)-I2(x-1))/2 ]
      ix[i] =
        0.25 * (prevGray[i + 1] - prevGray[i - 1] + (nextGray[i + 1] - nextGray[i - 1]));
      iy[i] =
        0.25 *
        (prevGray[i + width] - prevGray[i - width] + (nextGray[i + width] - nextGray[i - width]));
      it[i] = nextGray[i] - prevGray[i];
    }
  }

  const acc = accumulateWindow(ix, iy, it, width, height, px, py, r);
  const solved = solveFlow(acc, minEigThresh, maxFlow);
  return {
    x: px,
    y: py,
    winRadius: r,
    pixelCount: acc.pixelCount,
    sxx: acc.sxx,
    syy: acc.syy,
    sxy: acc.sxy,
    sxt: acc.sxt,
    syt: acc.syt,
    det: solved.det,
    lambdaMin: solved.lambdaMin,
    lambdaMax: solved.lambdaMax,
    u: solved.u,
    v: solved.v,
    speed: solved.speed,
    angleDeg: solved.angleDeg,
    valid: solved.valid,
    status: solved.status,
  };
}

/** HSV → RGB（h ∈ [0,1)，s/v ∈ [0,1]） */
export function hsvToRgb(h: number, s: number, v: number): [number, number, number] {
  const hh = ((h % 1) + 1) % 1;
  const i = Math.floor(hh * 6);
  const f = hh * 6 - i;
  const p = v * (1 - s);
  const q = v * (1 - f * s);
  const t = v * (1 - (1 - f) * s);
  let r = 0;
  let g = 0;
  let b = 0;
  switch (i % 6) {
    case 0:
      r = v; g = t; b = p;
      break;
    case 1:
      r = q; g = v; b = p;
      break;
    case 2:
      r = p; g = v; b = t;
      break;
    case 3:
      r = p; g = q; b = v;
      break;
    case 4:
      r = t; g = p; b = v;
      break;
    default:
      r = v; g = p; b = q;
      break;
  }
  return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
}

/** 光流矢量 → HSV 方向着色（色相 = 运动方向，明度 = 速率归一化） */
function vectorToRgb(vec: LkFlowVector, maxSpeed: number): [number, number, number] {
  if (!vec.valid) return [24, 28, 36];
  const hue = (((vec.angleDeg + 360) % 360) / 360) % 1;
  const value = Math.min(1, Math.max(0.18, vec.speed / Math.max(1e-6, maxSpeed)));
  return hsvToRgb(hue, 0.92, value);
}

/** 按网格块填充的 HSV 方向着色预览图 */
export function flowVectorsToHsvRgba(
  vectors: LkFlowVector[],
  width: number,
  height: number,
  gridStep: number,
  maxSpeed: number,
): Uint8ClampedArray {
  const out = new Uint8ClampedArray(width * height * 4);
  for (let i = 0, p = 0; i < width * height; i++, p += 4) {
    out[p] = 18;
    out[p + 1] = 22;
    out[p + 2] = 30;
    out[p + 3] = 255;
  }
  const step = Math.max(1, Math.round(gridStep));
  const half = Math.floor(step / 2);
  for (const vec of vectors) {
    const [r, g, b] = vectorToRgb(vec, maxSpeed);
    const x0 = Math.max(0, vec.x - half);
    const y0 = Math.max(0, vec.y - half);
    const x1 = Math.min(width - 1, x0 + step - 1);
    const y1 = Math.min(height - 1, y0 + step - 1);
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const p = (y * width + x) * 4;
        out[p] = r;
        out[p + 1] = g;
        out[p + 2] = b;
      }
    }
  }
  return out;
}

/**
 * 稀疏矢量 → 稠密插值 HSV 场（最近有效矢量填充），用于与 Farnebäck 稠密光流视频对照
 */
export function interpolateFlowToHsvRgba(
  vectors: LkFlowVector[],
  width: number,
  height: number,
  gridStep: number,
  maxSpeed: number,
): Uint8ClampedArray {
  const out = new Uint8ClampedArray(width * height * 4);
  const step = Math.max(1, Math.round(gridStep));
  const valid = vectors.filter((v) => v.valid);
  if (valid.length === 0) {
    for (let p = 0; p < out.length; p += 4) {
      out[p] = 18;
      out[p + 1] = 22;
      out[p + 2] = 30;
      out[p + 3] = 255;
    }
    return out;
  }

  // 按网格桶索引有效矢量，逐像素在 5×5 邻域内取最近者
  const buckets = new Map<string, LkFlowVector[]>();
  for (const vec of valid) {
    const key = `${Math.floor(vec.x / step)}:${Math.floor(vec.y / step)}`;
    const list = buckets.get(key);
    if (list) list.push(vec);
    else buckets.set(key, [vec]);
  }

  for (let y = 0; y < height; y++) {
    const by = Math.floor(y / step);
    for (let x = 0; x < width; x++) {
      const bx = Math.floor(x / step);
      let best: LkFlowVector | null = null;
      let bestDist = Number.POSITIVE_INFINITY;
      for (let dy = -2; dy <= 2; dy++) {
        for (let dx = -2; dx <= 2; dx++) {
          const list = buckets.get(`${bx + dx}:${by + dy}`);
          if (!list) continue;
          for (const vec of list) {
            const d = (vec.x - x) * (vec.x - x) + (vec.y - y) * (vec.y - y);
            if (d < bestDist) {
              bestDist = d;
              best = vec;
            }
          }
        }
      }
      const p = (y * width + x) * 4;
      if (best) {
        const [r, g, b] = vectorToRgb(best, maxSpeed);
        out[p] = r;
        out[p + 1] = g;
        out[p + 2] = b;
      } else {
        out[p] = 18;
        out[p + 1] = 22;
        out[p + 2] = 30;
      }
      out[p + 3] = 255;
    }
  }
  return out;
}

/** 标准方向色轮图例（size × size RGBA），中心为 0 速率 */
export function buildDirectionWheelRgba(size: number): Uint8ClampedArray {
  const out = new Uint8ClampedArray(size * size * 4);
  const c = (size - 1) / 2;
  const radius = c;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const dx = x - c;
      const dy = y - c;
      const r = Math.hypot(dx, dy);
      const p = (y * size + x) * 4;
      if (r > radius) {
        out[p + 3] = 0;
        continue;
      }
      const hue = (((Math.atan2(dy, dx) * 180) / Math.PI + 360) % 360) / 360;
      const [rr, gg, bb] = hsvToRgb(hue, 0.92, 0.25 + 0.75 * (r / radius));
      out[p] = rr;
      out[p + 1] = gg;
      out[p + 2] = bb;
      out[p + 3] = 255;
    }
  }
  return out;
}
