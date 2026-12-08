import type { NormalizedDetection } from '../types';

export interface IntegralQueryBreakdown {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  sum: number;
  /** 左上外侧角点 II(x1, y1) */
  A: number;
  /** 右上外侧角点 II(x2+1, y1) */
  B: number;
  /** 左下外侧角点 II(x1, y2+1) */
  C: number;
  /** 右下角点 II(x2+1, y2+1) */
  D: number;
  area: number;
  mean: number;
}

/**
 * 构建带零填充首行首列的二维积分图 II，尺寸为 (height + 1) × (width + 1)
 * 使得任意闭区间矩形 [x1..x2, y1..y2] 的像素和可通过 O(1) 四角点公式精确求得
 */
export function buildIntegralImage(
  gray: Uint8ClampedArray | number[],
  width: number,
  height: number,
): Float64Array {
  const stride = width + 1;
  const ii = new Float64Array((height + 1) * stride);

  for (let y = 1; y <= height; y++) {
    let rowSum = 0;
    const srcOff = (y - 1) * width;
    const dstOff = y * stride;
    const prevOff = (y - 1) * stride;
    for (let x = 1; x <= width; x++) {
      rowSum += gray[srcOff + (x - 1)];
      ii[dstOff + x] = prevOff > 0 ? ii[prevOff + x] + rowSum : ii[x] + rowSum;
    }
  }
  return ii;
}

/**
 * O(1) 积分图闭区间矩形 [x1..x2, y1..y2] 求和: Sum = D - B - C + A
 */
export function queryIntegralRect(
  ii: Float64Array,
  width: number,
  height: number,
  rx1: number,
  ry1: number,
  rx2: number,
  ry2: number,
): IntegralQueryBreakdown {
  const x1 = Math.max(0, Math.min(width - 1, Math.min(Math.round(rx1), Math.round(rx2))));
  const x2 = Math.max(0, Math.min(width - 1, Math.max(Math.round(rx1), Math.round(rx2))));
  const y1 = Math.max(0, Math.min(height - 1, Math.min(Math.round(ry1), Math.round(ry2))));
  const y2 = Math.max(0, Math.min(height - 1, Math.max(Math.round(ry1), Math.round(ry2))));

  const stride = width + 1;
  const A = ii[y1 * stride + x1];
  const B = ii[y1 * stride + (x2 + 1)];
  const C = ii[(y2 + 1) * stride + x1];
  const D = ii[(y2 + 1) * stride + (x2 + 1)];
  const sum = D - B - C + A;
  const area = Math.max(1, (x2 - x1 + 1) * (y2 - y1 + 1));

  return {
    x1,
    y1,
    x2,
    y2,
    sum,
    A,
    B,
    C,
    D,
    area,
    mean: Number((sum / area).toFixed(2)),
  };
}

/**
 * 计算经典双矩形 / 三矩形 Haar-like 特征响应（亮区像素和 - 暗区像素和）
 */
export function computeHaarFeatureResponse(
  ii: Float64Array,
  width: number,
  height: number,
  rect: { x1: number; y1: number; x2: number; y2: number },
  kind: 'eye-horizontal' | 'nose-vertical' | 'bridge-three' = 'eye-horizontal',
): { whiteSum: number; blackSum: number; response: number } {
  const { x1, y1, x2, y2 } = rect;
  if (kind === 'eye-horizontal') {
    const midY = Math.floor((y1 + y2) / 2);
    const topDark = queryIntegralRect(ii, width, height, x1, y1, x2, midY).sum;
    const botBright = queryIntegralRect(ii, width, height, x1, Math.min(y2, midY + 1), x2, y2).sum;
    return { whiteSum: botBright, blackSum: topDark, response: botBright - topDark };
  }
  if (kind === 'nose-vertical') {
    const midX = Math.floor((x1 + x2) / 2);
    const leftBright = queryIntegralRect(ii, width, height, x1, y1, midX, y2).sum;
    const rightDark = queryIntegralRect(ii, width, height, Math.min(x2, midX + 1), y1, x2, y2).sum;
    return { whiteSum: leftBright, blackSum: rightDark, response: leftBright - rightDark };
  }
  const w3 = Math.max(1, Math.floor((x2 - x1 + 1) / 3));
  const leftDark = queryIntegralRect(ii, width, height, x1, y1, x1 + w3 - 1, y2).sum;
  const midBright = queryIntegralRect(ii, width, height, x1 + w3, y1, x1 + 2 * w3 - 1, y2).sum;
  const rightDark = queryIntegralRect(ii, width, height, Math.min(x2, x1 + 2 * w3), y1, x2, y2).sum;
  return {
    whiteSum: midBright,
    blackSum: leftDark + rightDark,
    response: midBright - (leftDark + rightDark),
  };
}

export interface IoUBreakdownXyxy {
  intersection: number;
  union: number;
  areaA: number;
  areaB: number;
  iou: number;
}

export function computeIoUBreakdownXyxy(
  a: [number, number, number, number],
  b: [number, number, number, number],
): IoUBreakdownXyxy {
  const ix1 = Math.max(a[0], b[0]);
  const iy1 = Math.max(a[1], b[1]);
  const ix2 = Math.min(a[2], b[2]);
  const iy2 = Math.min(a[3], b[3]);

  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const intersection = iw * ih;
  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  const union = areaA + areaB - intersection;
  const iou = union > 0 ? intersection / union : 0;

  return { intersection, union, areaA, areaB, iou };
}

export function computeIoUXyxy(
  a: [number, number, number, number],
  b: [number, number, number, number],
): number {
  return computeIoUBreakdownXyxy(a, b).iou;
}

export interface NmsTraceItem {
  boxId: string | number;
  status: 'kept' | 'suppressed';
  suppressedById?: string | number;
  iouWithKeeper?: number;
}

export function runGreedyNms<T extends NormalizedDetection>(
  detections: T[],
  options: {
    scoreThreshold: number;
    iouThreshold: number;
    classAware?: boolean;
  },
): {
  kept: T[];
  suppressed: T[];
  trace: NmsTraceItem[];
} {
  const { scoreThreshold, iouThreshold, classAware = true } = options;
  const candidates = detections
    .filter((d) => d.score >= scoreThreshold)
    .sort((a, b) => b.score - a.score);

  const kept: T[] = [];
  const suppressed: T[] = [];
  const trace: NmsTraceItem[] = [];

  for (const cand of candidates) {
    let killer: T | undefined;
    let maxIou = 0;

    for (const k of kept) {
      if (classAware && k.classId !== cand.classId) continue;
      const iou = computeIoUXyxy(cand.box_xyxy, k.box_xyxy);
      if (iou > iouThreshold) {
        killer = k;
        maxIou = iou;
        break;
      }
    }

    if (killer) {
      suppressed.push(cand);
      trace.push({
        boxId: cand.id,
        status: 'suppressed',
        suppressedById: killer.id,
        iouWithKeeper: Number(maxIou.toFixed(3)),
      });
    } else {
      kept.push(cand);
      trace.push({
        boxId: cand.id,
        status: 'kept',
      });
    }
  }

  return { kept, suppressed, trace };
}

export interface HogCellHistogram {
  /** 9 个方向 bin（0°–180°，每 bin 20°），幅值加权 */
  bins: number[];
  /** 各 bin 幅值之和 */
  total: number;
  /** 起始像素（Sobel 需要 1 像素环边，故可能向内裁剪） */
  usedX0: number;
  usedY0: number;
  usedX1: number;
  usedY1: number;
}

/**
 * 计算灰度图某矩形 Cell 的 HOG 方向直方图：Sobel 中心差分求梯度，
 * 无符号方向角折算到 [0,180)，按幅值加权投入 9 个 20° 宽 bin。
 */
export function computeHogCellHistogram(
  gray: Uint8ClampedArray | number[],
  width: number,
  height: number,
  x0: number,
  y0: number,
  cw: number,
  ch: number,
): HogCellHistogram {
  const bins = new Array(9).fill(0);
  const usedX0 = Math.max(1, Math.round(x0));
  const usedY0 = Math.max(1, Math.round(y0));
  const usedX1 = Math.min(width - 1, Math.round(x0 + cw));
  const usedY1 = Math.min(height - 1, Math.round(y0 + ch));

  for (let y = usedY0; y < usedY1; y++) {
    for (let x = usedX0; x < usedX1; x++) {
      const gx = gray[y * width + (x + 1)] - gray[y * width + (x - 1)];
      const gy = gray[(y + 1) * width + x] - gray[(y - 1) * width + x];
      const mag = Math.hypot(gx, gy);
      if (mag === 0) continue;
      let ang = (Math.atan2(gy, gx) * 180) / Math.PI; // (-180, 180]
      if (ang < 0) ang += 180;                         // 无符号方向 → [0, 180)
      const bin = Math.min(8, Math.floor(ang / 20));
      bins[bin] += mag;
    }
  }

  return {
    bins,
    total: bins.reduce((a, b) => a + b, 0),
    usedX0,
    usedY0,
    usedX1,
    usedY1,
  };
}

/** 拼接多个 Cell 直方图为 Block 描述子后做 L2 归一化（HOG Block Normalization） */
export function l2NormalizeHogBlock(cellHistograms: HogCellHistogram[], eps = 1e-4): number[] {
  const flat = cellHistograms.flatMap((c) => c.bins);
  const norm = Math.sqrt(flat.reduce((s, x) => s + x * x, 0));
  if (norm < eps) return flat.map(() => 0);
  return flat.map((x) => x / norm);
}

export interface NmsRoundTrace {
  round: number;
  selectedBoxId: string | number;
  selectedScore: number;
  className: string;
  comparisons: Array<{
    candidateId: string | number;
    iou: number;
    suppressed: boolean;
  }>;
  remainingIds: Array<string | number>;
}

/**
 * 逐轮贪心 NMS 状态机：每轮从剩余候选中选出最高分框作为胜出框（keeper），
 * 记录它与其余同类（或全部，classAware=false）候选的 IoU 与抑制结果，被抑制者移出候选池。
 * 与 runGreedyNms 的 kept / suppressed 结果完全一致，仅额外提供可回放的 rounds 轨迹。
 */
export function runGreedyNmsTrace<T extends NormalizedDetection>(
  detections: T[],
  scoreThreshold: number,
  iouThreshold: number,
  classAware = true,
): {
  kept: T[];
  suppressed: Array<{ det: T; suppressedBy: string | number; iou: number }>;
  rounds: NmsRoundTrace[];
} {
  const pool = detections
    .filter((d) => d.score >= scoreThreshold)
    .sort((a, b) => b.score - a.score);

  const removed = new Set<string | number>();
  const kept: T[] = [];
  const suppressed: Array<{ det: T; suppressedBy: string | number; iou: number }> = [];
  const rounds: NmsRoundTrace[] = [];

  let round = 0;
  for (;;) {
    const keeper = pool.find((d) => !removed.has(d.id));
    if (!keeper) break;
    round += 1;
    removed.add(keeper.id);
    kept.push(keeper);

    const comparisons: NmsRoundTrace['comparisons'] = [];
    for (const other of pool) {
      if (removed.has(other.id)) continue;
      if (classAware && other.classId !== keeper.classId) continue;
      const iou = computeIoUXyxy(keeper.box_xyxy, other.box_xyxy);
      const shouldSuppress = iou > iouThreshold;
      comparisons.push({
        candidateId: other.id,
        iou: Number(iou.toFixed(3)),
        suppressed: shouldSuppress,
      });
      if (shouldSuppress) {
        removed.add(other.id);
        suppressed.push({ det: other, suppressedBy: keeper.id, iou: Number(iou.toFixed(3)) });
      }
    }

    rounds.push({
      round,
      selectedBoxId: keeper.id,
      selectedScore: keeper.score,
      className: keeper.className,
      comparisons,
      remainingIds: pool.filter((d) => !removed.has(d.id)).map((d) => d.id),
    });
  }

  return { kept, suppressed, rounds };
}
