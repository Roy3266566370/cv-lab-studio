/**
 * 上机 7 · L1 纯前端多目标跟踪数据关联引擎
 *
 * 复刻 DeepSORT 的「卡尔曼预测框 + 联合代价矩阵 + 匈牙利匹配」三段式流程：
 * 1) 用前两帧位姿做常速度外推，得到当前帧的预测框（模拟卡尔曼 Predict）；
 * 2) 计算 IoU 距离与外观/尺度余弦距离，加权成联合代价矩阵；
 * 3) 门控剔除超阈值配对后，用 Kuhn-Munkres 求最小代价二分图指派。
 */

/** [x1, y1, x2, y2] */
export type MotBox = [number, number, number, number];
/** 轨迹帧记录 [trackId, x1, y1, x2, y2]，与 deepsort_tracks.json 的 frames 结构一致 */
export type MotFrameBox = [number, number, number, number, number];

export interface PredictedTrack {
  trackId: number;
  /** 当前帧预测框 */
  box: MotBox;
  /** 上一帧实际框 */
  prevBox: MotBox;
  /** 中心位移速度（像素/帧） */
  velocity: [number, number];
  /** 上一帧是否也存在该轨迹（否则无法估计速度） */
  hasVelocity: boolean;
  /** 可选外观特征（余弦距离用） */
  feature?: number[];
}

export interface MotDetection {
  box: MotBox;
  feature?: number[];
  score?: number;
}

export interface MotAssociationOptions {
  iouWeight: number;
  appearanceWeight: number;
  gateThreshold: number;
}

export interface MotMatch {
  trackId: number;
  detIdx: number;
  cost: number;
  iou: number;
  appDist: number;
}

export interface MotAssociationResult {
  /** 联合代价矩阵 [trackIdx][detIdx] */
  costMatrix: number[][];
  iouMatrix: number[][];
  appMatrix: number[][];
  matches: MotMatch[];
  /** 未匹配上的轨迹 ID（进入丢失保活 / 删除流程） */
  unmatchedTracks: number[];
  /** 未匹配上的检测索引（将诞生新 ID） */
  unmatchedDetections: number[];
  /** 因超过门控阈值被禁止的配对 */
  gatedPairs: Array<{ trackIdx: number; detIdx: number; cost: number }>;
  /** IoU 权重归一化系数 λ */
  lambda: number;
}

/** 两个 xyxy 框的 IoU */
export function computeBoxIoU(a: MotBox, b: MotBox): number {
  const ix1 = Math.max(a[0], b[0]);
  const iy1 = Math.max(a[1], b[1]);
  const ix2 = Math.min(a[2], b[2]);
  const iy2 = Math.min(a[3], b[3]);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  const union = areaA + areaB - inter;
  return union > 1e-9 ? inter / union : 0;
}

/** 余弦距离 1 - cos(f, g)，归一化到 [0, 1] */
export function cosineDistance(f: number[], g: number[]): number {
  if (f.length === 0 || f.length !== g.length) return 1;
  let dot = 0;
  let nf = 0;
  let ng = 0;
  for (let i = 0; i < f.length; i++) {
    dot += f[i] * g[i];
    nf += f[i] * f[i];
    ng += g[i] * g[i];
  }
  if (nf < 1e-12 || ng < 1e-12) return 1;
  const cos = dot / Math.sqrt(nf * ng);
  return Math.min(1, Math.max(0, (1 - cos) / 2));
}

/** 尺度距离：宽高对数比之和的一半，截断到 [0, 1] */
export function scaleDistance(a: MotBox, b: MotBox): number {
  const wa = Math.max(1e-6, a[2] - a[0]);
  const ha = Math.max(1e-6, a[3] - a[1]);
  const wb = Math.max(1e-6, b[2] - b[0]);
  const hb = Math.max(1e-6, b[3] - b[1]);
  const d = (Math.abs(Math.log(wa / wb)) + Math.abs(Math.log(ha / hb))) / 2;
  return Math.min(1, d);
}

/**
 * 提取框内区域的归一化 RGB 颜色直方图作为外观特征（bins³ 维，L2 归一化）
 * 用于在缺少 ReID 网络输出时提供真实的外观相似度信号。
 */
export function buildAppearanceDescriptor(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  box: MotBox,
  bins = 4,
): number[] {
  const hist = new Array(bins * bins * bins).fill(0);
  const x1 = Math.max(0, Math.min(width - 1, Math.round(box[0])));
  const y1 = Math.max(0, Math.min(height - 1, Math.round(box[1])));
  const x2 = Math.max(0, Math.min(width - 1, Math.round(box[2])));
  const y2 = Math.max(0, Math.min(height - 1, Math.round(box[3])));
  const bw = Math.max(1, x2 - x1);
  const bh = Math.max(1, y2 - y1);
  // 步长采样，兼顾精度与速度
  const stride = Math.max(1, Math.floor(Math.sqrt((bw * bh) / 900)));
  const scale = bins / 256;
  for (let y = y1; y <= y2; y += stride) {
    for (let x = x1; x <= x2; x += stride) {
      const p = (y * width + x) * 4;
      const r = Math.min(bins - 1, Math.floor(rgba[p] * scale));
      const g = Math.min(bins - 1, Math.floor(rgba[p + 1] * scale));
      const b = Math.min(bins - 1, Math.floor(rgba[p + 2] * scale));
      hist[r * bins * bins + g * bins + b] += 1;
    }
  }
  let norm = 0;
  for (const v of hist) norm += v * v;
  norm = Math.sqrt(norm);
  if (norm < 1e-9) return hist;
  return hist.map((v) => v / norm);
}

/**
 * 基于前两帧位姿用常速度外推当前帧预测框（模拟 DeepSORT 卡尔曼 Predict 框）
 * 上一帧新出现、缺少前一帧记录的轨迹不做外推，直接沿用上一帧框。
 */
export function predictNextBoxesConstantVelocity(
  prevFrameBoxes: MotFrameBox[],
  prevPrevFrameBoxes: MotFrameBox[],
): PredictedTrack[] {
  const prevMap = new Map<number, MotBox>();
  for (const row of prevPrevFrameBoxes) {
    prevMap.set(row[0], [row[1], row[2], row[3], row[4]]);
  }

  return prevFrameBoxes.map((row) => {
    const trackId = row[0];
    const prevBox: MotBox = [row[1], row[2], row[3], row[4]];
    const older = prevMap.get(trackId);
    if (!older) {
      return { trackId, box: [...prevBox] as MotBox, prevBox, velocity: [0, 0], hasVelocity: false };
    }
    const vx = (prevBox[0] + prevBox[2]) / 2 - (older[0] + older[2]) / 2;
    const vy = (prevBox[1] + prevBox[3]) / 2 - (older[1] + older[3]) / 2;
    const box: MotBox = [
      prevBox[0] + vx,
      prevBox[1] + vy,
      prevBox[2] + vx,
      prevBox[3] + vy,
    ];
    return { trackId, box, prevBox, velocity: [vx, vy], hasVelocity: true };
  });
}

// ---------------------------------------------------------------------
// Kuhn-Munkres 最小代价指派（矩形矩阵，O(n³)）
// ---------------------------------------------------------------------
function transpose(cost: number[][]): number[][] {
  const rows = cost.length;
  const cols = cost[0].length;
  return Array.from({ length: cols }, (_, j) =>
    Array.from({ length: rows }, (__, i) => cost[i][j]),
  );
}

/** 返回每个原始行对应的列索引，未指派为 -1 */
function hungarianAssign(cost: number[][]): number[] {
  const n = cost.length;
  if (n === 0) return [];
  const m = cost[0].length;
  if (m === 0) return new Array(n).fill(-1);

  const needTranspose = n > m;
  const a = needTranspose ? transpose(cost) : cost;
  const rows = a.length;
  const cols = a[0].length;

  const u = new Array(rows + 1).fill(0);
  const v = new Array(cols + 1).fill(0);
  const p = new Array(cols + 1).fill(0);
  const way = new Array(cols + 1).fill(0);

  for (let i = 1; i <= rows; i++) {
    p[0] = i;
    let j0 = 0;
    const minv = new Array(cols + 1).fill(Number.POSITIVE_INFINITY);
    const used = new Array(cols + 1).fill(false);
    do {
      used[j0] = true;
      const i0 = p[j0];
      let delta = Number.POSITIVE_INFINITY;
      let j1 = 0;
      for (let j = 1; j <= cols; j++) {
        if (used[j]) continue;
        const cur = a[i0 - 1][j - 1] - u[i0] - v[j];
        if (cur < minv[j]) {
          minv[j] = cur;
          way[j] = j0;
        }
        if (minv[j] < delta) {
          delta = minv[j];
          j1 = j;
        }
      }
      for (let j = 0; j <= cols; j++) {
        if (used[j]) {
          u[p[j]] += delta;
          v[j] -= delta;
        } else {
          minv[j] -= delta;
        }
      }
      j0 = j1;
    } while (p[j0] !== 0);
    do {
      const j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0 !== 0);
  }

  const rowAssign = new Array(rows).fill(-1);
  for (let j = 1; j <= cols; j++) {
    if (p[j] > 0) rowAssign[p[j] - 1] = j - 1;
  }

  if (!needTranspose) return rowAssign;
  const out = new Array(m).fill(-1);
  for (let i = 0; i < rows; i++) {
    if (rowAssign[i] >= 0) out[rowAssign[i]] = i;
  }
  return out;
}

// ---------------------------------------------------------------------
// 联合代价矩阵 + 匈牙利匹配
// ---------------------------------------------------------------------
export function computeMotAssociation(
  predictedTracks: PredictedTrack[],
  currentDetections: MotDetection[],
  opts: MotAssociationOptions,
): MotAssociationResult {
  const weightSum = opts.iouWeight + opts.appearanceWeight;
  const lambda = weightSum > 1e-9 ? opts.iouWeight / weightSum : 1;
  const gate = opts.gateThreshold;
  const FORBIDDEN = 1e6;

  const n = predictedTracks.length;
  const m = currentDetections.length;

  const iouMatrix: number[][] = Array.from({ length: n }, () => new Array(m).fill(0));
  const appMatrix: number[][] = Array.from({ length: n }, () => new Array(m).fill(0));
  const costMatrix: number[][] = Array.from({ length: n }, () => new Array(m).fill(0));
  const gatedPairs: Array<{ trackIdx: number; detIdx: number; cost: number }> = [];
  const assignCost: number[][] = Array.from({ length: n }, () => new Array(m).fill(FORBIDDEN));

  for (let i = 0; i < n; i++) {
    const track = predictedTracks[i];
    for (let j = 0; j < m; j++) {
      const det = currentDetections[j];
      const iou = computeBoxIoU(track.box, det.box);
      const appDist =
        track.feature && det.feature
          ? cosineDistance(track.feature, det.feature)
          : scaleDistance(track.box, det.box);
      const cost = lambda * (1 - iou) + (1 - lambda) * appDist;

      iouMatrix[i][j] = iou;
      appMatrix[i][j] = appDist;
      costMatrix[i][j] = cost;
      if (cost <= gate) {
        assignCost[i][j] = cost;
      } else {
        gatedPairs.push({ trackIdx: i, detIdx: j, cost });
      }
    }
  }

  const assignment = hungarianAssign(assignCost);
  const matches: MotMatch[] = [];
  const matchedDet = new Set<number>();
  const unmatchedTracks: number[] = [];

  for (let i = 0; i < n; i++) {
    const j = assignment[i];
    if (j >= 0 && j < m && assignCost[i][j] < FORBIDDEN) {
      matches.push({
        trackId: predictedTracks[i].trackId,
        detIdx: j,
        cost: costMatrix[i][j],
        iou: iouMatrix[i][j],
        appDist: appMatrix[i][j],
      });
      matchedDet.add(j);
    } else {
      unmatchedTracks.push(predictedTracks[i].trackId);
    }
  }

  const unmatchedDetections: number[] = [];
  for (let j = 0; j < m; j++) {
    if (!matchedDet.has(j)) unmatchedDetections.push(j);
  }

  return {
    costMatrix,
    iouMatrix,
    appMatrix,
    matches,
    unmatchedTracks,
    unmatchedDetections,
    gatedPairs,
    lambda,
  };
}
