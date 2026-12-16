/**
 * M06 实时实战 · L2 在线骨骼卡尔曼去抖与动作识别引擎
 *
 * 设计原则：纯数学逻辑与 MediaPipe DOM/推理完全解耦，
 * 保证算法透明白盒且可在 Node/Vitest 环境 100% 单元测试覆盖。
 *
 * 坐标约定：输入为 MediaPipe Pose 33 点归一化坐标（x、y ∈ [0,1]），
 * 图像坐标系 y 轴向下，因此「高于」等价于 y 更小。
 */
import { computeJitterRms, type KalmanPoint } from './kalman';

// ---------------------------------------------------------------------
// 基础数据结构
// ---------------------------------------------------------------------
export interface PoseLandmark2D {
  /** 0~1 归一化坐标或像素坐标 */
  x: number;
  y: number;
  z?: number;
  /** 0~1 可见度 */
  visibility?: number;
}

export type ActionClass =
  | 'hands_up' // 举双手 / 投降
  | 'waving' // 挥手打招呼
  | 't_pose' // 双臂平举 (T-Pose)
  | 'archery' // 拉弓射箭
  | 'squat' // 深蹲
  | 'jumping_jack' // 开合跳 / 跳跃
  | 'standing'; // 自然站立 / 坐姿基准

export const ACTION_CLASSES: ActionClass[] = [
  'hands_up',
  'waving',
  't_pose',
  'archery',
  'squat',
  'jumping_jack',
  'standing',
];

/** 7 类动作的简体中文标签 */
export const ACTION_LABEL_CN: Record<ActionClass, string> = {
  hands_up: '举双手',
  waving: '挥手打招呼',
  t_pose: '双臂平举 (T-Pose)',
  archery: '拉弓射箭',
  squat: '深蹲',
  jumping_jack: '开合跳',
  standing: '自然站立',
};

/** MediaPipe Pose 关键点索引（方案指定） */
export const POSE_IDX = {
  nose: 0,
  leftEar: 7,
  rightEar: 8,
  leftShoulder: 11,
  rightShoulder: 12,
  leftElbow: 13,
  rightElbow: 14,
  leftWrist: 15,
  rightWrist: 16,
  leftPinky: 17,
  rightPinky: 18,
  leftIndex: 19,
  rightIndex: 20,
  leftHip: 23,
  rightHip: 24,
  leftKnee: 25,
  rightKnee: 26,
  leftAnkle: 27,
  rightAnkle: 28,
} as const;

/** 姿态关键点总数 */
export const POSE_LANDMARK_COUNT = 33;

/** 33 点躯干/四肢连线（用于画布绘制绿色平滑骨骼） */
export const POSE_SKELETON_EDGES: Array<[number, number]> = [
  // 躯干
  [11, 12],
  [11, 23],
  [12, 24],
  [23, 24],
  // 左臂
  [11, 13],
  [13, 15],
  // 右臂
  [12, 14],
  [14, 16],
  // 左腿
  [23, 25],
  [25, 27],
  // 右腿
  [24, 26],
  [26, 28],
  // 头部
  [0, 11],
  [0, 12],
  [0, 7],
  [0, 8],
];

// ---------------------------------------------------------------------
// 轻量 4 状态常速度卡尔曼滤波器（单点）
// 状态 x = [x, y, vx, vy]^T，观测 z = [x, y]^T
// ---------------------------------------------------------------------
type Mat = number[][];

/** 通用矩阵乘法：a 为 r×k，b 为 k×c，返回 r×c */
function matMul(a: Mat, b: Mat): Mat {
  const rows = a.length;
  const inner = b.length;
  const cols = b[0].length;
  const out: Mat = Array.from({ length: rows }, () => new Array(cols).fill(0));
  for (let i = 0; i < rows; i++) {
    for (let k = 0; k < inner; k++) {
      const aik = a[i][k];
      if (!aik) continue;
      for (let j = 0; j < cols; j++) out[i][j] += aik * b[k][j];
    }
  }
  return out;
}

function matTranspose(a: Mat): Mat {
  return Array.from({ length: a[0].length }, (_, j) =>
    Array.from({ length: a.length }, (__, i) => a[i][j]),
  );
}

function matAdd(a: Mat, b: Mat): Mat {
  return a.map((row, i) => row.map((v, j) => v + b[i][j]));
}

function matSub(a: Mat, b: Mat): Mat {
  return a.map((row, i) => row.map((v, j) => v - b[i][j]));
}

/** 2×2 逆矩阵（退化时返回单位阵，等价于「完全相信观测」） */
function inverse2(m: Mat): Mat {
  const det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
  if (Math.abs(det) < 1e-12) {
    return [
      [1, 0],
      [0, 1],
    ];
  }
  const inv = 1 / det;
  return [
    [m[1][1] * inv, -m[0][1] * inv],
    [-m[1][0] * inv, m[0][0] * inv],
  ];
}

/** 观测矩阵 H（2×4）：只观测位置分量 */
const H_MAT: Mat = [
  [1, 0, 0, 0],
  [0, 1, 0, 0],
];

/** 4×4 单位阵 */
const I4: Mat = [
  [1, 0, 0, 0],
  [0, 1, 0, 0],
  [0, 0, 1, 0],
  [0, 0, 0, 1],
];

/**
 * 单点常速度卡尔曼滤波器
 * 过程噪声采用离散白噪声加速度模型，协方差更新使用 Joseph 稳定形式。
 * 同时被在线骨骼去抖器与在线 DeepSORT 跟踪器复用，避免重复实现。
 */
export class PointKalmanFilter {
  /** 状态向量 [x, y, vx, vy]^T（4×1） */
  private x: Mat = [[0], [0], [0], [0]];
  /** 状态协方差（4×4） */
  private P: Mat = [
    [1e6, 0, 0, 0],
    [0, 1e6, 0, 0],
    [0, 0, 64, 0],
    [0, 0, 0, 64],
  ];
  private ready = false;

  get initialized(): boolean {
    return this.ready;
  }

  /** 首次观测到来时直接贴合观测位置，速度置零 */
  init(zx: number, zy: number): void {
    this.x = [[zx], [zy], [0], [0]];
    this.P = [
      [1e6, 0, 0, 0],
      [0, 1e6, 0, 0],
      [0, 0, 64, 0],
      [0, 0, 0, 64],
    ];
    this.ready = true;
  }

  /** Predict：按常速度外推 */
  predict(dt: number, q: number): void {
    const F: Mat = [
      [1, 0, dt, 0],
      [0, 1, 0, dt],
      [0, 0, 1, 0],
      [0, 0, 0, 1],
    ];
    const dt2 = dt * dt;
    const dt3 = dt2 * dt;
    const dt4 = dt2 * dt2;
    const Q: Mat = [
      [(q * dt4) / 4, 0, (q * dt3) / 2, 0],
      [0, (q * dt4) / 4, 0, (q * dt3) / 2],
      [(q * dt3) / 2, 0, q * dt2, 0],
      [0, (q * dt3) / 2, 0, q * dt2],
    ];
    this.x = matMul(F, this.x);
    this.P = matAdd(matMul(matMul(F, this.P), matTranspose(F)), Q);
  }

  /** Update：融合观测，使用 Joseph 稳定形式更新协方差 */
  update(zx: number, zy: number, r: number): void {
    const R: Mat = [
      [r, 0],
      [0, r],
    ];
    // 新息 y = z - H·x⁻（2×1）
    const innovation: Mat = [
      [zx - this.x[0][0]],
      [zy - this.x[1][0]],
    ];

    // S = H·P⁻·Hᵀ + R（2×2）
    const PHt = matMul(this.P, matTranspose(H_MAT));
    const S = matAdd(matMul(H_MAT, PHt), R);
    // K = P⁻·Hᵀ·S⁻¹（4×2）
    const K = matMul(PHt, inverse2(S));

    // x = x⁻ + K·y（4×1）
    this.x = matAdd(this.x, matMul(K, innovation));

    // Joseph 稳定形式：P = (I-KH)P⁻(I-KH)ᵀ + K·R·Kᵀ
    const iMinusKH = matSub(I4, matMul(K, H_MAT));
    this.P = matAdd(
      matMul(matMul(iMinusKH, this.P), matTranspose(iMinusKH)),
      matMul(matMul(K, R), matTranspose(K)),
    );
  }

  /** 仅用于低可见度纯外推帧的速度衰减，避免遮挡期间常速度无限漂移 */
  dampVelocity(factor: number): void {
    this.x[2][0] *= factor;
    this.x[3][0] *= factor;
  }

  /** 对外推速度模长做上限保护，防止目标切变或野值带来异常高速飞出画面 */
  clampVelocity(maxSpeed: number): void {
    const vx = this.x[2][0];
    const vy = this.x[3][0];
    const speed = Math.hypot(vx, vy);
    if (speed > maxSpeed && speed > 1e-12) {
      const scale = maxSpeed / speed;
      this.x[2][0] = vx * scale;
      this.x[3][0] = vy * scale;
    }
  }

  get position(): KalmanPoint {
    return { x: this.x[0][0], y: this.x[1][0] };
  }

  get velocity(): [number, number] {
    return [this.x[2][0], this.x[3][0]];
  }

  reset(): void {
    this.ready = false;
  }
}

// ---------------------------------------------------------------------
// 在线关节点卡尔曼去抖器
// ---------------------------------------------------------------------
export interface PoseSmootherOptions {
  /** 是否开启卡尔曼去抖；关闭时直接透传原始点 */
  enabled: boolean;
  /** 过程噪声强度 Q */
  processNoiseQ: number;
  /** 观测噪声方差 R */
  measurementNoiseR: number;
  /** 最小可见度阈值，低于该值仅执行 Predict 外推 */
  minVisibility: number;
}

export interface SmoothedPosePoint extends PoseLandmark2D {
  /** 原始 x（供画布叠加显示红色抖动点） */
  rawX: number;
  /** 原始 y */
  rawY: number;
  /** 本帧是否因可见度不足而仅执行 Predict 外推 */
  extrapolated: boolean;
  /** 该关节点当前是否有效可绘制（未初始化且不可见、外推超时或越界为 false） */
  valid?: boolean;
}

export interface PoseSmootherResult {
  points: SmoothedPosePoint[];
  /** 近 30 帧原始点二阶差分抖动 RMS */
  rawJitterRms: number;
  /** 近 30 帧平滑点二阶差分抖动 RMS（与原始同一统计口径） */
  smoothedJitterRms: number;
  /** 抖动降幅百分比 */
  jitterReductionPct: number;
  /** 本帧是否因目标跳变或丢检超限触发了滤波器重置 */
  didReset?: boolean;
}

const JITTER_WINDOW = 30;
/** 整帧未检测到人体时的最大短时外推保活帧数，超限后清空滤波器防止幽灵骨架飞出画面 */
const MAX_POSE_MISSING_FRAMES = 4;
/** 单个关节点连续低可见度外推的最大帧数，超限后停止保留旧点防止滞留跨屏拉线 */
const MAX_JOINT_EXTRAPOLATE_FRAMES = 6;
/** 单帧外推最大位移上限（归一化坐标），防止残余速度把外推点甩出画面 */
const MAX_EXTRAPOLATE_STEP = 0.025;
const CORE_ANCHOR_INDICES = [
  POSE_IDX.nose,
  POSE_IDX.leftShoulder,
  POSE_IDX.rightShoulder,
  POSE_IDX.leftHip,
  POSE_IDX.rightHip,
] as const;

function isLandmarkInExtendedFrame(p: PoseLandmark2D | undefined, margin = 0.15): p is PoseLandmark2D {
  return Boolean(
    p &&
    Number.isFinite(p.x) &&
    Number.isFinite(p.y) &&
    p.x >= -margin &&
    p.x <= 1 + margin &&
    p.y >= -margin &&
    p.y <= 1 + margin,
  );
}

/** 计算当前姿态的核心参考中心（优先双肩中点，退化为躯干/头部可见点均值） */
export function computePoseAnchorCenter(
  landmarks: PoseLandmark2D[],
  minVisibility = 0.5,
): { x: number; y: number } | null {
  const usable = (p: PoseLandmark2D | undefined): p is PoseLandmark2D =>
    isLandmarkInExtendedFrame(p, 0.08) &&
    (p as Partial<SmoothedPosePoint>).valid !== false &&
    (p.visibility ?? 1) >= minVisibility;

  const ls = landmarks[POSE_IDX.leftShoulder];
  const rs = landmarks[POSE_IDX.rightShoulder];
  if (usable(ls) && usable(rs)) {
    return { x: (ls.x + rs.x) / 2, y: (ls.y + rs.y) / 2 };
  }
  let sx = 0;
  let sy = 0;
  let count = 0;
  for (const idx of CORE_ANCHOR_INDICES) {
    const pt = landmarks[idx];
    if (usable(pt)) {
      sx += pt.x;
      sy += pt.y;
      count++;
    }
  }
  if (count > 0) return { x: sx / count, y: sy / count };
  for (const pt of landmarks) {
    if (usable(pt)) {
      sx += pt.x;
      sy += pt.y;
      count++;
    }
  }
  return count > 0 ? { x: sx / count, y: sy / count } : null;
}

/** 估算当前姿态的躯干/包围盒尺度，用于自适应跳变与外推半径门限 */
function estimatePoseScale(landmarks: PoseLandmark2D[], minVisibility: number): number {
  const usable = (p: PoseLandmark2D | undefined): p is PoseLandmark2D =>
    isLandmarkInExtendedFrame(p, 0.15) && (p.visibility ?? 1) >= minVisibility;

  const ls = landmarks[POSE_IDX.leftShoulder];
  const rs = landmarks[POSE_IDX.rightShoulder];
  const lh = landmarks[POSE_IDX.leftHip];
  const rh = landmarks[POSE_IDX.rightHip];
  if (usable(ls) && usable(rs) && usable(lh) && usable(rh)) {
    const sx = (ls.x + rs.x) / 2;
    const sy = (ls.y + rs.y) / 2;
    const hx = (lh.x + rh.x) / 2;
    const hy = (lh.y + rh.y) / 2;
    return Math.max(0.06, Math.hypot(sx - hx, sy - hy));
  }
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  let count = 0;
  for (const pt of landmarks) {
    if (!usable(pt)) continue;
    minX = Math.min(minX, pt.x);
    maxX = Math.max(maxX, pt.x);
    minY = Math.min(minY, pt.y);
    maxY = Math.max(maxY, pt.y);
    count++;
  }
  if (count >= 2) {
    return Math.max(0.06, Math.max(maxX - minX, maxY - minY) * 0.5);
  }
  return 0.12;
}

/**
 * 为 33 个关节点分别维护一个轻量 4 状态常速度卡尔曼滤波器，实现在线去抖。
 * 低可见度点仅执行有限帧 Predict 外推并标记 `extrapolated`，供画布绘制琥珀色外推环；
 * 检测到整身目标切换或连续丢检超限时自动重置，避免多人/远景场景出现跨屏飞线。
 */
export class OnlinePoseKalmanSmoother {
  private filters: PointKalmanFilter[] = Array.from(
    { length: POSE_LANDMARK_COUNT },
    () => new PointKalmanFilter(),
  );
  /** 每个关节点连续纯外推帧数 */
  private extrapolatedFrames: number[] = new Array(POSE_LANDMARK_COUNT).fill(0);
  /** 整帧无可用姿态的连续帧数 */
  private missingPoseFrames = 0;
  /** 抖动统计滑窗：每帧 33 个点（不可用为 null） */
  private rawHist: Array<Array<KalmanPoint | null>> = [];
  private smoothHist: Array<Array<KalmanPoint | null>> = [];

  /**
   * 输入一帧原始 33 点关键点，返回平滑后的点与抖动统计。
   * @param rawLandmarks 原始关键点（为空或无可用点时按缺失处理）
   */
  update(rawLandmarks: PoseLandmark2D[], opts: PoseSmootherOptions): PoseSmootherResult {
    const q = Math.max(1e-9, opts.processNoiseQ);
    const r = Math.max(1e-9, opts.measurementNoiseR);

    const isUsableObs = (lm: PoseLandmark2D | undefined): lm is PoseLandmark2D =>
      isLandmarkInExtendedFrame(lm, 0.15) && (lm.visibility ?? 1) >= opts.minVisibility;

    const hasUsableObservation = rawLandmarks.some((lm) => isUsableObs(lm));
    const hasInitializedFilter = this.filters.some((f) => f.initialized);

    // 整帧未检测到任何可用关节点：短时阻尼保活，超限或未初始化时直接返回空数组，避免左上角 (0,0) 堆积与无限飞出画面
    if (!hasUsableObservation) {
      if (!opts.enabled || !hasInitializedFilter) {
        this.missingPoseFrames = 0;
        return {
          points: [],
          rawJitterRms: this.aggregateJitter(this.rawHist),
          smoothedJitterRms: this.aggregateJitter(this.smoothHist),
          jitterReductionPct: 0,
        };
      }
      this.missingPoseFrames++;
      if (this.missingPoseFrames > MAX_POSE_MISSING_FRAMES) {
        this.reset();
        return { points: [], rawJitterRms: 0, smoothedJitterRms: 0, jitterReductionPct: 0, didReset: true };
      }

      const points: SmoothedPosePoint[] = [];
      let validCount = 0;
      for (let i = 0; i < POSE_LANDMARK_COUNT; i++) {
        const filter = this.filters[i];
        if (filter.initialized && this.extrapolatedFrames[i] < MAX_JOINT_EXTRAPOLATE_FRAMES) {
          filter.dampVelocity(0.5);
          filter.clampVelocity(MAX_EXTRAPOLATE_STEP);
          filter.predict(1, q);
          this.extrapolatedFrames[i]++;
          const p = filter.position;
          const inFrame = isLandmarkInExtendedFrame(p, 0.08);
          if (inFrame) {
            validCount++;
            points.push({ x: p.x, y: p.y, rawX: p.x, rawY: p.y, extrapolated: true, valid: true });
          } else {
            filter.reset();
            this.extrapolatedFrames[i] = 0;
            points.push({ x: 0, y: 0, rawX: 0, rawY: 0, extrapolated: true, valid: false });
          }
        } else {
          if (filter.initialized) filter.reset();
          this.extrapolatedFrames[i] = 0;
          points.push({ x: 0, y: 0, rawX: 0, rawY: 0, extrapolated: true, valid: false });
        }
      }
      if (validCount === 0) {
        this.reset();
        return { points: [], rawJitterRms: 0, smoothedJitterRms: 0, jitterReductionPct: 0, didReset: true };
      }
      return this.finalizeJitter(points, new Array(POSE_LANDMARK_COUNT).fill(null), new Array(POSE_LANDMARK_COUNT).fill(null));
    }

    this.missingPoseFrames = 0;
    let didReset = false;

    // 关闭去抖时若残留旧滤波器状态，先清空滤波状态避免重新开启时从陈旧位置回弹
    if (!opts.enabled && hasInitializedFilter) {
      for (const f of this.filters) f.reset();
      this.extrapolatedFrames.fill(0);
    }

    const poseScale = estimatePoseScale(rawLandmarks, opts.minVisibility);
    const frameCenter = computePoseAnchorCenter(rawLandmarks, opts.minVisibility);

    // 多人场景或切镜导致的整身目标跳变检测：避免把上一人的速度与低可见度关节残留到新目标上
    if (opts.enabled && hasInitializedFilter) {
      const coreShifts: number[] = [];
      for (const idx of CORE_ANCHOR_INDICES) {
        const lm = rawLandmarks[idx];
        const filter = this.filters[idx];
        if (isUsableObs(lm) && filter.initialized) {
          const cur = filter.position;
          coreShifts.push(Math.hypot(lm.x - cur.x, lm.y - cur.y));
        }
      }
      const shifts = coreShifts.length >= 2 ? coreShifts : [];
      if (shifts.length < 2) {
        for (let i = 0; i < POSE_LANDMARK_COUNT; i++) {
          const lm = rawLandmarks[i];
          const filter = this.filters[i];
          if (isUsableObs(lm) && filter.initialized) {
            const cur = filter.position;
            shifts.push(Math.hypot(lm.x - cur.x, lm.y - cur.y));
          }
        }
      }
      if (shifts.length > 0) {
        shifts.sort((a, b) => a - b);
        const medianShift = shifts[Math.floor(shifts.length / 2)];
        const switchThreshold = Math.max(0.14, poseScale * 1.2);
        if (medianShift > switchThreshold) {
          this.reset();
          didReset = true;
        }
      }
    }

    const points: SmoothedPosePoint[] = [];
    const rawRow: Array<KalmanPoint | null> = [];
    const smoothRow: Array<KalmanPoint | null> = [];
    const singleJointJumpThreshold = Math.max(0.18, poseScale * 1.6);
    const maxJointRadius = Math.max(0.32, poseScale * 2.8);

    for (let i = 0; i < POSE_LANDMARK_COUNT; i++) {
      const lm = rawLandmarks[i];
      const filter = this.filters[i];

      // 缺失关键点：仅有限帧阻尼外推（若已初始化），否则标记无效，不补 (0,0) 污染绘制
      if (!lm) {
        if (opts.enabled && filter.initialized && this.extrapolatedFrames[i] < MAX_JOINT_EXTRAPOLATE_FRAMES) {
          filter.dampVelocity(0.6);
          filter.clampVelocity(MAX_EXTRAPOLATE_STEP);
          filter.predict(1, q);
          this.extrapolatedFrames[i]++;
          const p = filter.position;
          const ok = isLandmarkInExtendedFrame(p, 0.08) &&
            (!frameCenter || Math.hypot(p.x - frameCenter.x, p.y - frameCenter.y) <= maxJointRadius);
          if (ok) {
            points.push({ x: p.x, y: p.y, rawX: p.x, rawY: p.y, extrapolated: true, valid: true });
          } else {
            filter.reset();
            this.extrapolatedFrames[i] = 0;
            points.push({ x: 0, y: 0, rawX: 0, rawY: 0, extrapolated: true, valid: false });
          }
        } else {
          if (filter.initialized) filter.reset();
          this.extrapolatedFrames[i] = 0;
          points.push({ x: 0, y: 0, rawX: 0, rawY: 0, extrapolated: false, valid: false });
        }
        rawRow.push(null);
        smoothRow.push(null);
        continue;
      }

      const vis = lm.visibility ?? 1;
      const usable = vis >= opts.minVisibility && isLandmarkInExtendedFrame(lm, 0.15);
      rawRow.push(usable ? { x: lm.x, y: lm.y } : null);

      if (!opts.enabled) {
        // 关闭去抖：原样透传，并用 valid 标识是否通过可见度与视野校验
        points.push({
          x: lm.x,
          y: lm.y,
          z: lm.z,
          visibility: lm.visibility,
          rawX: lm.x,
          rawY: lm.y,
          extrapolated: false,
          valid: usable,
        });
        smoothRow.push(usable ? { x: lm.x, y: lm.y } : null);
        continue;
      }

      if (!filter.initialized) {
        if (!usable) {
          // 首帧即不可见：无法初始化，标记为无效外推点避免画布乱连野点
          points.push({
            x: lm.x,
            y: lm.y,
            z: lm.z,
            visibility: lm.visibility,
            rawX: lm.x,
            rawY: lm.y,
            extrapolated: true,
            valid: false,
          });
          smoothRow.push(null);
          continue;
        }
        filter.init(lm.x, lm.y);
        this.extrapolatedFrames[i] = 0;
      } else if (usable) {
        this.extrapolatedFrames[i] = 0;
        const cur = filter.position;
        if (Math.hypot(lm.x - cur.x, lm.y - cur.y) > singleJointJumpThreshold) {
          // 单点大幅跳变时直接重新初始化，避免产生异常速度冲量
          filter.init(lm.x, lm.y);
        } else {
          filter.predict(1, q);
          filter.update(lm.x, lm.y, r);
        }
      } else {
        this.extrapolatedFrames[i]++;
        if (this.extrapolatedFrames[i] > MAX_JOINT_EXTRAPOLATE_FRAMES) {
          // 连续不可见超限：重置该点滤波器并标记无效，防止旧点滞留空地拉出长线
          filter.reset();
          this.extrapolatedFrames[i] = 0;
          points.push({
            x: lm.x,
            y: lm.y,
            z: lm.z,
            visibility: lm.visibility,
            rawX: lm.x,
            rawY: lm.y,
            extrapolated: true,
            valid: false,
          });
          smoothRow.push(null);
          continue;
        }
        // 遮挡/出镜期间限制外推速度并逐步衰减，防止远端关节点飘移折叠
        filter.clampVelocity(MAX_EXTRAPOLATE_STEP);
        filter.predict(1, q);
        filter.dampVelocity(0.75);
        const pos = filter.position;
        const withinBody = isLandmarkInExtendedFrame(pos, 0.08) &&
          (!frameCenter || Math.hypot(pos.x - frameCenter.x, pos.y - frameCenter.y) <= maxJointRadius);
        if (!withinBody) {
          filter.reset();
          this.extrapolatedFrames[i] = 0;
          points.push({
            x: lm.x,
            y: lm.y,
            z: lm.z,
            visibility: lm.visibility,
            rawX: lm.x,
            rawY: lm.y,
            extrapolated: true,
            valid: false,
          });
          smoothRow.push(null);
          continue;
        }
      }

      const pos = filter.position;
      points.push({
        x: pos.x,
        y: pos.y,
        z: lm.z,
        visibility: lm.visibility,
        rawX: lm.x,
        rawY: lm.y,
        extrapolated: !usable,
        valid: true,
      });
      // 抖动统计口径与原始对齐：仅在原始可用的帧计入平滑值
      smoothRow.push(usable ? { x: pos.x, y: pos.y } : null);
    }

    return this.finalizeJitter(points, rawRow, smoothRow, didReset);
  }

  private finalizeJitter(
    points: SmoothedPosePoint[],
    rawRow: Array<KalmanPoint | null>,
    smoothRow: Array<KalmanPoint | null>,
    didReset = false,
  ): PoseSmootherResult {
    this.rawHist.push(rawRow);
    this.smoothHist.push(smoothRow);
    if (this.rawHist.length > JITTER_WINDOW) this.rawHist.shift();
    if (this.smoothHist.length > JITTER_WINDOW) this.smoothHist.shift();

    const rawJitterRms = this.aggregateJitter(this.rawHist);
    const smoothedJitterRms = this.aggregateJitter(this.smoothHist);
    const jitterReductionPct =
      rawJitterRms > 1e-9 ? (1 - smoothedJitterRms / rawJitterRms) * 100 : 0;

    return { points, rawJitterRms, smoothedJitterRms, jitterReductionPct, didReset };
  }

  /**
   * 聚合 33 个点在滑窗内的二阶差分抖动 RMS。
   * 统计口径与 kalman.ts 的 computeJitterRms 完全一致：只统计连续三帧都有值的位置。
   */
  private aggregateJitter(hist: Array<Array<KalmanPoint | null>>): number {
    if (hist.length < 3) return 0;
    const series: Array<KalmanPoint | null> = [];
    for (let j = 0; j < POSE_LANDMARK_COUNT; j++) {
      for (let i = 1; i < hist.length - 1; i++) {
        const prev = hist[i - 1][j];
        const cur = hist[i][j];
        const next = hist[i + 1][j];
        // 逐点逐窗口展开为独立三元组，复用统一 RMS 实现
        if (prev && cur && next) {
          series.push(prev, cur, next);
          // 用占位 null 隔断相邻三元组，避免跨窗口串接
          series.push(null);
        }
      }
    }
    return computeJitterRms(series);
  }

  /** 清空全部滤波器状态与抖动滑窗 */
  reset(): void {
    for (const f of this.filters) f.reset();
    this.extrapolatedFrames.fill(0);
    this.missingPoseFrames = 0;
    this.rawHist = [];
    this.smoothHist = [];
  }
}

// ---------------------------------------------------------------------
// 骨骼几何特征提取
// ---------------------------------------------------------------------
export interface PoseGeometry {
  /** 全身躯干及双臂关键点（含双髋）是否齐备可用 */
  valid: boolean;
  /** 上半身关键点（鼻、双肩、双肘、双腕）是否齐备可用（用于坐姿近景举双手 / T-Pose） */
  upperBodyValid: boolean;
  /** 肩-肘-腕夹角（°） */
  leftElbowDeg: number;
  rightElbowDeg: number;
  /** 髋-肩-肘外展角（°） */
  leftShoulderDeg: number;
  rightShoulderDeg: number;
  /** 髋-膝-踝夹角（°） */
  leftKneeDeg: number;
  rightKneeDeg: number;
  /** 肩中点到髋中点的距离，用于尺度无关归一化 */
  torsoScale: number;
  /** 左右肩距离 */
  shoulderWidth: number;

  noseX: number;
  noseY: number;
  leftWristX: number;
  leftWristY: number;
  rightWristX: number;
  rightWristY: number;
  leftShoulderX: number;
  leftShoulderY: number;
  rightShoulderX: number;
  rightShoulderY: number;
  /** 双腕水平距离 */
  wristSpanX: number;

  /** 归一化相对高度：鼻尖 y 减去腕 y（>0 表示腕高于鼻） */
  leftWristAboveNose: number;
  rightWristAboveNose: number;
  /** 肩 y 减去腕 y（>0 表示腕高于同侧肩） */
  leftWristAboveShoulder: number;
  rightWristAboveShoulder: number;
  /** 髋中点相对坐标 */
  hipCenterX: number;
  hipCenterY: number;
  /** 肩中点纵坐标 */
  shoulderCenterY: number;

  leftElbowY: number;
  rightElbowY: number;
  /** 左右大腿垂直投影与躯干尺度之比（(knee.y - hip.y) / torsoScale），站立约 0.68~0.85，深蹲明显收缩 */
  leftThighDropRatio: number;
  rightThighDropRatio: number;
  leftKneeVisibility: number;
  rightKneeVisibility: number;
  leftAnkleVisibility: number;
  rightAnkleVisibility: number;
  /** 左腿髋-膝-踝是否在画幅内、可见且解剖几何合理（供深蹲防误判校验） */
  leftLegValidForSquat: boolean;
  /** 右腿髋-膝-踝是否在画幅内、可见且解剖几何合理（供深蹲防误判校验） */
  rightLegValidForSquat: boolean;
}

function isInFrameForLowerBody(p: PoseLandmark2D | undefined, maxY = 0.98): boolean {
  if (!p) return false;
  return p.x >= -0.02 && p.x <= 1.02 && p.y >= -0.02 && p.y <= maxY;
}

function isPointExtrapolated(p: PoseLandmark2D | undefined): boolean {
  return Boolean((p as Partial<SmoothedPosePoint> | undefined)?.extrapolated);
}

function angleDegAt(
  a: PoseLandmark2D | undefined,
  b: PoseLandmark2D | undefined,
  c: PoseLandmark2D | undefined,
  aspectRatio = 1,
): number {
  if (!a || !b || !c) return 180;
  const ux = (a.x - b.x) * aspectRatio;
  const uy = a.y - b.y;
  const vx = (c.x - b.x) * aspectRatio;
  const vy = c.y - b.y;
  const nu = Math.hypot(ux, uy);
  const nv = Math.hypot(vx, vy);
  if (nu < 1e-9 || nv < 1e-9) return 180;
  const cos = Math.max(-1, Math.min(1, (ux * vx + uy * vy) / (nu * nv)));
  return (Math.acos(cos) * 180) / Math.PI;
}

/**
 * 提取骨骼几何特征；传入画幅宽高比 aspectRatio (W/H) 将归一化坐标还原为等比例几何空间，
 * 避免 16:9 / 9:16 画面扭曲肘膝夹角与肩宽/躯干比例；关键点缺失时返回安全默认值。
 */
export function extractPoseGeometry(landmarks: PoseLandmark2D[], aspectRatio = 1): PoseGeometry {
  const ar = Number.isFinite(aspectRatio) && aspectRatio > 0.1 ? aspectRatio : 1;
  const p = (idx: number): PoseLandmark2D | undefined => {
    const pt = landmarks[idx];
    if (!pt || (pt as Partial<SmoothedPosePoint>).valid === false) return undefined;
    return pt;
  };
  const nose = p(POSE_IDX.nose);
  const lShoulder = p(POSE_IDX.leftShoulder);
  const rShoulder = p(POSE_IDX.rightShoulder);
  const lElbow = p(POSE_IDX.leftElbow);
  const rElbow = p(POSE_IDX.rightElbow);
  const lWrist = p(POSE_IDX.leftWrist);
  const rWrist = p(POSE_IDX.rightWrist);
  const lHip = p(POSE_IDX.leftHip);
  const rHip = p(POSE_IDX.rightHip);
  const lKnee = p(POSE_IDX.leftKnee);
  const rKnee = p(POSE_IDX.rightKnee);
  const lAnkle = p(POSE_IDX.leftAnkle);
  const rAnkle = p(POSE_IDX.rightAnkle);

  const upperBodyValid = Boolean(
    nose && lShoulder && rShoulder && lElbow && rElbow && lWrist && rWrist,
  );
  const valid = Boolean(upperBodyValid && lHip && rHip);

  const shoulderCenterX = lShoulder && rShoulder ? (lShoulder.x + rShoulder.x) / 2 : 0;
  const shoulderCenterY = lShoulder && rShoulder ? (lShoulder.y + rShoulder.y) / 2 : 0;
  const hipCenterX = lHip && rHip ? (lHip.x + rHip.x) / 2 : 0;
  const hipCenterY = lHip && rHip ? (lHip.y + rHip.y) / 2 : 0;

  const shoulderWidth = Math.max(
    1e-4,
    lShoulder && rShoulder
      ? Math.hypot((lShoulder.x - rShoulder.x) * ar, lShoulder.y - rShoulder.y)
      : 0,
  );
  // 尺度无关基准：优先取肩中点到髋中点距离；坐姿近景无髋部时按肩宽 / 鼻肩距估算躯干尺度
  const torsoScale =
    lShoulder && rShoulder && lHip && rHip
      ? Math.max(1e-4, Math.hypot((shoulderCenterX - hipCenterX) * ar, shoulderCenterY - hipCenterY))
      : Math.max(
          1e-4,
          shoulderWidth * 1.25,
          nose && lShoulder && rShoulder ? Math.abs(shoulderCenterY - nose.y) * 2.2 : 0,
        );

  const noseX = nose?.x ?? 0;
  const noseY = nose?.y ?? 0;
  const leftWristX = lWrist?.x ?? 0;
  const leftWristY = lWrist?.y ?? 0;
  const rightWristX = rWrist?.x ?? 0;
  const rightWristY = rWrist?.y ?? 0;
  const leftShoulderY = lShoulder?.y ?? 0;
  const rightShoulderY = rShoulder?.y ?? 0;

  const leftKneeDeg = angleDegAt(lHip, lKnee, lAnkle, ar);
  const rightKneeDeg = angleDegAt(rHip, rKnee, rAnkle, ar);

  // 下肢合法性校验：必须髋/膝/踝均高可见度且非卡尔曼纯外推、均在画幅内（避开底边截断）、踝显著低于膝、膝角处于生理范围
  const checkLegValid = (
    hip: PoseLandmark2D | undefined,
    knee: PoseLandmark2D | undefined,
    ankle: PoseLandmark2D | undefined,
    kneeDeg: number,
  ): boolean => {
    if (!hip || !knee || !ankle) return false;
    const hipVis = hip.visibility ?? 0;
    const kneeVis = knee.visibility ?? 0;
    const ankleVis = ankle.visibility ?? 0;
    if (hipVis < 0.55 || kneeVis < 0.6 || ankleVis < 0.6) return false;
    if (isPointExtrapolated(knee) || isPointExtrapolated(ankle)) return false;
    if (
      !isInFrameForLowerBody(hip, 0.96) ||
      !isInFrameForLowerBody(knee, 0.94) ||
      !isInFrameForLowerBody(ankle, 0.96)
    ) {
      return false;
    }
    // 生理几何合理性：小腿有真实垂直长度、膝不能高于躯干上部、膝角不能是折叠误检（<45°）
    if (ankle.y <= knee.y + 0.22 * torsoScale) return false;
    if (knee.y < hip.y - 0.12 * torsoScale) return false;
    if (kneeDeg < 45) return false;
    return true;
  };

  const leftThighDropRatio = lHip && lKnee ? (lKnee.y - lHip.y) / torsoScale : 1;
  const rightThighDropRatio = rHip && rKnee ? (rKnee.y - rHip.y) / torsoScale : 1;

  return {
    valid,
    upperBodyValid,
    leftElbowDeg: angleDegAt(lShoulder, lElbow, lWrist, ar),
    rightElbowDeg: angleDegAt(rShoulder, rElbow, rWrist, ar),
    leftShoulderDeg: angleDegAt(lHip, lShoulder, lElbow, ar),
    rightShoulderDeg: angleDegAt(rHip, rShoulder, rElbow, ar),
    leftKneeDeg,
    rightKneeDeg,
    torsoScale,
    shoulderWidth,
    noseX,
    noseY,
    leftWristX,
    leftWristY,
    rightWristX,
    rightWristY,
    leftShoulderX: lShoulder?.x ?? 0,
    leftShoulderY,
    rightShoulderX: rShoulder?.x ?? 0,
    rightShoulderY,
    wristSpanX: Math.abs(leftWristX - rightWristX) * ar,
    leftWristAboveNose: noseY - leftWristY,
    rightWristAboveNose: noseY - rightWristY,
    leftWristAboveShoulder: leftShoulderY - leftWristY,
    rightWristAboveShoulder: rightShoulderY - rightWristY,
    hipCenterX,
    hipCenterY,
    shoulderCenterY,
    leftElbowY: lElbow?.y ?? 0,
    rightElbowY: rElbow?.y ?? 0,
    leftThighDropRatio,
    rightThighDropRatio,
    leftKneeVisibility: lKnee?.visibility ?? 0,
    rightKneeVisibility: rKnee?.visibility ?? 0,
    leftAnkleVisibility: lAnkle?.visibility ?? 0,
    rightAnkleVisibility: rAnkle?.visibility ?? 0,
    leftLegValidForSquat: checkLegValid(lHip, lKnee, lAnkle, leftKneeDeg),
    rightLegValidForSquat: checkLegValid(rHip, rKnee, rAnkle, rightKneeDeg),
  };
}

// ---------------------------------------------------------------------
// 在线动作识别器（时序滑窗 + 投票平滑 + 滞后计数器）
// ---------------------------------------------------------------------
export interface ActionCounters {
  /** 深蹲完成次数 */
  squat: number;
  /** 举双手完成次数 */
  handsUp: number;
  /** 挥手次数 */
  wave: number;
}

export interface ActionAngles {
  leftElbowDeg: number;
  rightElbowDeg: number;
  leftShoulderDeg: number;
  rightShoulderDeg: number;
  leftKneeDeg: number;
  rightKneeDeg: number;
}

export interface ActionFrameResult {
  /** 本帧是否存在有效人体姿态 */
  hasPose?: boolean;
  /** 本帧瞬时判定 */
  rawAction: ActionClass;
  /** 近 12 帧加权投票后的稳定判定 */
  smoothedAction: ActionClass;
  labelCn: string;
  /** 平滑判定的投票置信度（0~1） */
  confidence: number;
  /** 7 类单帧归一化置信度分布 */
  scores: Record<ActionClass, number>;
  /** 7 类近 12 帧加权平滑置信度分布（与 smoothedAction / confidence 严格一致） */
  smoothedScores: Record<ActionClass, number>;
  angles: ActionAngles;
  /** 左右腿是否完整入镜且解剖合理（供画布隐藏半身视频的伪膝角标注） */
  legValid?: { left: boolean; right: boolean };
  counters: ActionCounters;
  /** 中文一句几何判定依据 */
  reason: string;
  /** 卡尔曼抖动降幅百分比（由去抖器提供） */
  jitterReductionPct: number;
}

interface HistoryFrame {
  timeMs: number;
  rawAction: ActionClass;
  scores: Record<ActionClass, number>;
  reason: string;
  leftWristY: number;
  rightWristY: number;
  hipCenterY: number;
  shoulderCenterY: number;
  torsoScale: number;
}

const WINDOW_SIZE = 60;
const VOTE_FRAMES = 12;
const JUMP_WINDOW_MS = 1200;
interface WaveSample {
  timeMs: number;
  side: 'left' | 'right';
  wrist: number;
  finger?: number;
  palmTilt?: number;
  anchorIsNose: boolean;
}

interface ActionObservation {
  raw: PoseLandmark2D[];
  timeMs: number;
  minVisibility?: number;
  /** 本帧是否发生了跟踪目标切换（用于清空时序滑窗、防止跨人误触发挥手/开合跳） */
  poseSwitched?: boolean;
  /** 当前视频/图像画幅宽高比 (width / height)，用于消除 16:9 / 9:16 归一化坐标拉伸畸变 */
  aspectRatio?: number;
}

const WAVE_WINDOW_MS = 1100;

function inView(p: PoseLandmark2D | undefined, threshold: number): p is PoseLandmark2D {
  return !!p && (p.visibility ?? 1) >= threshold &&
    p.x >= 0 && p.x <= 1 && p.y >= 0 && p.y <= 1;
}

export interface PrimaryPoseOptions {
  /** 判定有效姿态时的最小可见度阈值，默认 0.5 */
  minVisibility?: number;
  /** 上一帧已跟踪主体的锚点中心，用于多人场景维持目标连续性 */
  previousCenter?: { x: number; y: number };
}

function isReliablePoseCandidate(pose: PoseLandmark2D[], minVisibility: number): boolean {
  if (pose.length === 0) return false;
  let visibleCount = 0;
  let coreVisibleCount = 0;
  for (let i = 0; i < pose.length; i++) {
    if (inView(pose[i], minVisibility)) visibleCount++;
  }
  for (const idx of CORE_ANCHOR_INDICES) {
    if (inView(pose[idx], minVisibility)) coreVisibleCount++;
  }
  return coreVisibleCount >= 2 || visibleCount >= 3;
}

/**
 * 多人视频只分析一人：
 * 1. 先剔除低置信度/出界的无效候选；
 * 2. 若提供上一帧锚点中心且存在邻近目标，优先保持连续跟踪同一主体；
 * 3. 否则按双肩中点靠近画面水平中心选择主体，避免依赖检测返回顺序。
 */
export function selectPrimaryPose(
  poses: PoseLandmark2D[][],
  options?: PrimaryPoseOptions,
): PoseLandmark2D[] {
  const minVis = options?.minVisibility ?? 0.5;
  const candidates = poses.filter((pose) => isReliablePoseCandidate(pose, minVis));
  if (candidates.length === 0) return [];

  const prev = options?.previousCenter;
  if (prev) {
    let tracked: PoseLandmark2D[] | null = null;
    let bestDist = 0.18;
    for (const pose of candidates) {
      const center = computePoseAnchorCenter(pose, minVis);
      if (!center) continue;
      const dist = Math.hypot(center.x - prev.x, center.y - prev.y);
      if (dist <= bestDist) {
        bestDist = dist;
        tracked = pose;
      }
    }
    if (tracked) return tracked;
  }

  let primary = candidates[0];
  let best = Infinity;
  for (const pose of candidates) {
    const left = pose[POSE_IDX.leftShoulder];
    const right = pose[POSE_IDX.rightShoulder];
    if (!inView(left, minVis) || !inView(right, minVis)) continue;
    const distance = Math.abs((left.x + right.x) / 2 - 0.5);
    if (distance < best) {
      primary = pose;
      best = distance;
    }
  }
  return primary;
}

/** 只用原始观测判断侧身遮挡，避免把卡尔曼外推的手腕当成可见关节。 */
function profileEvidence({ raw, minVisibility = 0.5, aspectRatio = 1 }: ActionObservation) {
  const ar = Number.isFinite(aspectRatio) && aspectRatio > 0.1 ? aspectRatio : 1;
  const left = inView(raw[POSE_IDX.leftWrist], minVisibility);
  const right = inView(raw[POSE_IDX.rightWrist], minVisibility);
  if (left === right) return;
  const wrist = left ? POSE_IDX.leftWrist : POSE_IDX.rightWrist;
  const elbow = left ? POSE_IDX.leftElbow : POSE_IDX.rightElbow;
  const farElbow = left ? POSE_IDX.rightElbow : POSE_IDX.leftElbow;
  const farWrist = left ? POSE_IDX.rightWrist : POSE_IDX.leftWrist;
  const required = [POSE_IDX.nose, POSE_IDX.leftShoulder, POSE_IDX.rightShoulder,
    POSE_IDX.leftHip, POSE_IDX.rightHip, elbow];
  if (!required.every((i) => inView(raw[i], minVisibility))) return;
  // 远侧肘腕只能提供辅助证据，完全丢失、出框或手臂下垂时不推断动作。
  if (!inView(raw[farElbow], 0.02) || !inView(raw[farWrist], 0.02)) return;
  const g = extractPoseGeometry(raw, ar);
  const ts = g.torsoScale;
  if (g.shoulderWidth > 0.4 * ts || g.hipCenterY - g.shoulderCenterY < 0.85 * ts) return;
  const faceDistance = Math.hypot((raw[wrist].x - g.noseX) * ar, raw[wrist].y - g.noseY) / ts;
  const height = (i: number) => (g.shoulderCenterY - raw[i].y) / ts;
  if (faceDistance >= 0.35 || height(wrist) <= 0.05 || Math.abs(height(elbow)) >= 0.25 ||
      Math.abs(height(farElbow)) >= 0.38 || Math.abs(height(farWrist)) >= 0.45 ||
      g.wristSpanX >= 0.5 * ts) return;
  const strong = inView(raw[farElbow], 0.1) && inView(raw[farWrist], 0.1);
  // 遮挡加深后只允许可靠的近侧观测短暂延续既有判定，不能启动新动作。
  if (!strong && (faceDistance > 0.2 || !inView(raw[wrist], 0.7) || !inView(raw[elbow], 0.7))) return;
  return { wrist, strong };
}

function canShowStanding(g: PoseGeometry): boolean {
  return g.valid && (g.leftLegValidForSquat || g.rightLegValidForSquat);
}

// 三点中值滤除单帧跳点，要求同一转折点前后都有足够大的反向位移。
function swingAmplitude(xs: number[]): number {
  if (xs.length < 6) return 0;
  const smooth = xs.slice(1, -1).map((x, i) => [xs[i], x, xs[i + 2]].sort((a, b) => a - b)[1]);
  const lows = smooth.slice();
  const highs = smooth.slice();
  for (let i = smooth.length - 2; i >= 0; i--) {
    lows[i] = Math.min(smooth[i], lows[i + 1]);
    highs[i] = Math.max(smooth[i], highs[i + 1]);
  }
  let low = smooth[0];
  let high = low;
  let amplitude = 0;
  for (let i = 1; i < smooth.length - 1; i++) {
    const x = smooth[i];
    const peak = x - Math.max(low, lows[i + 1]);
    const trough = Math.min(high, highs[i + 1]) - x;
    amplitude = Math.max(amplitude, peak, trough);
    low = Math.min(low, x);
    high = Math.max(high, x);
  }
  return amplitude;
}

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

/**
 * 在线动作识别器：白盒几何规则打分 + 滑窗时序特征 + 加权投票平滑 + 滞后计数器
 */
export class OnlineActionRecognizer {
  private history: HistoryFrame[] = [];
  private waveSamples: WaveSample[] = [];
  private profileSamples: { timeMs: number; wrist?: number }[] = [];
  private confirmedProfile?: { timeMs: number; wrist: number };
  private counters: ActionCounters = { squat: 0, handsUp: 0, wave: 0 };

  // 滞后计数器状态机
  private squatStreak = 0;
  private squatArmed = false;
  private handsUpStreak = 0;
  private handsUpArmed = false;
  private waveStreak = 0;

  /**
   * 输入一帧（建议使用卡尔曼平滑后的）33 点关键点，输出动作判定与计数。
   * @param jitterReductionPct 卡尔曼抖动降幅（由去抖器提供，仅透传）
   */
  update(landmarks: PoseLandmark2D[], jitterReductionPct = 0, observation?: ActionObservation): ActionFrameResult {
    const hasPose = landmarks.length > 0 && landmarks.some((p) => (p as Partial<SmoothedPosePoint>).valid !== false);
    if (!hasPose) {
      this.resetHistory();
      const emptyScores = {} as Record<ActionClass, number>;
      for (const k of ACTION_CLASSES) emptyScores[k] = 0;
      return {
        hasPose: false,
        rawAction: 'standing',
        smoothedAction: 'standing',
        labelCn: '未检测到人体',
        confidence: 0,
        scores: emptyScores,
        smoothedScores: { ...emptyScores },
        angles: {
          leftElbowDeg: 180,
          rightElbowDeg: 180,
          leftShoulderDeg: 180,
          rightShoulderDeg: 180,
          leftKneeDeg: 180,
          rightKneeDeg: 180,
        },
        legValid: { left: false, right: false },
        counters: { ...this.counters },
        reason: '当前画面未检测到有效人体姿态（远景小目标或遮挡时可靠近镜头或切换姿态样例）。',
        jitterReductionPct,
      };
    }

    const ar = Number.isFinite(observation?.aspectRatio) && (observation?.aspectRatio ?? 0) > 0.1
      ? observation!.aspectRatio!
      : 1;
    const g = extractPoseGeometry(landmarks, ar);
    const input: ActionObservation = observation ?? {
      raw: landmarks,
      timeMs: (this.profileSamples.at(-1)?.timeMs ?? 0) + 1000 / 30,
      aspectRatio: ar,
    };
    // 循环播放、回看或多人场景目标切换时，上一段的投票与轨迹不能带入新画面。
    if (input.poseSwitched || input.timeMs < (this.profileSamples.at(-1)?.timeMs ?? 0)) {
      this.resetHistory();
    }
    const profile = this.confirmProfile(input);
    if (profile) this.waveSamples = [];
    const waveScore = profile ? 0 : this.scoreWaving(input);
    const bothWristsVisible = [POSE_IDX.leftWrist, POSE_IDX.rightWrist].every(
      (idx) => inView(input.raw[idx], input.minVisibility ?? 0.5),
    );
    const rawScores = this.scoreFrame(g, waveScore, bothWristsVisible, profile, input.timeMs);

    // 归一化为 7 类置信度分布
    const sum = ACTION_CLASSES.reduce((acc, k) => acc + rawScores[k], 0);
    const scores = {} as Record<ActionClass, number>;
    let best: ActionClass = 'standing';
    let bestScore = -1;
    for (const k of ACTION_CLASSES) {
      scores[k] = sum > 1e-9 ? rawScores[k] / sum : k === 'standing' ? 1 : 0;
      if (scores[k] > bestScore) {
        bestScore = scores[k];
        best = k;
      }
    }
    const rawAction = best;
    const rawReason = profile && rawAction === 'archery'
      ? '侧身时一侧手腕可见度低，多帧检测到另一侧手腕靠近面部、双肘接近肩高 → 拉弓射箭'
      : this.buildReason(rawAction, g);

    // 写入历史滑窗
    this.history.push({
      timeMs: input.timeMs,
      rawAction,
      scores,
      reason: rawReason,
      leftWristY: g.leftWristY,
      rightWristY: g.rightWristY,
      hipCenterY: g.hipCenterY,
      shoulderCenterY: g.shoulderCenterY,
      torsoScale: g.torsoScale,
    });
    if (this.history.length > WINDOW_SIZE) this.history.shift();

    // 近 12 帧加权平滑分布（越近权重越高），保证胜出动作与置信度条完全一致
    const voteSlice = this.history.slice(-VOTE_FRAMES);
    const smoothedScores = {} as Record<ActionClass, number>;
    for (const k of ACTION_CLASSES) smoothedScores[k] = 0;
    let totalWeight = 0;
    voteSlice.forEach((h, i) => {
      const w = 1 + i / Math.max(1, voteSlice.length);
      totalWeight += w;
      for (const k of ACTION_CLASSES) {
        smoothedScores[k] += w * h.scores[k];
      }
    });
    let smoothedAction: ActionClass = 'standing';
    let topScore = -1;
    for (const k of ACTION_CLASSES) {
      smoothedScores[k] = totalWeight > 1e-9 ? smoothedScores[k] / totalWeight : k === 'standing' ? 1 : 0;
      if (smoothedScores[k] > topScore) {
        topScore = smoothedScores[k];
        smoothedAction = k;
      }
    }
    const confidence = topScore > 0 ? topScore : 1;

    // 判定依据优先匹配当前平滑胜出动作最近一次触发时的几何说明，避免与画布标签矛盾
    let reason = rawReason;
    if (smoothedAction !== rawAction) {
      for (let i = voteSlice.length - 1; i >= 0; i--) {
        if (voteSlice[i].rawAction === smoothedAction) {
          reason = voteSlice[i].reason;
          break;
        }
      }
    }

    // 滞后动作计数器（基于瞬时判定，避免滑窗延迟导致漏计）
    this.updateCounters(rawAction);

    return {
      hasPose: true,
      rawAction,
      smoothedAction,
      labelCn: smoothedAction === 'standing' && !canShowStanding(g)
        ? '未识别到动作' : ACTION_LABEL_CN[smoothedAction],
      confidence,
      scores,
      smoothedScores,
      angles: {
        leftElbowDeg: g.leftElbowDeg,
        rightElbowDeg: g.rightElbowDeg,
        leftShoulderDeg: g.leftShoulderDeg,
        rightShoulderDeg: g.rightShoulderDeg,
        leftKneeDeg: g.leftKneeDeg,
        rightKneeDeg: g.rightKneeDeg,
      },
      legValid: { left: g.leftLegValidForSquat, right: g.rightLegValidForSquat },
      counters: { ...this.counters },
      reason,
      jitterReductionPct,
    };
  }

  /** 清空滑窗与全部计数器 */
  reset(): void {
    this.resetHistory();
    this.counters = { squat: 0, handsUp: 0, wave: 0 };
  }

  private resetHistory(): void {
    this.history = [];
    this.waveSamples = [];
    this.profileSamples = [];
    this.confirmedProfile = undefined;
    this.squatStreak = 0;
    this.squatArmed = false;
    this.handsUpStreak = 0;
    this.handsUpArmed = false;
    this.waveStreak = 0;
  }

  /** 仅重置动作计数器（保留滑窗，避免切换输入源后计数突跳） */
  resetCounters(): void {
    this.counters = { squat: 0, handsUp: 0, wave: 0 };
    this.squatStreak = 0;
    this.squatArmed = false;
    this.handsUpStreak = 0;
    this.handsUpArmed = false;
    this.waveStreak = 0;
  }

  // -------------------------------------------------------------------
  // 7 类白盒打分规则
  // -------------------------------------------------------------------
  private scoreFrame(
    g: PoseGeometry,
    waveScore: number,
    bothWristsVisible: boolean,
    profile: boolean,
    timeMs: number,
  ): Record<ActionClass, number> {
    const baseline = 0.02;
    const raw: Record<ActionClass, number> = {
      hands_up: baseline,
      waving: baseline,
      t_pose: baseline,
      archery: profile ? 0.82 : baseline,
      squat: baseline,
      jumping_jack: baseline,
      standing: 0,
    };
    raw.waving = Math.max(baseline, waveScore);
    const ts = g.torsoScale;
    // 举双手与双臂平举仅依赖上半身关键点，坐姿近景（无髋部入镜）亦可稳定识别
    if (g.upperBodyValid && bothWristsVisible) {
      raw.hands_up = Math.max(baseline, this.scoreHandsUp(g, ts));
      raw.t_pose = Math.max(baseline, this.scoreTPose(g, ts));
    }
    if (g.valid && bothWristsVisible) {
      raw.archery = Math.max(baseline, this.scoreArchery(g, ts));
      raw.jumping_jack = Math.max(baseline, this.scoreJumpingJack(g, ts, timeMs));
      // 动态开合跳高点双腕也会高于鼻尖，抑制静态举双手抢分与误计数
      if (raw.jumping_jack > 0.7) {
        raw.hands_up = Math.min(raw.hands_up, 0.35);
      }
    }
    if (g.valid) raw.squat = Math.max(baseline, this.scoreSquat(g));

    // 站立作为「均未触发」时的稳态兜底，强度随最强动作置信度反比衰减
    const maxOther = Math.max(
      raw.hands_up,
      raw.waving,
      raw.t_pose,
      raw.archery,
      raw.squat,
      raw.jumping_jack,
    );
    raw.standing = 0.35 * (1 - maxOther);
    return raw;
  }

  /** 举双手：双腕 y 明显高于鼻尖/双耳，且双腕高出对应肩部 */
  private scoreHandsUp(g: PoseGeometry, ts: number): number {
    const needAboveNose = 0.05 * ts;
    const leftOk = g.leftWristAboveNose > needAboveNose && g.leftWristAboveShoulder > 0;
    const rightOk = g.rightWristAboveNose > needAboveNose && g.rightWristAboveShoulder > 0;
    if (!leftOk || !rightOk) return 0;
    const margin = Math.min(g.leftWristAboveNose, g.rightWristAboveNose) / ts;
    const sat = clamp01((margin - 0.05) / 0.45);
    return 0.72 + 0.28 * sat;
  }

  /** 最近 5 帧、350 ms 内至少 3 帧同侧命中才启动，弱观测不能续期。 */
  private confirmProfile(input: ActionObservation): boolean {
    const { timeMs } = input;
    const evidence = profileEvidence(input);
    const previous = this.profileSamples.at(-1);
    if (previous && timeMs === previous.timeMs) this.profileSamples.pop();
    this.profileSamples.push({ timeMs, wrist: evidence?.strong ? evidence.wrist : undefined });
    this.profileSamples = this.profileSamples.slice(-5).filter((s) => timeMs - s.timeMs <= 350);
    if (!evidence) {
      this.confirmedProfile = undefined;
      return false;
    }
    const { wrist, strong } = evidence;
    const continuing = this.confirmedProfile?.wrist === wrist && timeMs - this.confirmedProfile.timeMs <= 650;
    if (strong && (continuing || this.profileSamples.filter((s) => s.wrist === wrist).length >= 3)) {
      this.confirmedProfile = { timeMs, wrist };
      return true;
    }
    return continuing;
  }

  /** 用原始手部轨迹保留快速换向，横向距离按肩宽归一化，适应半身和宽屏画面。 */
  private scoreWaving({ raw, timeMs, minVisibility = 0.5, aspectRatio = 1 }: ActionObservation): number {
    const ar = Number.isFinite(aspectRatio) && aspectRatio > 0.1 ? aspectRatio : 1;
    const visible = (p?: PoseLandmark2D): p is PoseLandmark2D => inView(p, minVisibility);
    const left = raw[POSE_IDX.leftShoulder];
    const right = raw[POSE_IDX.rightShoulder];
    const width = visible(left) && visible(right) ? Math.abs(left.x - right.x) : 0;
    const previous = this.waveSamples.at(-1);
    if (previous && (timeMs <= previous.timeMs || timeMs - previous.timeMs > 250)) {
      this.waveSamples = [];
    }
    // 近景肩部常被裁切，限制肩宽阈值并保留单侧观测。
    const scale = width >= 0.04 ? Math.min(width, 0.36) : 0.32;
    const nose = raw[POSE_IDX.nose];
    const raised = (wrist: PoseLandmark2D, shoulder: PoseLandmark2D) =>
      visible(wrist) && (visible(shoulder)
        ? wrist.y <= shoulder.y + 0.2 * scale
        : visible(nose) && wrist.y <= nose.y + 0.08);

    const lw = raw[POSE_IDX.leftWrist];
    const rw = raw[POSE_IDX.rightWrist];
    const leftRaised = raised(lw, left);
    const rightRaised = raised(rw, right);
    if (leftRaised === rightRaised) {
      // 短暂遮挡可保留轨迹，明确放下手或双手举起时立即结束。
      if (visible(lw) && visible(rw)) this.waveSamples = [];
      return 0;
    }

    const side = leftRaised ? 'left' : 'right';
    const shoulder = leftRaised ? left : right;
    const wrist = leftRaised ? lw : rw;
    const finger = raw[leftRaised ? POSE_IDX.leftIndex : POSE_IDX.rightIndex];
    const pinky = raw[leftRaised ? POSE_IDX.leftPinky : POSE_IDX.rightPinky];
    // 以腕到食指、小指中点的方向衡量转腕，身体平移不改变该方向。
    let palmTilt: number | undefined;
    if (visible(finger) && visible(pinky)) {
      const dx = (finger.x + pinky.x) / 2 - wrist.x;
      const dy = wrist.y - (finger.y + pinky.y) / 2;
      if (dy > 0.035) palmTilt = Math.atan2(dx * ar, dy);
    }
    const anchor = visible(shoulder) ? shoulder : nose;
    if (previous?.side !== side || previous.anchorIsNose !== (anchor === nose)) this.waveSamples = [];
    const relativeX = (p: PoseLandmark2D) => p.x - anchor.x;
    this.waveSamples.push({
      timeMs, side, wrist: relativeX(wrist), palmTilt, anchorIsNose: anchor === nose,
      finger: visible(finger) && finger.y < wrist.y ? relativeX(finger) : undefined,
    });
    this.waveSamples = this.waveSamples.filter((sample) => timeMs - sample.timeMs <= WAVE_WINDOW_MS);
    const wristSwing = swingAmplitude(this.waveSamples.map((sample) => sample.wrist));
    const fingerSwing = swingAmplitude(this.waveSamples.flatMap((sample) =>
      sample.finger === undefined ? [] : [sample.finger],
    ));
    const tiltSwing = swingAmplitude(this.waveSamples.flatMap((sample) =>
      sample.palmTilt === undefined ? [] : [sample.palmTilt],
    ));
    const strength = Math.max(wristSwing / (0.18 * scale), fingerSwing / (0.25 * scale), tiltSwing / 0.32);
    return strength >= 1 ? 0.75 + 0.25 * clamp01(strength - 1) : 0;
  }

  /** 双臂平举：双肘角 ≥ 145°、双腕与双肩纵坐标差小、双腕水平距离 > 2.2×肩宽 */
  private scoreTPose(g: PoseGeometry, ts: number): number {
    if (g.leftElbowDeg < 145 || g.rightElbowDeg < 145) return 0;
    if (Math.abs(g.leftWristAboveShoulder) >= 0.22 * ts) return 0;
    if (Math.abs(g.rightWristAboveShoulder) >= 0.22 * ts) return 0;
    if (g.wristSpanX <= 2.2 * g.shoulderWidth) return 0;
    const sat = clamp01((g.wristSpanX / g.shoulderWidth - 2.2) / 1.2);
    return 0.75 + 0.25 * sat;
  }

  /**
   * 拉弓射箭（支持两种视角）：
   * 1) 正面/正侧标准拉弓：一侧拉弦臂高位屈肘（≤ 115°）、另一侧持弓臂伸直前推（≥ 120° 且差值 ≥ 30°）；
   * 2) 侧身纵深瞄准（如 archery.mp4 侧后机位）：持弓臂沿镜头纵深前伸导致 2D 投影缩短，
   *    表现为侧身站位（肩宽 ≤ 0.55×躯干尺度）、双肘与双腕均抬至肩/颌高度、且至少一侧拉弦肘锐角屈曲（≤ 95°）。
   */
  private scoreArchery(g: PoseGeometry, ts: number): number {
    // 分支 1：正面 / 正侧展开拉弓构型
    const evalLateral = (
      drawElbowDeg: number,
      bowElbowDeg: number,
      drawShoulderDeg: number,
      bowShoulderDeg: number,
      drawShoulderY: number,
      drawElbowY: number,
      drawWristY: number,
      drawWristAboveNose: number,
      bowShoulderY: number,
      bowWristY: number,
      bowWristAboveNose: number,
    ): number => {
      if (drawElbowDeg < 15 || drawElbowDeg > 115) return 0;
      if (bowElbowDeg < 120) return 0;
      const elbowDiff = bowElbowDeg - drawElbowDeg;
      if (elbowDiff < 30) return 0;

      if (drawShoulderDeg < 45) return 0;
      if (drawShoulderY - drawElbowY < -0.35 * ts) return 0;
      if (drawShoulderY - drawWristY < -0.3 * ts) return 0;
      if (drawWristAboveNose > 0.35 * ts) return 0;
      // 排除单手高举过头（如举牌/挥物）或持弓臂垂落造成的误判
      if (bowWristAboveNose > 0.4 * ts) return 0;
      if (bowShoulderY - bowWristY < -0.45 * ts) return 0;

      const bowLifted = g.hipCenterY - bowWristY >= 0.12 * ts || bowShoulderDeg >= 35;
      if (!bowLifted) return 0;

      const diffSat = clamp01((elbowDiff - 30) / 70);
      const liftSat = clamp01((drawShoulderDeg - 45) / 55);
      return 0.74 + 0.18 * diffSat + 0.08 * liftSat;
    };

    const lateralScore = Math.max(
      evalLateral(
        g.rightElbowDeg,
        g.leftElbowDeg,
        g.rightShoulderDeg,
        g.leftShoulderDeg,
        g.rightShoulderY,
        g.rightElbowY,
        g.rightWristY,
        g.rightWristAboveNose,
        g.leftShoulderY,
        g.leftWristY,
        g.leftWristAboveNose,
      ),
      evalLateral(
        g.leftElbowDeg,
        g.rightElbowDeg,
        g.leftShoulderDeg,
        g.rightShoulderDeg,
        g.leftShoulderY,
        g.leftElbowY,
        g.leftWristY,
        g.leftWristAboveNose,
        g.rightShoulderY,
        g.rightWristY,
        g.rightWristAboveNose,
      ),
    );

    // 分支 2：侧身纵深瞄准构型（持弓臂沿 Z 轴指向靶位时 2D 肘角会透视缩短）
    let sideProfileScore = 0;
    const isSideStance = g.shoulderWidth <= 0.55 * ts;
    const minElbow = Math.min(g.leftElbowDeg, g.rightElbowDeg);
    const maxElbow = Math.max(g.leftElbowDeg, g.rightElbowDeg);
    const bothWristsBelowHead =
      !(g.leftWristAboveNose > 0.15 * ts && g.rightWristAboveNose > 0.15 * ts);
    const bothElbowsRaised =
      g.leftShoulderY - g.leftElbowY >= -0.35 * ts &&
      g.rightShoulderY - g.rightElbowY >= -0.35 * ts;
    const bothWristsRaised =
      g.leftShoulderY - g.leftWristY >= -0.32 * ts &&
      g.rightShoulderY - g.rightWristY >= -0.32 * ts;
    const shouldersRaised =
      Math.max(g.leftShoulderDeg, g.rightShoulderDeg) >= 52 &&
      Math.min(g.leftShoulderDeg, g.rightShoulderDeg) >= 30;

    if (
      isSideStance &&
      bothWristsBelowHead &&
      bothElbowsRaised &&
      bothWristsRaised &&
      shouldersRaised &&
      minElbow >= 15 &&
      minElbow <= 95 &&
      maxElbow <= 145
    ) {
      const bendSat = clamp01((95 - minElbow) / 55);
      const liftSat = clamp01((Math.max(g.leftShoulderDeg, g.rightShoulderDeg) - 52) / 55);
      sideProfileScore = 0.76 + 0.14 * bendSat + 0.1 * liftSat;
    }

    return Math.max(lateralScore, sideProfileScore);
  }

  /** 深蹲：髋-膝-踝须完整高可见度入镜，支持侧/斜视屈膝角判定与正面深蹲大腿投影收缩判定 */
  private scoreSquat(g: PoseGeometry): number {
    const lOk = g.leftLegValidForSquat;
    const rOk = g.rightLegValidForSquat;
    if (lOk && rOk) {
      const avgDrop = (g.leftThighDropRatio + g.rightThighDropRatio) / 2;
      const avgKnee = (g.leftKneeDeg + g.rightKneeDeg) / 2;

      // 路径 1：侧视 / 斜视标准屈膝深蹲
      let angleScore = 0;
      if (Math.max(g.leftKneeDeg, g.rightKneeDeg) <= 150 && avgDrop <= 0.62 && avgKnee < 128) {
        angleScore = 0.72 + 0.28 * clamp01((128 - avgKnee) / 40);
      }

      // 路径 2：正对镜头深蹲（需为正面站姿且双膝均有一定屈曲，排除单腿直立行走或宽松衣裙造成的误判）
      let frontDropScore = 0;
      if (
        g.shoulderWidth >= 0.38 * g.torsoScale &&
        avgDrop <= 0.35 &&
        Math.max(g.leftThighDropRatio, g.rightThighDropRatio) <= 0.42 &&
        Math.max(g.leftKneeDeg, g.rightKneeDeg) <= 165
      ) {
        frontDropScore = 0.72 + 0.28 * clamp01((0.35 - avgDrop) / 0.25);
      }
      return Math.max(angleScore, frontDropScore);
    }

    let kneeAngle: number | null = null;
    const limit = 115;
    if (lOk) {
      // 单侧可见（纯侧视深蹲）需满足更严格屈膝与大腿下压条件，且另一侧不可明显伸直站立
      if (g.leftThighDropRatio > 0.55) return 0;
      if (g.rightKneeVisibility >= 0.4 && g.rightKneeDeg > 145) return 0;
      kneeAngle = g.leftKneeDeg;
    } else if (rOk) {
      if (g.rightThighDropRatio > 0.55) return 0;
      if (g.leftKneeVisibility >= 0.4 && g.leftKneeDeg > 145) return 0;
      kneeAngle = g.rightKneeDeg;
    }
    if (kneeAngle === null || kneeAngle >= limit) return 0;
    const sat = clamp01((limit - kneeAngle) / 40);
    return 0.72 + 0.28 * sat;
  }

  /** 开合跳：近 1.2 秒时间窗内双腕垂直往复摆幅大（含方向反转）且伴随躯干上下起伏（帧率无关） */
  private scoreJumpingJack(g: PoseGeometry, ts: number, timeMs: number): number {
    const recent = this.history.filter(
      (h) => timeMs >= h.timeMs && timeMs - h.timeMs <= JUMP_WINDOW_MS,
    );
    const ly = [...recent.map((h) => h.leftWristY), g.leftWristY];
    const ry = [...recent.map((h) => h.rightWristY), g.rightWristY];
    if (ly.length < 6) return 0;

    const ampL = Math.max(...ly) - Math.min(...ly);
    const ampR = Math.max(...ry) - Math.min(...ry);
    if (ampL <= 0.55 * ts || ampR <= 0.55 * ts) return 0;

    // 校验双腕均有真实的上下往复（而非单向抬手/举弓）
    const countReversals = (vals: number[]): number => {
      const deadband = 0.015 * ts;
      let rev = 0;
      let prevSign = 0;
      let anchor = vals[0];
      for (let i = 1; i < vals.length; i++) {
        const d = vals[i] - anchor;
        if (Math.abs(d) >= deadband) {
          const s = Math.sign(d);
          if (prevSign !== 0 && s !== prevSign) rev++;
          prevSign = s;
          anchor = vals[i];
        }
      }
      return rev;
    };
    if (countReversals(ly) < 1 || countReversals(ry) < 1) return 0;

    const hip = [...recent.map((h) => h.hipCenterY), g.hipCenterY];
    const shoulder = [...recent.map((h) => h.shoulderCenterY), g.shoulderCenterY];
    const bodyAmp = Math.max(
      Math.max(...hip) - Math.min(...hip),
      Math.max(...shoulder) - Math.min(...shoulder),
    );
    if (bodyAmp <= 0.06 * ts) return 0;

    const sat = clamp01((Math.min(ampL, ampR) / ts - 0.55) / 0.5);
    return 0.72 + 0.28 * sat;
  }

  // -------------------------------------------------------------------
  // 滞后计数器状态机
  // -------------------------------------------------------------------
  private updateCounters(rawAction: ActionClass): void {
    // 深蹲：standing → squat(持续≥3帧) → standing
    if (rawAction === 'squat') {
      this.squatStreak++;
      if (this.squatStreak >= 3) this.squatArmed = true;
    } else {
      if (this.squatArmed && rawAction === 'standing') this.counters.squat++;
      this.squatStreak = 0;
      this.squatArmed = false;
    }

    // 举双手：保持 ≥ 4 帧后放下（若紧接着转入开合跳，则不误计为静态举双手）
    if (rawAction === 'hands_up') {
      this.handsUpStreak++;
      if (this.handsUpStreak >= 4) this.handsUpArmed = true;
    } else {
      if (this.handsUpArmed && rawAction !== 'jumping_jack') this.counters.handsUp++;
      this.handsUpStreak = 0;
      this.handsUpArmed = false;
    }

    // 连续挥手只计一次，避免高帧率下同一段轨迹反复计数。
    if (rawAction === 'waving') {
      this.waveStreak++;
      if (this.waveStreak === 6) this.counters.wave++;
    } else {
      this.waveStreak = 0;
    }
  }

  // -------------------------------------------------------------------
  // 中文一句几何判定依据
  // -------------------------------------------------------------------
  private buildReason(rawAction: ActionClass, g: PoseGeometry): string {
    const fmt = (v: number) => Math.round(v).toString();
    if (rawAction === 'standing' && !canShowStanding(g)) {
      return '关键点不足以判断坐姿或站姿。挥手时保持手腕和手掌入镜，左右来回摆动。';
    }
    const ts = g.torsoScale;
    switch (rawAction) {
      case 'hands_up':
        return `双腕高于鼻尖 ${(Math.min(g.leftWristAboveNose, g.rightWristAboveNose) / ts).toFixed(2)}×躯干尺度，且均高出同侧肩部 → 举双手`;
      case 'waving':
        return `近 ${WAVE_WINDOW_MS / 1000} 秒内，单手抬至肩部附近或更高，手腕、食指左右往返或手掌左右摆动 → 挥手打招呼`;
      case 't_pose':
        return `左肘 ${fmt(g.leftElbowDeg)}° / 右肘 ${fmt(g.rightElbowDeg)}°，双腕展开 ${(g.wristSpanX / g.shoulderWidth).toFixed(1)}×肩宽 → 双臂平举`;
      case 'archery': {
        const maxElbow = Math.max(g.leftElbowDeg, g.rightElbowDeg);
        const minElbow = Math.min(g.leftElbowDeg, g.rightElbowDeg);
        if (maxElbow >= 120 && maxElbow - minElbow >= 30) {
          const rightDraws = g.rightElbowDeg < g.leftElbowDeg;
          const drawDeg = fmt(rightDraws ? g.rightElbowDeg : g.leftElbowDeg);
          const bowDeg = fmt(rightDraws ? g.leftElbowDeg : g.rightElbowDeg);
          const drawLabel = rightDraws ? '右臂拉弦' : '左臂拉弦';
          const bowLabel = rightDraws ? '左臂持弓' : '右臂持弓';
          return `${drawLabel}屈肘 ${drawDeg}°、${bowLabel}伸直 ${bowDeg}°，双臂高位形成拉弓构型 → 拉弓射箭`;
        }
        return `侧身举弓瞄准（左肘 ${fmt(g.leftElbowDeg)}° / 右肘 ${fmt(g.rightElbowDeg)}°，双臂抬至肩颌高度） → 拉弓射箭`;
      }
      case 'squat': {
        const avgKnee = (g.leftKneeDeg + g.rightKneeDeg) / 2;
        const avgDrop = (g.leftThighDropRatio + g.rightThighDropRatio) / 2;
        if (g.leftLegValidForSquat && g.rightLegValidForSquat && avgKnee >= 128) {
          return `正面深蹲：髋-膝-踝完整可见，大腿垂直投影收缩至 ${avgDrop.toFixed(2)}×躯干尺度 → 深蹲`;
        }
        return `髋-膝-踝完整可见，平均膝角 ${fmt(avgKnee)}°（左 ${fmt(g.leftKneeDeg)}° / 右 ${fmt(g.rightKneeDeg)}°），低于 128° 门限 → 深蹲`;
      }
      case 'jumping_jack':
        return `近 ${JUMP_WINDOW_MS / 1000} 秒内双腕大幅上下往复且髋/肩同步起伏 → 开合跳`;
      case 'standing':
      default:
        return `肘角 ${fmt(g.leftElbowDeg)}°/${fmt(g.rightElbowDeg)}°、膝角 ${fmt(g.leftKneeDeg)}°/${fmt(g.rightKneeDeg)}° 均未触发任何动作门限 → 自然站立`;
    }
  }
}
