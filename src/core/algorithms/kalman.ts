/**
 * 上机 7 · L1 纯前端 2D 常速度卡尔曼滤波引擎
 *
 * 状态向量 x_k = [x, y, v_x, v_y]^T，观测 z_k = [x, y]^T。
 * 过程噪声采用离散白噪声加速度模型：Q = q · [[dt⁴/4, 0, dt³/2, 0], ...]，
 * 观测噪声 R = r · I₂。
 */

export interface KalmanPoint {
  x: number;
  y: number;
}

export interface KalmanTraceOptions {
  /** 帧间时间步长，默认 1（单位：帧） */
  dt?: number;
  /** 过程噪声强度 Q */
  processNoiseQ: number;
  /** 观测噪声方差 R */
  measurementNoiseR: number;
  /** 初始速度标准差（像素/帧），默认 8 */
  initialVelocityStd?: number;
}

export interface KalmanFrameRecord {
  step: number;
  hasMeasurement: boolean;
  raw: KalmanPoint | null;
  /** 先验（Predict）位置 */
  pred: KalmanPoint;
  /** 后验（Update）位置；无观测时等于先验 */
  est: KalmanPoint;
  vx: number;
  vy: number;
  /** 位置通道卡尔曼增益 [K_x, K_y] */
  kalmanGainPos: [number, number];
  /** 新息范数 ||z - H·x⁻||，无观测时为 0 */
  innovationNorm: number;
  /** 2σ 置信椭圆长半轴（像素） */
  covRadiusX: number;
  /** 2σ 置信椭圆短半轴（像素） */
  covRadiusY: number;
  /** 长轴相对 x 轴的旋转角（弧度） */
  covAngleRad: number;
}

export interface KalmanTraceResult {
  dt: number;
  processNoiseQ: number;
  measurementNoiseR: number;
  records: KalmanFrameRecord[];
}

export interface NoisyTrackOptions {
  length?: number;
  noiseStd: number;
  dropoutStart?: number;
  dropoutEnd?: number;
  seed?: number;
}

export interface NoisyTrack {
  groundTruth: KalmanPoint[];
  measurements: Array<KalmanPoint | null>;
}

export type BodyJointFrame = Array<[number, number, number, 0 | 1, number, number]>;

export interface BodyJointFilterOptions {
  processNoiseQ: number;
  measurementNoiseR: number;
  confThreshold: number;
}

export interface BodyJointFilterSeriesPoint {
  step: number;
  rawX: number;
  rawY: number;
  conf: number;
  hasMeasurement: boolean;
  predX: number;
  predY: number;
  estX: number;
  estY: number;
  /** 官方参考滤波值（不可用帧为 0） */
  refX: number;
  refY: number;
  kalmanGainPos: [number, number];
  innovationNorm: number;
  covRadiusX: number;
  covRadiusY: number;
}

export interface BodyJointFilterResult {
  jointIdx: number;
  series: BodyJointFilterSeriesPoint[];
  measuredCount: number;
  dropoutCount: number;
  /** 原始轨迹抖动 RMS（二阶差分，像素/帧²） */
  rawJitterRms: number;
  /** 滤波后轨迹抖动 RMS */
  filteredJitterRms: number;
  /** 抖动降幅百分比 */
  reductionPct: number;
  /** 与官方参考滤波值的 RMS 偏差（仅统计参考值可用帧） */
  refErrorRms: number;
}

// ---------------------------------------------------------------------
// 极简矩阵工具（避免引入外部依赖）
// ---------------------------------------------------------------------
type Mat = number[][];

function matMul(a: Mat, b: Mat): Mat {
  const rows = a.length;
  const cols = b[0].length;
  const inner = b.length;
  const out: Mat = Array.from({ length: rows }, () => Array(cols).fill(0));
  for (let i = 0; i < rows; i++) {
    for (let k = 0; k < inner; k++) {
      const aik = a[i][k];
      if (aik === 0) continue;
      for (let j = 0; j < cols; j++) {
        out[i][j] += aik * b[k][j];
      }
    }
  }
  return out;
}

function matTranspose(a: Mat): Mat {
  const rows = a.length;
  const cols = a[0].length;
  return Array.from({ length: cols }, (_, j) => Array.from({ length: rows }, (__, i) => a[i][j]));
}

function matAdd(a: Mat, b: Mat): Mat {
  return a.map((row, i) => row.map((v, j) => v + b[i][j]));
}

function matSub(a: Mat, b: Mat): Mat {
  return a.map((row, i) => row.map((v, j) => v - b[i][j]));
}

function matIdentity(n: number): Mat {
  return Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (__, j) => (i === j ? 1 : 0)),
  );
}

function matScale(a: Mat, k: number): Mat {
  return a.map((row) => row.map((v) => v * k));
}

function inverse2x2(m: Mat): Mat {
  const det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
  if (Math.abs(det) < 1e-12) {
    // 退化保护：返回大增益矩阵，等价于「完全相信观测」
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

/** 由 2×2 协方差子阵特征分解得到 2σ 置信椭圆 */
function covarianceEllipse(p: Mat): { radiusX: number; radiusY: number; angleRad: number } {
  const p00 = p[0][0];
  const p01 = p[0][1];
  const p11 = p[1][1];
  const trace = p00 + p11;
  const disc = Math.sqrt(Math.max(0, (p00 - p11) * (p00 - p11) + 4 * p01 * p01));
  const lambdaMajor = Math.max(0, (trace + disc) / 2);
  const lambdaMinor = Math.max(0, (trace - disc) / 2);
  return {
    radiusX: 2 * Math.sqrt(lambdaMajor),
    radiusY: 2 * Math.sqrt(lambdaMinor),
    angleRad: 0.5 * Math.atan2(2 * p01, p00 - p11),
  };
}

// ---------------------------------------------------------------------
// 1. 2D 常速度卡尔曼滤波轨迹
// ---------------------------------------------------------------------
export function runKalman2DTrace(
  measurements: Array<KalmanPoint | null>,
  opts: KalmanTraceOptions,
): KalmanTraceResult {
  const dt = opts.dt ?? 1;
  const q = Math.max(1e-9, opts.processNoiseQ);
  const r = Math.max(1e-9, opts.measurementNoiseR);
  const vStd = opts.initialVelocityStd ?? 8;

  const F: Mat = [
    [1, 0, dt, 0],
    [0, 1, 0, dt],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
  ];
  const H: Mat = [
    [1, 0, 0, 0],
    [0, 1, 0, 0],
  ];
  const dt2 = dt * dt;
  const dt3 = dt2 * dt;
  const dt4 = dt2 * dt2;
  const Q: Mat = matScale(
    [
      [dt4 / 4, 0, dt3 / 2, 0],
      [0, dt4 / 4, 0, dt3 / 2],
      [dt3 / 2, 0, dt2, 0],
      [0, dt3 / 2, 0, dt2],
    ],
    q,
  );
  const R: Mat = [
    [r, 0],
    [0, r],
  ];

  // 初始位置协方差极大（首个观测到来时增益≈1 自动贴合），速度协方差取 vStd²
  let x: Mat = [[0], [0], [0], [0]];
  let P: Mat = [
    [1e6, 0, 0, 0],
    [0, 1e6, 0, 0],
    [0, 0, vStd * vStd, 0],
    [0, 0, 0, vStd * vStd],
  ];

  const records: KalmanFrameRecord[] = [];
  const identity4 = matIdentity(4);

  for (let k = 0; k < measurements.length; k++) {
    // ---- Predict ----
    const xPred = matMul(F, x);
    const pPred = matAdd(matMul(matMul(F, P), matTranspose(F)), Q);

    const z = measurements[k];
    let xPost = xPred;
    let pPost = pPred;
    let gainPos: [number, number] = [0, 0];
    let innovationNorm = 0;

    if (z) {
      // ---- Update ----
      const innovation: Mat = [[z.x - xPred[0][0]], [z.y - xPred[1][0]]];
      innovationNorm = Math.hypot(innovation[0][0], innovation[1][0]);
      const S = matAdd(matMul(matMul(H, pPred), matTranspose(H)), R);
      const K = matMul(matMul(pPred, matTranspose(H)), inverse2x2(S));
      gainPos = [K[0][0], K[1][1]];
      xPost = matAdd(xPred, matMul(K, innovation));
      // Joseph 稳定形式：P = (I-KH)P⁻(I-KH)ᵀ + K R Kᵀ
      const iMinusKH = matSub(identity4, matMul(K, H));
      pPost = matAdd(
        matMul(matMul(iMinusKH, pPred), matTranspose(iMinusKH)),
        matMul(matMul(K, R), matTranspose(K)),
      );
    }

    const ellipse = covarianceEllipse([
      [pPost[0][0], pPost[0][1]],
      [pPost[1][0], pPost[1][1]],
    ]);

    records.push({
      step: k,
      hasMeasurement: Boolean(z),
      raw: z ? { x: z.x, y: z.y } : null,
      pred: { x: xPred[0][0], y: xPred[1][0] },
      est: { x: xPost[0][0], y: xPost[1][0] },
      vx: xPost[2][0],
      vy: xPost[3][0],
      kalmanGainPos: gainPos,
      innovationNorm,
      covRadiusX: ellipse.radiusX,
      covRadiusY: ellipse.radiusY,
      covAngleRad: ellipse.angleRad,
    });

    x = xPost;
    P = pPost;
  }

  return { dt, processNoiseQ: q, measurementNoiseR: r, records };
}

// ---------------------------------------------------------------------
// 2. 确定性伪随机带噪轨迹生成
// ---------------------------------------------------------------------
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(rand: () => number): number {
  // Box-Muller 变换
  const u1 = Math.max(1e-12, rand());
  const u2 = rand();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

/** 生成平滑真值（S 形 + 抛物线运动）+ 确定性高斯噪声观测 + 可选遮挡区间 */
export function generateNoisy2DTrack(opts: NoisyTrackOptions): NoisyTrack {
  const length = Math.max(2, opts.length ?? 120);
  const noiseStd = Math.max(0, opts.noiseStd);
  const seed = opts.seed ?? 20261203;
  const rand = mulberry32(seed);

  const groundTruth: KalmanPoint[] = [];
  const measurements: Array<KalmanPoint | null> = [];
  for (let k = 0; k < length; k++) {
    const t = k / Math.max(1, length - 1);
    const gt: KalmanPoint = {
      x: 60 + 420 * t + 46 * Math.sin(t * Math.PI * 3),
      y: 110 + 150 * t * t + 42 * Math.sin(t * Math.PI * 2.2 + 0.6),
    };
    groundTruth.push(gt);

    const inDropout =
      opts.dropoutStart !== undefined &&
      opts.dropoutEnd !== undefined &&
      k >= opts.dropoutStart &&
      k <= opts.dropoutEnd;
    measurements.push(
      inDropout
        ? null
        : {
            x: gt.x + gaussian(rand) * noiseStd,
            y: gt.y + gaussian(rand) * noiseStd,
          },
    );
  }
  return { groundTruth, measurements };
}

// ---------------------------------------------------------------------
// 3. 真实人体关节点轨迹去抖
// ---------------------------------------------------------------------
/**
 * 抖动 RMS 定义：轨迹二阶差分（离散加速度）的均方根，
 * 只统计连续三帧都有观测的位置，避免丢帧外推段污染指标。
 */
export function computeJitterRms(points: Array<KalmanPoint | null>): number {
  let sum = 0;
  let count = 0;
  for (let i = 1; i < points.length - 1; i++) {
    const prev = points[i - 1];
    const cur = points[i];
    const next = points[i + 1];
    if (!prev || !cur || !next) continue;
    const ddx = next.x - 2 * cur.x + prev.x;
    const ddy = next.y - 2 * cur.y + prev.y;
    sum += ddx * ddx + ddy * ddy;
    count++;
  }
  return count > 0 ? Math.sqrt(sum / count) : 0;
}

/** 相对真值的 RMSE（仅统计有观测帧） */
export function computeTraceRmse(
  result: KalmanTraceResult,
  groundTruth: KalmanPoint[],
): { rawRmse: number; filteredRmse: number } {
  let rawSum = 0;
  let rawCount = 0;
  let filtSum = 0;
  let filtCount = 0;
  result.records.forEach((rec, i) => {
    const gt = groundTruth[i];
    if (!gt) return;
    if (rec.raw) {
      rawSum += (rec.raw.x - gt.x) ** 2 + (rec.raw.y - gt.y) ** 2;
      rawCount++;
    }
    filtSum += (rec.est.x - gt.x) ** 2 + (rec.est.y - gt.y) ** 2;
    filtCount++;
  });
  return {
    rawRmse: rawCount > 0 ? Math.sqrt(rawSum / rawCount) : 0,
    filteredRmse: filtCount > 0 ? Math.sqrt(filtSum / filtCount) : 0,
  };
}

/**
 * 对上机 7 真实 body_joint_kalman.json 的指定关节运行实时卡尔曼滤波
 * 当 conf < confThreshold 或 available === 0 时视为丢观测，仅执行 Predict。
 */
export function filterBodyJointTrajectory(
  frames: BodyJointFrame[],
  jointIdx: number,
  opts: BodyJointFilterOptions,
): BodyJointFilterResult {
  const measurements: Array<KalmanPoint | null> = [];
  const confs: number[] = [];
  const refs: KalmanPoint[] = [];

  for (const frame of frames) {
    const row = frame[jointIdx];
    if (!row) {
      measurements.push(null);
      confs.push(0);
      refs.push({ x: 0, y: 0 });
      continue;
    }
    const [rawX, rawY, conf, available, refX, refY] = row;
    confs.push(conf);
    refs.push({ x: refX, y: refY });
    measurements.push(available === 1 && conf >= opts.confThreshold ? { x: rawX, y: rawY } : null);
  }

  const trace = runKalman2DTrace(measurements, {
    dt: 1,
    processNoiseQ: opts.processNoiseQ,
    measurementNoiseR: opts.measurementNoiseR,
  });

  const series: BodyJointFilterSeriesPoint[] = trace.records.map((rec, i) => ({
    step: rec.step,
    rawX: frames[i]?.[jointIdx]?.[0] ?? 0,
    rawY: frames[i]?.[jointIdx]?.[1] ?? 0,
    conf: confs[i] ?? 0,
    hasMeasurement: rec.hasMeasurement,
    predX: rec.pred.x,
    predY: rec.pred.y,
    estX: rec.est.x,
    estY: rec.est.y,
    refX: refs[i]?.x ?? 0,
    refY: refs[i]?.y ?? 0,
    kalmanGainPos: rec.kalmanGainPos,
    innovationNorm: rec.innovationNorm,
    covRadiusX: rec.covRadiusX,
    covRadiusY: rec.covRadiusY,
  }));

  const rawJitterRms = computeJitterRms(measurements);
  // 滤波序列只在与原始观测相同的三帧窗口上统计，保证两者可比（丢帧外推段不计入）
  const filteredForJitter = trace.records.map((rec, i) =>
    measurements[i] ? { x: rec.est.x, y: rec.est.y } : null,
  );
  const filteredJitterRms = computeJitterRms(filteredForJitter);
  const reductionPct =
    rawJitterRms > 1e-9 ? (1 - filteredJitterRms / rawJitterRms) * 100 : 0;

  let refSum = 0;
  let refCount = 0;
  series.forEach((pt) => {
    if (pt.refX === 0 && pt.refY === 0) return;
    refSum += (pt.estX - pt.refX) ** 2 + (pt.estY - pt.refY) ** 2;
    refCount++;
  });

  const measuredCount = measurements.filter(Boolean).length;
  return {
    jointIdx,
    series,
    measuredCount,
    dropoutCount: measurements.length - measuredCount,
    rawJitterRms,
    filteredJitterRms,
    reductionPct,
    refErrorRms: refCount > 0 ? Math.sqrt(refSum / refCount) : 0,
  };
}
