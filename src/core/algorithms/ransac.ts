export interface MatchPair2D {
  id: number;
  pt1: [number, number]; // 目标图1坐标
  pt2: [number, number]; // 待变换图2坐标
  ratio: number;
  dist1?: number;
  dist2?: number;
  isInlier?: boolean;
}

export type Homography3x3 = [
  [number, number, number],
  [number, number, number],
  [number, number, number],
];

export interface RansacIterationRecord {
  iter: number;
  sampledIds: number[];
  H: Homography3x3;
  inlierIds: number[];
  inlierCount: number;
  bestInlierCountSoFar: number;
  bestHSoFar: Homography3x3;
}

function mulberry32(seed: number) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * 使用高斯消元法求解 8x8 线性方程组，由 4 对匹配点估计单应矩阵 H (pt2 -> pt1, H[2][2] = 1)
 */
export function solveHomography4Pt(
  pairs4: Array<{ src: [number, number]; dst: [number, number] }>,
): Homography3x3 | null {
  if (pairs4.length < 4) return null;

  const A: number[][] = [];
  const b: number[] = [];

  for (let i = 0; i < 4; i++) {
    const [x, y] = pairs4[i].src;
    const [u, v] = pairs4[i].dst;
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]);
    b.push(u);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]);
    b.push(v);
  }

  const n = 8;
  for (let col = 0; col < n; col++) {
    let maxRow = col;
    let maxVal = Math.abs(A[col][col]);
    for (let r = col + 1; r < n; r++) {
      const val = Math.abs(A[r][col]);
      if (val > maxVal) {
        maxVal = val;
        maxRow = r;
      }
    }
    if (maxVal < 1e-9) return null;

    if (maxRow !== col) {
      [A[col], A[maxRow]] = [A[maxRow], A[col]];
      [b[col], b[maxRow]] = [b[maxRow], b[col]];
    }

    const pivot = A[col][col];
    for (let c = col; c < n; c++) A[col][c] /= pivot;
    b[col] /= pivot;

    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = A[r][col];
      if (Math.abs(factor) < 1e-12) continue;
      for (let c = col; c < n; c++) {
        A[r][c] -= factor * A[col][c];
      }
      b[r] -= factor * b[col];
    }
  }

  return [
    [b[0], b[1], b[2]],
    [b[3], b[4], b[5]],
    [b[6], b[7], 1],
  ];
}

export function projectPointHomography(
  H: Homography3x3,
  pt: [number, number],
): [number, number] | null {
  const [x, y] = pt;
  const w = H[2][0] * x + H[2][1] * y + H[2][2];
  if (Math.abs(w) < 1e-8) return null;
  const u = (H[0][0] * x + H[0][1] * y + H[0][2]) / w;
  const v = (H[1][0] * x + H[1][1] * y + H[1][2]) / w;
  return [u, v];
}

export function runRansacHomography(
  matches: MatchPair2D[],
  options: { iterations?: number; reprojThreshold?: number; seed?: number } = {},
): {
  bestH: Homography3x3;
  bestInlierIds: number[];
  history: RansacIterationRecord[];
} {
  const { iterations = 24, reprojThreshold = 5.0, seed = 2026 } = options;
  const identity: Homography3x3 = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];

  if (matches.length < 4) {
    return { bestH: identity, bestInlierIds: [], history: [] };
  }

  const rand = mulberry32(seed);
  let bestH: Homography3x3 = identity;
  let bestInlierIds: number[] = [];
  const history: RansacIterationRecord[] = [];

  for (let iter = 1; iter <= iterations; iter++) {
    // 随机无放回抽取 4 对匹配点
    const indices = new Set<number>();
    let guard = 0;
    while (indices.size < 4 && guard < 60) {
      indices.add(Math.floor(rand() * matches.length));
      guard++;
    }
    const idxArr = Array.from(indices);
    if (idxArr.length < 4) continue;

    const pairs4 = idxArr.map((i) => ({
      src: matches[i].pt2,
      dst: matches[i].pt1,
    }));

    const H = solveHomography4Pt(pairs4) ?? bestH;
    const inlierIds: number[] = [];

    for (const m of matches) {
      const proj = projectPointHomography(H, m.pt2);
      if (!proj) continue;
      const err = Math.hypot(proj[0] - m.pt1[0], proj[1] - m.pt1[1]);
      if (err <= reprojThreshold) {
        inlierIds.push(m.id);
      }
    }

    if (inlierIds.length > bestInlierIds.length) {
      bestInlierIds = inlierIds;
      bestH = H;
    }

    history.push({
      iter,
      sampledIds: idxArr.map((i) => matches[i].id),
      H,
      inlierIds,
      inlierCount: inlierIds.length,
      bestInlierCountSoFar: bestInlierIds.length,
      bestHSoFar: bestH,
    });
  }

  return { bestH, bestInlierIds, history };
}
