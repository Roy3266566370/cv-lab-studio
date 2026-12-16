/**
 * 姿态估计对比（AlphaPose COCO-17 vs OpenPose BODY_25）人物配对与局部放大焦点工具
 */

export type PoseKeypoint = [number, number, number];

export interface PosePerson17Like {
  bbox: [number, number, number, number];
  detectorScore: number;
  keypoints: PoseKeypoint[];
}

export interface PosePerson25Like {
  keypoints: PoseKeypoint[];
}

/** COCO-17 关键点索引到 BODY_25 关键点索引的一一对应表 */
export const COCO17_TO_BODY25_PAIRS: ReadonlyArray<readonly [number, number]> = [
  [0, 0],   // 鼻子
  [1, 16],  // 左眼
  [2, 15],  // 右眼
  [3, 18],  // 左耳
  [4, 17],  // 右耳
  [5, 5],   // 左肩
  [6, 2],   // 右肩
  [7, 6],   // 左肘
  [8, 3],   // 右肘
  [9, 7],   // 左腕
  [10, 4],  // 右腕
  [11, 12], // 左髋
  [12, 9],  // 右髋
  [13, 13], // 左膝
  [14, 10], // 右膝
  [15, 14], // 左踝
  [16, 11], // 右踝
];

const BODY25_LEFT_FOOT_GROUP = [14, 19, 20, 21] as const;
const BODY25_RIGHT_FOOT_GROUP = [11, 22, 23, 24] as const;
const BODY25_FOOT_ONLY = [19, 20, 21, 22, 23, 24] as const;

export function keypointsCenter(kps: PoseKeypoint[]): { x: number; y: number } {
  let sx = 0;
  let sy = 0;
  let n = 0;
  for (const k of kps) {
    if (k[2] <= 0.05) continue;
    sx += k[0];
    sy += k[1];
    n++;
  }
  return n > 0 ? { x: sx / n, y: sy / n } : { x: 0, y: 0 };
}

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

/**
 * 将 Top-Down（AlphaPose COCO-17）选中的人物与 Bottom-Up（OpenPose BODY_25）人物精准配对。
 *
 * 使用共享 17 个解剖关节的中位像素距离而非全部 25 点无权质心，
 * 避免 OpenPose 局部遮挡或额外 6 个足部点拉偏质心导致的跨人错配；
 * 当最近候选仍超过人物尺度容差时返回 null，表示 Bottom-Up 未检出该目标。
 */
export function matchOpenPosePerson(
  alphaPerson: PosePerson17Like | null | undefined,
  openPeople: ReadonlyArray<PosePerson25Like>,
): number | null {
  if (!alphaPerson || openPeople.length === 0) return null;

  const [x1, y1, x2, y2] = alphaPerson.bbox;
  const bw = Math.max(1, x2 - x1);
  const bh = Math.max(1, y2 - y1);
  const boxDiag = Math.hypot(bw, bh);
  // 容差取人物尺度的合理比例，并设上限避免把远处的陌生人强行配对过来
  const maxAllowedDist = Math.max(22, Math.min(48, boxDiag * 0.22));

  let bestIdx: number | null = null;
  let bestScore = Number.POSITIVE_INFINITY;

  for (let i = 0; i < openPeople.length; i++) {
    const op = openPeople[i];
    const sharedDists: number[] = [];
    for (const [ci, bi] of COCO17_TO_BODY25_PAIRS) {
      const ka = alphaPerson.keypoints[ci];
      const kb = op.keypoints[bi];
      if (!ka || !kb) continue;
      if (ka[2] <= 0.1 || kb[2] <= 0.1) continue;
      sharedDists.push(Math.hypot(ka[0] - kb[0], ka[1] - kb[1]));
    }
    if (sharedDists.length < 3) continue;

    const med = median(sharedDists);
    const mean = sharedDists.reduce((s, d) => s + d, 0) / sharedDists.length;
    const score = med * 0.7 + mean * 0.3;
    // 同时校验中位距离与均值距离，拦截边缘残缺框（半身漂移到邻近人物）产生的假配对
    if (med <= maxAllowedDist && mean <= maxAllowedDist * 1.25 && score < bestScore) {
      bestScore = score;
      bestIdx = i;
    }
  }

  return bestIdx;
}

function groupBounds(pts: PoseKeypoint[]) {
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  let sumScore = 0;
  for (const p of pts) {
    minX = Math.min(minX, p[0]);
    maxX = Math.max(maxX, p[0]);
    minY = Math.min(minY, p[1]);
    maxY = Math.max(maxY, p[1]);
    sumScore += p[2];
  }
  return {
    cx: (minX + maxX) / 2,
    cy: (minY + maxY) / 2,
    spanX: maxX - minX,
    spanY: maxY - minY,
    sumScore,
  };
}

function clampFocus(x: number, y: number, width: number, height: number) {
  return {
    x: Math.max(0, Math.min(width, x)),
    y: Math.max(0, Math.min(height, y)),
  };
}

/**
 * 为当前选中的人物计算 4× 局部放大镜默认焦点：
 * 1. 优先对准 OpenPose 足部 + 脚踝；若双脚间距小于放大窗宽度的 90%，同时囊括双脚；
 *    若双脚分得太开（如坐姿），自动对准置信度更高的单侧脚部，避免焦点落在双脚间的空地；
 * 2. 若 OpenPose 未检出或无足部点，则退化为 AlphaPose 脚踝位置；
 * 3. 最终兜底为选中人物的检测框中心或样例默认焦点。
 */
export function computePersonFootFocus(
  alphaPerson: PosePerson17Like | null | undefined,
  openPerson: PosePerson25Like | null | undefined,
  fallback: { x: number; y: number; note: string },
  width: number,
  height: number,
  cropSide: number,
): { x: number; y: number; note: string } {
  const fitLimit = cropSide * 0.92;

  if (openPerson) {
    const hasFootTip = BODY25_FOOT_ONLY.some((i) => (openPerson.keypoints[i]?.[2] ?? 0) > 0.15);
    const leftPts = BODY25_LEFT_FOOT_GROUP.map((i) => openPerson.keypoints[i]).filter(
      (p): p is PoseKeypoint => Boolean(p && p[2] > 0.15),
    );
    const rightPts = BODY25_RIGHT_FOOT_GROUP.map((i) => openPerson.keypoints[i]).filter(
      (p): p is PoseKeypoint => Boolean(p && p[2] > 0.15),
    );
    const allPts = [...leftPts, ...rightPts];

    if (hasFootTip && allPts.length >= 2) {
      const all = groupBounds(allPts);
      if (all.spanX <= fitLimit && all.spanY <= fitLimit) {
        const pt = clampFocus(all.cx, all.cy, width, height);
        return {
          ...pt,
          note: '双脚足部区域：AlphaPose COCO-17 仅有左右脚踝 2 点，OpenPose BODY_25 额外给出大趾 / 小趾 / 脚跟共 6 个足部点',
        };
      }
      // 双脚跨度大于放大视窗：挑出包含足部点且总分更高的一侧脚部，避免焦点落入双脚之间的空白地毯
      const candidates = [leftPts, rightPts].filter((pts) => pts.length >= 2);
      if (candidates.length > 0) {
        const bestGroup = candidates.sort((a, b) => groupBounds(b).sumScore - groupBounds(a).sumScore)[0];
        const b = groupBounds(bestGroup);
        const pt = clampFocus(b.cx, b.cy, width, height);
        return {
          ...pt,
          note: '单侧足部特写（双脚跨度超过 4× 视窗，已自动对准清晰侧脚部）：对比 AlphaPose 脚踝与 OpenPose 足部 3 点',
        };
      }
    }
  }

  if (alphaPerson) {
    const ankles = [15, 16]
      .map((i) => alphaPerson.keypoints[i])
      .filter((p): p is PoseKeypoint => Boolean(p && p[2] > 0.15));
    if (ankles.length > 0) {
      const b = groupBounds(ankles);
      const chosen =
        ankles.length === 2 && (b.spanX > fitLimit || b.spanY > fitLimit)
          ? ankles[0][2] >= ankles[1][2]
            ? ankles[0]
            : ankles[1]
          : null;
      const pt = clampFocus(chosen ? chosen[0] : b.cx, chosen ? chosen[1] : b.cy, width, height);
      return {
        ...pt,
        note: openPerson
          ? '脚踝区域：OpenPose 未检出该人物足部点，当前聚焦脚踝定位对比'
          : '脚踝区域：OpenPose 未检出当前人物（Bottom-Up 漏检），当前展示 AlphaPose 脚踝定位',
      };
    }

    const [x1, y1, x2, y2] = alphaPerson.bbox;
    const pt = clampFocus((x1 + x2) / 2, (y1 + y2) / 2, width, height);
    return {
      ...pt,
      note: '人物躯干中心（未检出脚踝与足部关键点）',
    };
  }

  return fallback;
}
