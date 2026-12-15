export type MarginLossKind = 'softmax' | 'sphereface' | 'cosface' | 'arcface';
export interface MarginLossParams {
  kind: MarginLossKind;
  scaleS: number;
  marginM: number;
}

export const LOSS_NAMES = { softmax: 'Softmax', sphereface: 'SphereFace', cosface: 'CosFace', arcface: 'ArcFace' };
export const MARGINS = { softmax: 0, sphereface: 2, cosface: 0.35, arcface: 0.5 };
const rad = Math.PI / 180;

export function l2NormalizeVec(v: number[]): number[] {
  const norm = Math.hypot(...v);
  if (!norm) throw new RangeError('零向量没有方向');
  return v.map(x => x / norm);
}

function modifyCos(theta: number, kind: MarginLossKind, m: number) {
  if (kind === 'sphereface') return Math.cos(m * theta);
  const cosine = Math.cos(theta);
  if (kind === 'cosface') return cosine - m;
  if (kind === 'softmax') return cosine;
  // 超出余弦单调区时，使用单调延拓，防止越过 π 后目标分反升。
  return theta + m <= Math.PI ? Math.cos(theta + m) : cosine - m * Math.sin(m);
}

export function evaluateArcFaceStepByStep(thetaTargetDeg: number, thetaOtherDeg: number, params: MarginLossParams) {
  const { scaleS, marginM, kind } = params;
  const cosThetaTarget = Math.cos(thetaTargetDeg * rad);
  const thetaTargetRad = Math.acos(cosThetaTarget);
  const marginModifiedCos = modifyCos(thetaTargetRad, kind, marginM);
  const targetLogit = scaleS * marginModifiedCos;
  const otherLogit = scaleS * Math.cos(thetaOtherDeg * rad);
  const delta = otherLogit - targetLogit;
  const crossEntropyLoss = Math.max(0, delta) + Math.log1p(Math.exp(-Math.abs(delta)));
  const softmaxProb = Math.exp(-crossEntropyLoss);
  return { cosThetaTarget, thetaTargetRad, marginModifiedCos, targetLogit, otherLogit, softmaxProb, crossEntropyLoss };
}

export type CircleZone = 'class1' | 'margin' | 'class2';
export function computeUnitCircleZones(phi1Deg: number, phi2Deg: number, params: MarginLossParams) {
  const classify = (angle: number): CircleZone => {
    const a = Math.acos(Math.cos((angle - phi1Deg) * rad));
    const b = Math.acos(Math.cos((angle - phi2Deg) * rad));
    // 以未加间隔时的胜者作为真类，检查施加惩罚后是否仍胜出。
    const score = modifyCos(Math.min(a, b), params.kind, params.marginM);
    if (score < Math.cos(Math.max(a, b)) - 1e-12) return 'margin';
    return a <= b ? 'class1' : 'class2';
  };
  const samples = Array.from({ length: 360 }, (_, angleDeg) => ({ angleDeg, zone: classify(angleDeg) }));
  // 用两条角平分线补采窄于 1° 的空带，在相邻异类采样点之间二分到亚角度精度。
  const middle = (((phi1Deg + phi2Deg) / 2) % 180 + 180) % 180;
  const angles = [...samples.map(p => p.angleDeg), middle, middle + 180, 360].sort((a, b) => a - b);
  const sectors: { zone: CircleZone; startDeg: number; endDeg: number }[] = [];
  let zone = samples[0].zone;
  let startDeg = 0;
  for (let i = 1; i < angles.length; i++) {
    let lo = angles[i - 1];
    let hi = angles[i];
    const next = classify(hi);
    if (next === zone) continue;
    for (let j = 0; j < 28; j++) {
      const mid = (lo + hi) / 2;
      if (classify(mid) === zone) lo = mid;
      else hi = mid;
    }
    sectors.push({ zone, startDeg, endDeg: hi });
    startDeg = hi;
    zone = next;
  }
  sectors.push({ zone, startDeg, endDeg: 360 });
  const totalMarginDeg = sectors.reduce((sum, part) =>
    sum + (part.zone === 'margin' ? part.endDeg - part.startDeg : 0), 0);
  return { samples, sectors, totalMarginDeg };
}

export function sampleLossCurves(params: MarginLossParams, otherAngleDeg = 90) {
  return (Object.keys(LOSS_NAMES) as MarginLossKind[]).map(kind => {
    const marginM = params.kind === kind ? params.marginM : MARGINS[kind];
    const points = Array.from({ length: 181 }, (_, thetaDeg) => {
      const result = evaluateArcFaceStepByStep(thetaDeg, otherAngleDeg, { ...params, kind, marginM });
      return { thetaDeg, ...result };
    });
    return { kind, marginM, points };
  });
}

export function simulateHypersphereTraining(
  kind: 'softmax' | 'arcface', marginM: number, scaleS: number, steps = 20, seed = 202606,
) {
  // 固定四个类别权重，仅沿圆的切线移动样本。两种损失使用相同的初始角度。
  const centers = [0, 90, 180, 270].map(deg => deg * rad);
  let state = seed >>> 0;
  let offsets = Array.from({ length: 40 }, () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return (state / 2 ** 32 - 0.5) * 98 * rad;
  });
  const margin = kind === 'softmax' ? 0 : marginM;
  return Array.from({ length: steps + 1 }, (_, iter) => {
    const points = offsets.map((offset, i) => {
      const classId = i % 4;
      const angle = centers[classId] + offset;
      return { classId, angle, x: Math.cos(angle), y: Math.sin(angle) };
    });
    let minGapDeg = 180;
    for (const a of points) {
      for (const b of points) {
        if (a.classId === b.classId) continue;
        minGapDeg = Math.min(minGapDeg, Math.acos(Math.cos(a.angle - b.angle)) / rad);
      }
    }
    const meanSpreadDeg = offsets.reduce((sum, d) => sum + Math.abs(d), 0) / offsets.length / rad;
    const angleVariance = centers.reduce((total, _, c) => {
      const group = offsets.filter((_, i) => i % 4 === c);
      const mean = group.reduce((s, v) => s + v, 0) / group.length;
      return total + group.reduce((s, v) => s + ((v - mean) / rad) ** 2, 0);
    }, 0) / offsets.length;
    offsets = points.map(({ angle, classId }, i) => {
      const offset = offsets[i];
      const target = Math.abs(offset) + margin;
      const logits = centers.map((center, j) => scaleS * Math.cos(j === classId ? target : angle - center));
      const peak = Math.max(...logits);
      const exp = logits.map(z => Math.exp(z - peak));
      const sum = exp.reduce((a, b) => a + b, 0);
      // ∂L/∂φ = Σ (p_j − 1[j=y]) · ∂z_j/∂φ。
      const gradient = centers.reduce((g, center, j) => {
        const slope = j === classId ? Math.sign(offset) * Math.sin(target) : Math.sin(angle - center);
        return g - scaleS * (exp[j] / sum - Number(j === classId)) * slope;
      }, 0);
      // 限制单步转角，避免大尺度下越过类中心来回振荡。
      const step = Math.min(Math.abs(offset), 0.09, Math.abs(gradient) * 0.025);
      return offset - Math.sign(gradient) * step;
    });
    return { iter, points, meanSpreadDeg, minGapDeg, angleVariance };
  });
}

export const LFW_BENCHMARK_TIMELINE = [
  { name: 'DeepFace', year: 2014, accuracy: 97.35 },
  { name: 'FaceNet', year: 2015, accuracy: 99.63 },
  { name: 'SphereFace', year: 2017, accuracy: 99.42 },
  { name: 'CosFace', year: 2018, accuracy: 99.73 },
  { name: 'ArcFace', year: 2019, accuracy: 99.83 },
];

export const FACE_LOSS_COMPARISON = [
  ['Softmax', '让真实类别的得分最高', '分类正确后仍可能贴近边界'],
  ['Center Loss', '额外惩罚特征与类中心的距离', '需要维护、更新类中心'],
  ['SphereFace', '乘性角度间隔 cos(m₁θ)', '余弦周期性导致训练不稳定'],
  ['CosFace', '加性余弦间隔 cos(θ) − m₃', '固定余弦差对应的角度差随位置变化'],
  ['ArcFace', '加性角度间隔 cos(θ + m₂)', '几何含义直接，间隔过大仍会增加优化难度'],
];
