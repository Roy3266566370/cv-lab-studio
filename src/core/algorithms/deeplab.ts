/** 仅使用离散坐标和数值运算，网格坐标从左上角的 (0, 0) 开始。 */
function checkSizes(...sizes: number[]) {
  if (sizes.some(v => !Number.isSafeInteger(v) || v < 1)) throw new RangeError('尺寸、通道和膨胀率必须为正整数');
}

function fieldSize(kernelSize: number, rate: number) {
  return kernelSize + (kernelSize - 1) * (rate - 1);
}

export function computeDilatedKernelGrid(kernelSize: 3 | 5, rate: number, gridSize = 17) {
  checkSizes(rate, gridSize);
  const center = Math.floor(gridSize / 2);
  const effectiveKernel = fieldSize(kernelSize, rate);
  const radius = (effectiveKernel - 1) / 2;
  const points: { x: number; y: number }[] = [];
  for (let y = center - radius; y <= center + radius; y += rate) {
    for (let x = center - radius; x <= center + radius; x += rate) {
      if (x >= 0 && y >= 0 && x < gridSize && y < gridSize) points.push({ x, y });
    }
  }
  return { gridSize, center, effectiveKernel, params: kernelSize * kernelSize, points };
}

export type DilationRates = [number, number] | [number, number, number];

export function computeCascadedDilationCoverage(rates: DilationRates, gridSize = 19) {
  checkSizes(gridSize, ...rates);
  const radius = rates.reduce((sum, r) => sum + r, 0);
  const effectiveKernel = 2 * radius + 1;
  if (gridSize < effectiveKernel) throw new RangeError('网格需容纳完整级联感受野');
  const center = Math.floor(gridSize / 2);
  const emptyGrid = () => Array.from({ length: gridSize }, () => Array<number>(gridSize).fill(0));
  let hitCounts = emptyGrid();
  hitCounts[center][center] = 1;
  for (const rate of rates) {
    const next = emptyGrid();
    hitCounts.forEach((row, y) => row.forEach((hits, x) => {
      if (!hits) return;
      for (const dy of [-rate, 0, rate]) {
        for (const dx of [-rate, 0, rate]) next[y + dy][x + dx] += hits;
      }
    }));
    hitCounts = next;
  }
  const covered = hitCounts.flat().filter(n => n > 0).length;
  const area = effectiveKernel ** 2;
  return { gridSize, center, effectiveKernel, hitCounts, covered, area,
    coverage: covered / area, deadZones: area - covered };
}

/** 一维双类全连接 CRF。锁定一元势，以双边核加权的邻域期望更新后验对数几率。 */
export function simulateCrfBoundaryRefinement(edgeSharpness: number, spatialSigma: number, colorSigma: number) {
  if ([edgeSharpness, spatialSigma, colorSigma].some(v => !Number.isFinite(v) || v <= 0)) {
    throw new RangeError('边缘陡度与高斯核尺度必须为正');
  }
  const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));
  const x = Array.from({ length: 48 }, (_, i) => i - 23.5);
  const intensity = x.map(d => 0.1 + 0.8 * sigmoid(d * edgeSharpness));
  const cnn = x.map(d => sigmoid((0.8 - d) / 3.2));
  const unary = cnn.map(p => -Math.log(p));
  const background = cnn.map(p => -Math.log(1 - p));
  const weights = x.map((xi, i) => {
    const row = x.map((xj, j) => {
      if (i === j) return 0;
      const distance = (xi - xj) / spatialSigma;
      const contrast = (intensity[i] - intensity[j]) / colorSigma;
      return Math.exp(-0.5 * (distance ** 2 + contrast ** 2));
    });
    const sum = row.reduce((a, b) => a + b, 0);
    return row.map(w => w / (sum || 1));
  });
  let crf = cnn;
  const iterations = 5;
  for (let step = 0; step < iterations; step++) {
    crf = weights.map((row, i) => {
      const message = row.reduce((sum, w, j) => sum + w * (2 * crf[j] - 1), 0);
      return sigmoid(background[i] - unary[i] + 3 * message);
    });
  }
  const sharpness = (p: number[]) => p[23] - p[24];
  return { x, intensity, cnn, unary, crf, iterations, before: sharpness(cnn), after: sharpness(crf),
    improvement: sharpness(crf) - sharpness(cnn) };
}

export type AsppVariant = 'v2-s' | 'v2-l' | 'v3';

export function computeAsppProfile(variant: AsppVariant, inC = 2048, outC = 256, featureSize = 33) {
  checkSizes(inC, outC, featureSize);
  const hasBN = variant === 'v3';
  const rates = { 'v2-s': [2, 4, 8, 12], 'v2-l': [6, 12, 18, 24], v3: [6, 12, 18] }[variant];
  function branch(kind: 'atrous' | 'pointwise' | 'gap', rate = 1) {
    const kernel = kind === 'atrous' ? 3 : 1;
    const effectiveKernel = kind === 'gap' ? featureSize : fieldSize(kernel, rate);
    const label = kind === 'gap' ? 'Image Pooling' : kernel === 1 ? '1×1' : '3×3 · r=' + rate;
    // 均匀遍历所有输出位置，左右各有 max(0, S−r) 次采样落在图内，二维可分解。
    const usable = featureSize + 2 * Math.max(0, featureSize - rate);
    const validWeightRatio = kernel === 1 ? 1 : (usable / (3 * featureSize)) ** 2;
    const centerWeights = kernel === 1 ? 1 : computeDilatedKernelGrid(3, rate, featureSize).points.length;
    const degenerationRisk = kernel === 3 && effectiveKernel >= featureSize;
    const params = kernel ** 2 * inC * outC + (hasBN ? 2 * outC : 0);
    return { kind, label, rate, kernel, effectiveKernel, params, validWeightRatio, centerWeights, degenerationRisk };
  }
  const branches = rates.map(rate => branch('atrous', rate));
  if (hasBN) {
    branches.unshift(branch('pointwise'));
    branches.push(branch('gap'));
  }
  const totalParams = branches.reduce((sum, b) => sum + b.params, 0);
  return { variant, inC, outC, featureSize, rates, hasBN, totalParams, concatChannels: branches.length * outC,
    branches: branches.map(b => ({ ...b, paramShare: b.params / totalParams })) };
}

export function compareDepthwiseSeparable(inC: number, outC: number, kernel = 3, spatialSize = 32) {
  checkSizes(inC, outC, kernel, spatialSize);
  const standardParams = kernel ** 2 * inC * outC;
  const depthwiseParams = kernel ** 2 * inC;
  const pointwiseParams = inC * outC;
  const separableParams = depthwiseParams + pointwiseParams;
  const ratio = separableParams / standardParams;
  return { standardParams, depthwiseParams, pointwiseParams, separableParams, ratio, savings: 1 - ratio,
    standardMacs: standardParams * spatialSize ** 2, separableMacs: separableParams * spatialSize ** 2 };
}

/** 课件 P53 指标与 P63 结构沿革。v3+ 没有给出同表可比的成绩。 */
export const DEEPLAB_EVOLUTION_SPECS = [
  { version: 'v1', publication: '2015 ICLR', backbone: 'VGG-16', dilation: '单一 rate',
    aspp: '无', gap: false, bn: false, crf: true, outputStride: '8', miou: 71.6 },
  { version: 'v2', publication: '2017 TPAMI', backbone: 'ResNet-101', dilation: '单一 rate',
    aspp: '4 分支', gap: false, bn: false, crf: true, outputStride: '8', miou: 79.7 },
  { version: 'v3', publication: '2017 arXiv', backbone: 'ResNet-101', dilation: '多 rate 串联',
    aspp: '增强 5 分支', gap: true, bn: true, crf: false, outputStride: '4（也可用 8）', miou: 86.9 },
  { version: 'v3+', publication: '2018 ECCV', backbone: 'Xception / MobileNet', dilation: '深度可分离空洞卷积',
    aspp: 'ASPP + 编解码器', gap: true, bn: true, crf: false, outputStride: '解码至 4', miou: null },
] as const;
