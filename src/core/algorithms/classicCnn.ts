/** 以单张图片为单位。参数包含偏置，乘加次数忽略偏置、池化和激活。 */
export interface ConvLayerSpec {
  id: string;
  name: string;
  kind: 'conv' | 'pool' | 'fc' | 'gap';
  inH: number;
  inW: number;
  inC: number;
  outC: number;
  kernel: number;
  stride: number;
  padding: number;
  activation?: 'ReLU' | 'Tanh' | 'Softmax' | 'None';
  hasBias?: boolean;
}

export interface ComputedLayerMetrics extends ConvLayerSpec {
  outH: number;
  outW: number;
  params: number;
  macs: number;
  receptiveField: number;
  jump: number;
  paramSharePct: number;
  macSharePct: number;
}

function checkDimensions(...sizes: number[]) {
  if (sizes.some(x => !Number.isSafeInteger(x) || x <= 0)) throw new RangeError('尺寸必须为正整数');
}

const weights = (kernel: number, inC: number, outC: number) => kernel ** 2 * inC * outC;
const dense = (inputs: number, outputs: number) => (inputs + 1) * outputs;

export function computeLayerMetrics(spec: ConvLayerSpec, previous?: Pick<ComputedLayerMetrics, 'jump' | 'receptiveField'>): ComputedLayerMetrics {
  const { kind, inH, inW, inC, outC, kernel, stride, padding, hasBias = true } = spec;
  const spatial = kind === 'conv' || kind === 'pool';
  checkDimensions(inH, inW, inC, outC, stride, spatial ? kernel : 1);
  if (!Number.isInteger(padding) || padding < 0) throw new RangeError('填充必须为非负整数');
  const size = (n: number) => Math.floor((n + 2 * padding - kernel) / stride) + 1;
  const outH = spatial ? size(inH) : 1;
  const outW = spatial ? size(inW) : 1;
  checkDimensions(outH, outW);
  const count = kind === 'conv' ? weights(kernel, inC, outC) : kind === 'fc' ? inH * inW * inC * outC : 0;
  const params = count && hasBias ? count + outC : count;
  const macs = outH * outW * count;
  // 全连接和全局池化覆盖整张特征图。非方形输入取长边的理论感受野。
  const span = spatial ? kernel : Math.max(inH, inW);
  const prevJump = previous?.jump ?? 1;
  const receptiveField = (previous?.receptiveField ?? 1) + (span - 1) * prevJump;
  const jump = prevJump * stride;
  return { ...spec, outH, outW, params, macs, receptiveField, jump, paramSharePct: 0, macSharePct: 0 };
}

function network(inputSize: number, channels: number) {
  const layers: ComputedLayerMetrics[] = [];
  function append(kind: ConvLayerSpec['kind'], name: string, channelsOut: number, kernel: number, stride = 1, padding = 0) {
    const prev = layers.at(-1);
    const inC = prev?.outC ?? channels;
    const layer = computeLayerMetrics({
      id: name.toLowerCase(), name, kind, kernel, stride, padding,
      inH: prev?.outH ?? inputSize, inW: prev?.outW ?? inputSize, inC,
      outC: kind === 'pool' ? inC : channelsOut,
      activation: kind === 'pool' ? 'None' : channelsOut === 1000 ? 'Softmax' : 'ReLU',
    }, prev);
    layers.push(layer);
    return layer;
  }
  function profile() {
    const totalParams = layers.reduce((sum, l) => sum + l.params, 0);
    const totalMacs = layers.reduce((sum, l) => sum + l.macs, 0);
    const fcParams = layers.reduce((sum, l) => sum + (l.kind === 'fc' ? l.params : 0), 0);
    for (const l of layers) {
      l.paramSharePct = l.params / totalParams * 100;
      l.macSharePct = l.macs / totalMacs * 100;
    }
    const fcSharePct = fcParams / totalParams * 100;
    return { layers, totalParams, totalMacs, fcParams, fcSharePct, convParams: totalParams - fcParams, convSharePct: 100 - fcSharePct };
  }
  return { append, profile };
}

// 与手写实验一致的全连接通道版本，首层补零，第二层不补零。
function leNetReference() {
  const { append, profile } = network(28, 1);
  append('conv', 'C1', 6, 5, 1, 2);
  append('pool', 'S2', 0, 2, 2);
  append('conv', 'C3', 16, 5);
  append('pool', 'S4', 0, 2, 2);
  append('fc', 'C5', 120, 0);
  append('fc', 'F6', 84, 0);
  append('fc', '输出', 10, 0);
  const { totalParams, totalMacs } = profile();
  return { totalParams, totalMacs };
}

export function computeAlexNetProfile(inputSize: 224 | 227 = 224) {
  const { append, profile } = network(inputSize, 3);
  append('conv', 'Conv1', 96, 11, 4, inputSize === 224 ? 2 : 0);
  append('pool', 'Pool1', 0, 3, 2);
  append('conv', 'Conv2', 256, 5, 1, 2);
  append('pool', 'Pool2', 0, 3, 2);
  append('conv', 'Conv3', 384, 3, 1, 1);
  append('conv', 'Conv4', 384, 3, 1, 1);
  append('conv', 'Conv5', 256, 3, 1, 1);
  append('pool', 'Pool5', 0, 3, 2);
  const fc6 = append('fc', 'FC6', 4096, 0);
  append('fc', 'FC7', 4096, 0);
  append('fc', 'FC8', 1000, 0);
  const result = profile();
  const lenet = leNetReference();
  return { ...result, inputSize, fc6, lenet, paramRatio: result.totalParams / lenet.totalParams, macRatio: result.totalMacs / lenet.totalMacs };
}

function activationAt(z: number, depth: number) {
  const sigmoid = 1 / (1 + Math.exp(-z));
  const tanh = Math.tanh(z);
  const relu = Math.max(0, z);
  const derivative = [z > 0 ? 1 : 0, sigmoid * (1 - sigmoid), 1 - tanh ** 2];
  const gradient = derivative.map(d => d ** depth);
  return { z, values: [relu, sigmoid, tanh], derivative, gradient };
}

/** 仅考察激活项，各层取同一个测试点，忽略权重矩阵。 */
export function simulateActivationSaturation(zMin: number, zMax: number, steps: number, depth: number, z0 = 1) {
  checkDimensions(steps);
  if (steps < 2 || zMax <= zMin || ![zMin, zMax, z0, depth].every(Number.isFinite)) throw new RangeError('采样范围或步数无效');
  const levels = Math.max(2, Math.min(16, Math.round(depth)));
  const samples = Array.from({ length: steps }, (_, i) => activationAt(zMin + (zMax - zMin) * i / (steps - 1), levels));
  const point = activationAt(z0, levels);
  const decay = Array.from({ length: levels }, (_, i) => point.derivative.map(d => d ** (i + 1)));
  return { names: ['ReLU', 'Sigmoid', 'Tanh'], samples, point, decay, depth: levels };
}

function mulberry32(seed: number) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), state | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function simulateDropoutGrid(rows: number, cols: number, dropRate: number, seed: number, isTraining: boolean) {
  checkDimensions(rows, cols);
  if (![dropRate, seed].every(Number.isFinite)) throw new RangeError('丢弃率或种子无效');
  const p = Math.min(0.99, Math.max(0, dropRate));
  const random = mulberry32(seed);
  const cells = Array.from({ length: rows * cols }, () => {
    const activation = 0.2 + 0.8 * random();
    const mask = random() < p ? 0 : 1;
    const train = mask * activation / (1 - p);
    const output = isTraining ? train : activation;
    return { activation, mask: isTraining ? mask : 1, train, output };
  });
  const trainMean = cells.reduce((s, c) => s + c.train, 0) / cells.length;
  const evalMean = cells.reduce((s, c) => s + c.activation, 0) / cells.length;
  const retained = cells.filter(c => c.mask).length;
  return { cells, retained, trainMean, evalMean, p, scale: isTraining ? 1 / (1 - p) : 1 };
}

export type StackCount = 1 | 2 | 3 | 4;
export function compareVggKernelStack(stackCount: StackCount, channels: number, spatialSize: number) {
  checkDimensions(stackCount, channels, spatialSize);
  const equivKernel = 2 * stackCount + 1;
  const stackParams = stackCount * 9 * channels ** 2;
  const singleParams = equivKernel ** 2 * channels ** 2;
  const paramReductionPct = (1 - stackParams / singleParams) * 100;
  const ranges = Array.from({ length: stackCount }, (_, i) => {
    const radius = i + 1;
    return { start: 4 - radius, end: 4 + radius, side: 2 * radius + 1 };
  });
  return {
    equivKernel, ranges, paramReductionPct, stackParams, singleParams,
    stackMacs: spatialSize ** 2 * stackParams, singleMacs: spatialSize ** 2 * singleParams,
    stackNonlinearities: stackCount, singleNonlinearities: 1,
  };
}

const VGG_BLOCKS = {
  vgg11: [1, 1, 2, 2, 2], vgg13: [2, 2, 2, 2, 2],
  vgg16: [2, 2, 3, 3, 3], vgg19: [2, 2, 4, 4, 4],
};
export type VggVariant = keyof typeof VGG_BLOCKS;

export function computeVggFamilyProfile(variant: VggVariant) {
  const { append, profile } = network(224, 3);
  const blocks = VGG_BLOCKS[variant].map((depth, i) => {
    const channels = [64, 128, 256, 512, 512][i];
    let params = 0;
    for (let j = 1; j <= depth; j++) {
      params += append('conv', 'Conv' + (i + 1) + '_' + j, channels, 3, 1, 1).params;
    }
    const pool = append('pool', 'Pool' + (i + 1), 0, 2, 2);
    return { name: 'B' + (i + 1), depth, params, outH: pool.outH, outW: pool.outW, outC: channels };
  });
  const head = [4096, 4096, 1000].map((out, i) => append('fc', 'FC' + (i + 6), out, 0));
  const result = profile();
  const distribution = [...blocks, ...head].map(l => ({ ...l, share: l.params / result.totalParams * 100 }));
  return { ...result, blocks, head, distribution, variant };
}

export interface InceptionConfig {
  spatialH: number;
  spatialW: number;
  inC: number;
  b1Out: number;
  b3Reduce: number;
  b3Out: number;
  b5Reduce: number;
  b5Out: number;
  poolProj: number;
}
export const INCEPTION_3A: Readonly<InceptionConfig> = {
  spatialH: 28, spatialW: 28, inC: 192, b1Out: 64, b3Reduce: 96, b3Out: 128, b5Reduce: 16, b5Out: 32, poolProj: 32,
};

export function computeInceptionComparison(config: InceptionConfig = INCEPTION_3A) {
  checkDimensions(...Object.values(config));
  const { spatialH, spatialW, inC, b1Out, b3Reduce, b3Out, b5Reduce, b5Out, poolProj } = config;
  const area = spatialH * spatialW;
  function branch(name: string, kernel: number, outChannels: number, reduce = 0) {
    const projection = inC * reduce;
    const conv = weights(kernel, reduce || inC, outChannels);
    const params = projection + conv + reduce + outChannels;
    const macs = area * (projection + conv);
    return { name, kernel, reduce, outChannels, params, macs };
  }
  function module(reduced: boolean) {
    const pool = { name: 'MaxPool', kernel: 3, reduce: 0, outChannels: reduced ? poolProj : inC,
      params: reduced ? (inC + 1) * poolProj : 0, macs: reduced ? area * inC * poolProj : 0 };
    const branches = [
      branch('1×1', 1, b1Out),
      branch('3×3', 3, b3Out, reduced ? b3Reduce : 0),
      branch('5×5', 5, b5Out, reduced ? b5Reduce : 0),
      pool,
    ];
    const totalOutC = branches.reduce((s, b) => s + b.outChannels, 0);
    const totalParams = branches.reduce((s, b) => s + b.params, 0);
    const totalMacs = branches.reduce((s, b) => s + b.macs, 0);
    return { branches, totalOutC, totalParams, totalMacs, flops: 2 * totalMacs };
  }
  const naive = module(false);
  const bottleneck = module(true);
  const macReductionPct = (1 - bottleneck.totalMacs / naive.totalMacs) * 100;
  const branchSavings = naive.branches.map((b, i) =>
    b.macs === 0 ? null : (1 - bottleneck.branches[i].macs / b.macs) * 100);
  return { naive, bottleneck, macReductionPct, branchSavings, paramReductionPct: (1 - bottleneck.totalParams / naive.totalParams) * 100 };
}

export function compareGapVsFc(spatialH = 7, spatialW = 7, inC = 1024, numClasses = 1000) {
  checkDimensions(spatialH, spatialW, inC, numClasses);
  const flattened = spatialH * spatialW * inC;
  const gapParams = dense(inC, numClasses);
  const fcParams = dense(flattened, 4096) + dense(4096, 4096) + dense(4096, numClasses);
  return { flattened, gapParams, fcParams, compressionRatio: fcParams / gapParams };
}

// 原版主干从 3a 到 5b，按 5×5 真卷积计算，不计两条训练辅助分类器。
function googLeNetParams() {
  let params = (7 * 7 * 3 + 1) * 64 + dense(64, 64) + (9 * 64 + 1) * 192;
  let inC = 192;
  for (const [b1Out, b3Reduce, b3Out, b5Reduce, b5Out, poolProj] of [
    [64, 96, 128, 16, 32, 32], [128, 128, 192, 32, 96, 64],
    [192, 96, 208, 16, 48, 64], [160, 112, 224, 24, 64, 64], [128, 128, 256, 24, 64, 64],
    [112, 144, 288, 32, 64, 64], [256, 160, 320, 32, 128, 128],
    [256, 160, 320, 32, 128, 128], [384, 192, 384, 48, 128, 128],
  ]) {
    const { bottleneck } = computeInceptionComparison({ ...INCEPTION_3A, inC, b1Out, b3Reduce, b3Out, b5Reduce, b5Out, poolProj });
    params += bottleneck.totalParams;
    inC = bottleneck.totalOutC;
  }
  return params + dense(inC, 1000);
}

function resNet18Params() {
  // 无偏置卷积，每个输出通道含两个可训练的批归一化参数。
  const conv = (k: number, a: number, b: number) => weights(k, a, b) + 2 * b;
  let params = conv(7, 3, 64);
  let inC = 64;
  for (const out of [64, 128, 256, 512]) {
    if (inC !== out) params += conv(1, inC, out);
    params += conv(3, inC, out) + 3 * conv(3, out, out);
    inC = out;
  }
  return params + dense(inC, 1000);
}

export const CLASSIC_CNN_BENCHMARK = [
  { year: 1998, name: 'LeNet-5', depth: 5, params: leNetReference().totalParams, head: '3 FC', innovation: '卷积与池化提取笔画', entry: 'lenet-studio' },
  { year: 2012, name: 'AlexNet', depth: 8, params: computeAlexNetProfile().totalParams, head: '3 FC', innovation: 'ReLU 加速训练，Dropout 抑制过拟合', entry: 'alexnet-cnn' },
  { year: 2014, name: 'VGG-16', depth: 16, params: computeVggFamilyProfile('vgg16').totalParams, head: '3 FC', innovation: '堆叠小卷积核，增加非线性', entry: 'vgg-stack' },
  { year: 2014, name: 'GoogLeNet', depth: 22, params: googLeNetParams(), head: 'GAP + FC', innovation: '并行捕获多尺度特征，压缩通道', entry: 'googlenet-inception' },
  { year: 2015, name: 'ResNet-18', depth: 18, params: resNet18Params(), head: 'GAP + FC', innovation: '残差连接改善深层梯度传播', entry: 'resnet-cifar' },
] as const;
