export const YOLOV2_MULTI_SCALES = [320, 352, 384, 416, 448, 480, 512, 544, 576, 608] as const;
export type YoloV2InputSize = (typeof YOLOV2_MULTI_SCALES)[number];

export interface DarknetStageMetrics {
  id: string;
  name: string;
  layersSummary: string;
  stride: number;
  outH: number;
  outW: number;
  outC: number;
  params: number;
  macs: number;
  isPassthroughSource?: boolean;
}

// 每组记录池化前的卷积输出。相邻组之间有一次 2×2 最大池化。
const FEATURES = [
  [32], [64], [128, 64, 128], [256, 128, 256],
  [512, 256, 512, 256, 512], [1024, 512, 1024, 512, 1024],
];

export function computeDarknet19Profile(inputSize: YoloV2InputSize, numAnchors = 5, numClasses = 20) {
  const gridS = inputSize / 32;
  const outputChannels = numAnchors * (5 + numClasses);
  const candidateCount = gridS * gridS * numAnchors;
  let channels = 3;
  let plainChannels = 3;
  let plainParams = 0;
  // 仅计卷积核权重和乘加，忽略偏置、BN、激活与池化。
  const stages = FEATURES.map((widths, i): DarknetStageMetrics => {
    const stride = 2 ** i;
    const side = inputSize / stride;
    let params = 0;
    const layers = widths.map((out, index) => {
      const kernel = index % 2 ? 1 : 3;
      params += kernel ** 2 * channels * out;
      channels = out;
      // 对照组用同深度的全宽 3×3 卷积替代所有瓶颈。
      plainParams += 9 * plainChannels * widths[0];
      plainChannels = widths[0];
      return `${kernel}×${kernel}×${out}`;
    });
    return {
      id: `stage-${i + 1}`, name: `阶段 ${i + 1}`, layersSummary: layers.join(' / '),
      stride, outH: side, outW: side, outC: channels, params, macs: params * side ** 2,
      isPassthroughSource: stride === 16,
    };
  });
  // 原分类网络第 19 层接全局平均池化。检测时移除该层，另接检测头。
  const classifier = { params: channels * 1000, macs: channels * 1000 * gridS ** 2 };
  const featureParams = stages.reduce((sum, s) => sum + s.params, 0);
  const featureMacs = stages.reduce((sum, s) => sum + s.macs, 0);
  const reduction = 512 * 64;
  const head = 2 * 9 * 1024 ** 2 + 9 * 1280 * 1024 + 1024 * outputChannels;
  return {
    stages, classifier, gridS, outputChannels, candidateCount,
    totalParams: featureParams + classifier.params, totalMacs: featureMacs + classifier.macs,
    paramsWithoutBottlenecks: plainParams + classifier.params,
    detectorParams: featureParams + reduction + head,
    detectorMacs: featureMacs + reduction * (2 * gridS) ** 2 + head * gridS ** 2,
  };
}

export interface PassthroughCellMapping {
  srcX: number;
  srcY: number;
  dstX: number;
  dstY: number;
  subChannelSlot: 0 | 1 | 2 | 3;
}

export function mapPassthroughCoord(srcX: number, srcY: number): PassthroughCellMapping {
  const subChannelSlot = (srcY % 2) * 2 + (srcX % 2);
  return {
    srcX, srcY, dstX: Math.floor(srcX / 2), dstY: Math.floor(srcY / 2),
    subChannelSlot: subChannelSlot as PassthroughCellMapping['subChannelSlot'],
  };
}

export interface BoxWH {
  w: number;
  h: number;
  categoryTag: 'small' | 'tall' | 'wide' | 'large';
}

type Size = Pick<BoxWH, 'w' | 'h'>;
export type AnchorDistanceMetric = 'iou' | 'euclidean';

export interface AnchorKMeansStep {
  iter: number;
  centroids: Size[];
  assignments: number[];
  avgIoU: number;
  meanDistance: number;
}

export function computeOriginAlignedIoU(a: Size, b: Size): number {
  const intersection = Math.min(a.w, b.w) * Math.min(a.h, b.h);
  const union = a.w * a.h + b.w * b.h - intersection;
  return union > 0 ? intersection / union : 0;
}

function mulberry32(seed: number) {
  return () => {
    let t = seed += 0x6D2B79F5;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function generateBenchmarkBoxes(count = 160, seed = 202605): BoxWH[] {
  const random = mulberry32(seed);
  // 小框有两档尺寸，便于观察相近的绝对误差对不同尺寸框的影响。
  const shapes: BoxWH[] = [
    { w: 0.045, h: 0.055, categoryTag: 'small' },
    { w: 0.125, h: 0.40, categoryTag: 'tall' },
    { w: 0.39, h: 0.155, categoryTag: 'wide' },
    { w: 0.60, h: 0.62, categoryTag: 'large' },
    { w: 0.11, h: 0.12, categoryTag: 'small' },
  ];
  const jitter = () => 0.76 + 0.48 * random();
  return Array.from({ length: count }, (_, i) => {
    const { w, h, categoryTag } = shapes[i % shapes.length];
    return { w: w * jitter(), h: h * jitter(), categoryTag };
  });
}

export function runAnchorKMeans(boxes: BoxWH[], k: number, metric: AnchorDistanceMetric, maxIter = 15, seed = 42) {
  if (!Number.isInteger(k) || k < 1 || k > boxes.length || !Number.isInteger(maxIter) || maxIter < 1) {
    throw new RangeError('聚类数须在 1 和样本数之间，迭代次数须为正整数');
  }
  const distance = (a: Size, b: Size) => metric === 'iou'
    ? 1 - computeOriginAlignedIoU(a, b)
    : Math.hypot(a.w - b.w, a.h - b.h);
  // 随机选首个样本，再逐次取离现有中心最远的样本。
  const first = boxes[Math.floor(mulberry32(seed)() * boxes.length)];
  let centers: Size[] = [{ w: first.w, h: first.h }];
  const nearest = boxes.map(() => Infinity);
  while (centers.length < k) {
    const last = centers[centers.length - 1];
    let farthest = 0;
    boxes.forEach((box, i) => {
      nearest[i] = Math.min(nearest[i], distance(box, last));
      if (nearest[i] > nearest[farthest]) farthest = i;
    });
    const { w, h } = boxes[farthest];
    centers.push({ w, h });
  }

  const steps: AnchorKMeansStep[] = [];
  // 第 0 帧展示初始中心，后续每帧展示更新后的中心及其最近邻分配。
  for (let iter = 0; iter <= maxIter; iter++) {
    const sums = centers.map(() => ({ w: 0, h: 0, n: 0 }));
    const assignments = boxes.map(box => {
      let best = 0;
      let min = Infinity;
      centers.forEach((center, index) => {
        const d = distance(box, center);
        if (d < min) { best = index; min = d; }
      });
      sums[best].w += box.w;
      sums[best].h += box.h;
      sums[best].n++;
      return best;
    });
    const avgIoU = boxes.reduce((sum, b, i) => sum + computeOriginAlignedIoU(b, centers[assignments[i]]), 0) / boxes.length;
    const meanDistance = boxes.reduce((sum, b, i) => sum + distance(b, centers[assignments[i]]), 0) / boxes.length;
    const previous = steps.at(-1);
    steps.push({ iter, centroids: centers, assignments, avgIoU, meanDistance });
    if (iter === maxIter || (previous && assignments.every((a, i) => previous.assignments[i] === a))) break;
    centers = sums.map(({ w, h, n }, i) => n ? { w: w / n, h: h / n } : centers[i]);
  }
  // 保留回放时的簇编号，最终导出时同步重排中心与样本索引。
  const final = steps[steps.length - 1];
  const centroids = [...centers].sort((a, b) => a.w * a.h - b.w * b.h);
  const rank = centers.map(c => centroids.indexOf(c));
  return { ...final, centroids, assignments: final.assignments.map(i => rank[i]), steps };
}

export function computeAnchorElbowCurve(boxes: BoxWH[], maxK = 12, metric: AnchorDistanceMetric = 'iou') {
  return Array.from({ length: Math.min(maxK, boxes.length) }, (_, index) => {
    const k = index + 1;
    return { k, avgIoU: runAnchorKMeans(boxes, k, metric).avgIoU };
  });
}

export interface YoloV2DecodeInput {
  cx: number;
  cy: number;
  pw: number;
  ph: number;
  tx: number;
  ty: number;
  tw: number;
  th: number;
  to: number;
  gridS: number;
}

export interface YoloV2DecodeResult {
  sigmaTx: number;
  sigmaTy: number;
  bx: number;
  by: number;
  bw: number;
  bh: number;
  confidence: number;
  unboundedBx: number;
  unboundedBy: number;
  unboundedEscaped: boolean;
}

export function decodeYoloV2Box(input: YoloV2DecodeInput): YoloV2DecodeResult {
  const { cx, cy, tx, ty, pw, ph, tw, th, to } = input;
  const sigmoid = (t: number) => 1 / (1 + Math.exp(-t));
  const sigmaTx = sigmoid(tx);
  const sigmaTy = sigmoid(ty);
  const unboundedBx = cx + tx * pw;
  const unboundedBy = cy + ty * ph;
  return {
    sigmaTx, sigmaTy, bx: cx + sigmaTx, by: cy + sigmaTy,
    bw: pw * Math.exp(tw), bh: ph * Math.exp(th), confidence: sigmoid(to),
    unboundedBx, unboundedBy,
    unboundedEscaped: unboundedBx < cx || unboundedBx >= cx + 1 || unboundedBy < cy || unboundedBy >= cy + 1,
  };
}

export const YOLOV2_ABLATION_PATH = [
  { label: '基线', name: 'YOLOv1 基线', map: 63.4, detail: '448×448 输入，经全连接层预测 7×7 网格。每格 2 个框，没有 BN 和 Anchor。' },
  { label: 'BN', name: 'Batch Normalization', map: 65.8, detail: '去掉 Dropout，在特征卷积后加入批归一化，稳定各层输入分布，训练更容易收敛。' },
  { label: '分类', name: '高分辨率分类器 (448)', map: 69.5, detail: '分类预训练从 224×224 切到 448×448，再微调 10 个 epoch，让网络先适应高分辨率再学习检测。' },
  { label: '锚框', name: '全卷积 + Anchor Boxes', map: 69.2, detail: '去掉全连接层，每格可回归多种框形。mAP 略降，但 Recall 从 81% 升到 88%，更多真实目标进入候选集。' },
  { label: '骨干', name: 'Darknet-19 新骨干', map: 69.6, detail: '用 1×1 压缩通道，再用 3×3 提取空间特征。精度小幅上升，计算量大幅下降。' },
  { label: '定位', name: '维度聚类 + Sigmoid 定位', map: 74.4, detail: '聚类得到更合适的初始宽高，Sigmoid 把中心限制在责任格内。两项合计带来最大的单步增益。' },
  { label: '重排', name: 'Passthrough 细粒度融合', map: 75.4, detail: '把浅层 2×2 邻域重排到通道维，再拼接到深层特征，保留小目标的位置细节。' },
  { label: '多尺度', name: '多尺度训练 (320–608)', map: 76.8, detail: '每 10 个批次从 32 的倍数中重选输入尺寸，同一组卷积权重就能适应不同的速度和精度需求。' },
  { label: '检测', name: '高分辨率检测器 (544)', map: 78.6, detail: '以 544×544 检测，得到 17×17 网格。更多像素保留了目标细节，代价是更高的乘加量。' },
].map((item, i, path) => ({ ...item, delta: i ? Number((item.map - path[i - 1].map).toFixed(1)) : 0 }));

export const YOLO_GENERATION_MATRIX = [
  { name: 'YOLOv1', input: 448, backbone: '24 卷积 + 2 FC', scales: '7×7', anchors: '无，每格 2 框', candidates: 98, location: '格内相对偏移', small: '同格目标易漏检' },
  { name: 'YOLOv2', input: 416, backbone: 'Darknet-19', scales: '13×13', anchors: 'IoU 聚类 5 框', candidates: 845, location: 'Sigmoid + 指数缩放', small: '浅层融合，单尺度受限' },
  { name: 'YOLOv3', input: 416, backbone: 'Darknet-53', scales: '13²、26²、52²', anchors: 'IoU 聚类 9 框，每层 3 个', candidates: 10647, location: '各尺度独立解码中心与宽高', small: '三尺度 FPN，细网格补强' },
] as const;
