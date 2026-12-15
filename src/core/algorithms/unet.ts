/** 四次池化、四次上采样。按单通道输入计数，每个卷积均含偏置。 */
export type UNetPaddingMode = 'same' | 'valid';

export interface UNetStageSpec {
  id: string;
  level: 1 | 2 | 3 | 4 | 5;
  branch: 'encoder' | 'bottleneck' | 'decoder';
  inSize: number;
  outSize: number;
  inC: number;
  skipC: number;
  outC: number;
  cropMargin: number;
  params: number;
}

function positiveIntegers(...values: number[]) {
  if (values.some(v => !Number.isSafeInteger(v) || v < 1)) throw new RangeError('尺寸和通道数必须为正整数');
}

const conv = (k: number, input: number, output: number) => (k * k * input + 1) * output;
const doubleConv = (input: number, output: number) => conv(3, input, output) + conv(3, output, output);

export function computeUNetProfile(mode: UNetPaddingMode, baseChannels = 64, numClasses = 2) {
  positiveIntegers(baseChannels, numClasses);
  const inputSize = mode === 'valid' ? 572 : 256;
  const shrink = mode === 'valid' ? 4 : 0;
  const encoder: UNetStageSpec[] = [];
  const decoder: UNetStageSpec[] = [];
  let size = inputSize;
  let channels = 1;
  for (const level of [1, 2, 3, 4] as const) {
    const outC = baseChannels * 2 ** (level - 1);
    const outSize = size - shrink;
    encoder.push({
      id: 'E' + level, level, branch: 'encoder', inSize: size, outSize,
      inC: channels, outC, skipC: 0, cropMargin: 0, params: doubleConv(channels, outC),
    });
    size = outSize / 2;
    channels = outC;
  }
  const bottleneck: UNetStageSpec = {
    id: 'B', level: 5, branch: 'bottleneck', inSize: size, outSize: size - shrink,
    inC: channels, outC: channels * 2, skipC: 0, cropMargin: 0, params: doubleConv(channels, channels * 2),
  };
  size = bottleneck.outSize;
  channels = bottleneck.outC;
  for (const skip of [...encoder].reverse()) {
    // 解码块输入是上一级输出。转置卷积翻倍后才与裁剪后的旁路拼接。
    const upSize = size * 2;
    const cropMargin = (skip.outSize - upSize) / 2;
    const outC = skip.outC;
    const params = conv(2, channels, outC) + doubleConv(outC + skip.outC, outC);
    size = upSize - shrink;
    decoder.push({
      id: 'D' + skip.level, level: skip.level, branch: 'decoder', inSize: upSize / 2,
      outSize: size, inC: channels, skipC: skip.outC, outC, cropMargin, params,
    });
    channels = outC;
  }
  const sum = (blocks: UNetStageSpec[]) => blocks.reduce((n, block) => n + block.params, 0);
  const encoderParams = sum(encoder);
  const bottleneckParams = bottleneck.params;
  const decoderParams = sum(decoder);
  const headParams = conv(1, channels, numClasses);
  const totalParams = encoderParams + bottleneckParams + decoderParams + headParams;
  return { mode, inputSize, outputSize: size, numClasses, encoder, bottleneck, decoder,
    stages: [...encoder, bottleneck, ...decoder], encoderParams, bottleneckParams, decoderParams, headParams, totalParams };
}

/** 比较融合处的特征维度。两条支路各有 C 个通道，单独列出投影与后续卷积的权重，不计偏置。 */
export function compareSkipFusion(spatialSize: number, channels: number, numClasses: number) {
  positiveIntegers(spatialSize, channels, numClasses);
  const merged = 2 * channels;
  function describe(outC: number, projectionParams: number, fusionParams: number) {
    return { channels: outC, elements: spatialSize ** 2 * outC, retainedRatio: outC / merged,
      projectionParams, fusionParams, params: projectionParams + fusionParams };
  }
  const add = describe(numClasses, merged * numClasses, 0);
  const concat = describe(merged, 0, 9 * merged * channels);
  return { spatialSize, channels, numClasses, add, concat, dimensionRatio: merged / numClasses };
}

export function evaluateSegmentationLosses(fgRatio: number, recall: number, fpRate: number, eps = 1e-6) {
  if (!(fgRatio >= 0.01 && fgRatio <= 0.5 && recall >= 0 && recall <= 1 &&
        fpRate >= 0 && fpRate <= 0.3 && eps >= 0 && Number.isFinite(eps))) {
    throw new RangeError('前景占比、召回率、误报率或平滑项超出范围');
  }
  const total = 10000;
  const foreground = Math.round(total * fgRatio);
  const tp = Math.round(foreground * recall);
  const fp = Math.round((total - foreground) * fpRate);
  const fn = foreground - tp;
  const tn = total - foreground - fp;
  const pixelAcc = (tp + tn) / total;
  const iou = tp / (tp + fp + fn + eps);
  const dice = 2 * tp / (2 * tp + fp + fn + eps);
  const diceLoss = 1 - dice;
  // 预测类别分到 0.9 的概率，另一类分到 0.1。
  const bceLoss = -((tp + tn) * Math.log(0.9) + (fp + fn) * Math.log(0.1)) / total;
  return { total, foreground, tp, fp, fn, tn, pixelAcc, iou, dice, diceLoss, bceLoss };
}
