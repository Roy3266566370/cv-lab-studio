export function countBitTransitions(code: number): number {
  let count = 0;
  for (let i = 0; i < 8; i++) {
    count += ((code >> i) ^ (code >> ((i + 1) % 8))) & 1;
  }
  return count;
}

export function buildUniformLbpLut(): Uint8Array {
  const lut = new Uint8Array(256);
  let next = 0;
  for (let code = 0; code < 256; code++) {
    lut[code] = countBitTransitions(code) <= 2 ? next++ : 58;
  }
  return lut;
}

const lut = buildUniformLbpLut();

export function grayHistogram(gray: Uint8ClampedArray): Uint32Array {
  const hist = new Uint32Array(256);
  for (const value of gray) hist[value]++;
  return hist;
}

export function equalizeGrayscaleHistogram(gray: Uint8ClampedArray): Uint8ClampedArray {
  const cdf = grayHistogram(gray);
  const first = cdf.find(n => n > 0) ?? 0;
  if (first === gray.length) return gray.slice();
  for (let i = 1; i < 256; i++) cdf[i] += cdf[i - 1];
  return gray.map(v => Math.round(255 * (cdf[v] - first) / (gray.length - first)));
}

// 左上角为最高位，顺时针到左侧。图边复制最近像素，图和探针共用同一路径。
const ring = [0, 1, 2, 5, 8, 7, 6, 3];
function neighborhood(gray: Uint8ClampedArray, width: number, height: number, x: number, y: number, window: Uint8Array) {
  for (let i = 0; i < 9; i++) {
    const col = Math.min(width - 1, Math.max(0, x + i % 3 - 1));
    const row = Math.min(height - 1, Math.max(0, y + Math.floor(i / 3) - 1));
    window[i] = gray[row * width + col];
  }
  let code = 0;
  for (const i of ring) {
    code = (code << 1) | Number(window[i] >= window[4]);
  }
  return code;
}

export function inspectLbpPixel(gray: Uint8ClampedArray, width: number, height: number, x: number, y: number) {
  const window = new Uint8Array(9);
  const code = neighborhood(gray, width, height, x, y, window);
  const matrix = [0, 3, 6].map(i => Array.from(window.subarray(i, i + 3)));
  const bits = ring.map(i => Number(window[i] >= window[4]));
  const transitions = countBitTransitions(code);
  return {
    matrix, center: window[4], bits, binary: bits.join(''), code, transitions,
    isUniform: transitions <= 2, uniformBin: lut[code],
  };
}

export function computeLbpMap(gray: Uint8ClampedArray, width: number, height: number) {
  if (gray.length !== width * height || !gray.length) throw new RangeError('灰度像素数量与图像尺寸不符');
  const codes = new Uint8Array(gray.length);
  const uniformBins = new Uint8Array(gray.length);
  const window = new Uint8Array(9);
  let count = 0;
  for (let i = 0; i < gray.length; i++) {
    const code = neighborhood(gray, width, height, i % width, Math.floor(i / width), window);
    codes[i] = code;
    uniformBins[i] = lut[code];
    if (lut[code] < 58) count++;
  }
  return { codes, uniformBins, uniformRatio: count / codes.length };
}

// 非整除时按像素坐标分块，每块按实际像素数归一化。完整模式传入原始编码图。
export function extractBlockLbpDescriptor(
  uniformBins: Uint8Array, width: number, height: number, gridRows = 8, gridCols = 8, useUniform = true,
  weights?: number[],
): Float32Array {
  const bins = useUniform ? 59 : 256;
  const blocks = gridRows * gridCols;
  if (uniformBins.length !== width * height || !Number.isInteger(gridRows) || !Number.isInteger(gridCols)
    || gridRows < 1 || gridCols < 1 || gridRows > height || gridCols > width
    || (weights && (weights.length !== blocks || weights.some(w => !Number.isFinite(w) || w < 0)))) {
    throw new RangeError('图像、网格或分块权重不匹配');
  }
  const descriptor = new Float32Array(blocks * bins);
  const counts = new Uint32Array(blocks);
  for (let y = 0; y < height; y++) {
    const row = Math.floor(y * gridRows / height);
    for (let x = 0; x < width; x++) {
      const block = row * gridCols + Math.floor(x * gridCols / width);
      const bin = uniformBins[y * width + x];
      if (bin >= bins) throw new RangeError('均衡模式需要先映射至 59 桶');
      descriptor[block * bins + bin]++;
      counts[block]++;
    }
  }
  for (let b = 0; b < blocks; b++) {
    const factor = (weights?.[b] ?? 1) / counts[b];
    for (let i = 0; i < bins; i++) descriptor[b * bins + i] *= factor;
  }
  return descriptor;
}

function checkLengths(p: Float32Array, q: Float32Array) {
  if (p.length !== q.length) throw new RangeError('两个特征维度必须相同');
}

export function computeChiSquareDistance(h1: Float32Array, h2: Float32Array): number {
  checkLengths(h1, h2);
  let sum = 0;
  for (let i = 0; i < h1.length; i++) {
    sum += (h1[i] - h2[i]) ** 2 / (h1[i] + h2[i] + 1e-10);
  }
  return sum;
}

export function computeL2Distance(h1: Float32Array, h2: Float32Array): number {
  checkLengths(h1, h2);
  let sum = 0;
  for (let i = 0; i < h1.length; i++) sum += (h1[i] - h2[i]) ** 2;
  return Math.sqrt(sum);
}

export function computeHistogramIntersectionDistance(h1: Float32Array, h2: Float32Array): number {
  checkLengths(h1, h2);
  let overlap = 0;
  let mass = 0;
  for (let i = 0; i < h1.length; i++) {
    overlap += Math.min(h1[i], h2[i]);
    mass += (h1[i] + h2[i]) / 2;
  }
  // 两组归一化直方图的总质量均为分块数，直接累加也兼容空间权重。
  return mass ? 1 - overlap / mass : 0;
}

export const lbpDistances = {
  chi2: computeChiSquareDistance, euclidean: computeL2Distance, intersection: computeHistogramIntersectionDistance,
};
export type LbpMetric = keyof typeof lbpDistances;

export function computeLbpDistanceMatrix(descriptors: Float32Array[], metric: LbpMetric): number[][] {
  const matrix = descriptors.map(() => Array<number>(descriptors.length).fill(0));
  descriptors.forEach((p, i) => {
    for (let j = 0; j < i; j++) {
      matrix[i][j] = matrix[j][i] = lbpDistances[metric](p, descriptors[j]);
    }
  });
  return matrix;
}
