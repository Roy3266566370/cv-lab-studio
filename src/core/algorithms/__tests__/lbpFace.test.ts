import { describe, expect, it } from 'vitest';
import {
  buildUniformLbpLut, computeChiSquareDistance, computeHistogramIntersectionDistance, computeL2Distance,
  computeLbpDistanceMatrix, computeLbpMap, countBitTransitions, equalizeGrayscaleHistogram,
  extractBlockLbpDescriptor, grayHistogram, inspectLbpPixel, lbpDistances,
} from '../lbpFace';

const gray = new Uint8ClampedArray([9, 4, 8, 3, 8, 1, 9, 8, 0]);

describe('八邻域、环形跳变与光照', () => {
  it('左上起顺时针写入最高位至最低位，相等记为 1', () => {
    const p = inspectLbpPixel(gray, 3, 3, 1, 1);
    expect(p.matrix).toEqual([[9, 4, 8], [3, 8, 1], [9, 8, 0]]);
    expect(p.bits).toEqual([1, 0, 1, 0, 0, 1, 1, 0]);
    expect(p).toMatchObject({ center: 8, binary: '10100110', code: 166, transitions: 6, isUniform: false, uniformBin: 58 });
    const map = computeLbpMap(gray, 3, 3);
    for (let i = 0; i < 9; i++) {
      const pixel = inspectLbpPixel(gray, 3, 3, i % 3, Math.floor(i / 3));
      expect([pixel.code, pixel.uniformBin]).toEqual([map.codes[i], map.uniformBins[i]]);
    }
    expect(map.uniformRatio).toBe(map.uniformBins.filter(bin => bin < 58).length / 9);
  });

  it('环首尾参与比较，58 种均衡模式按编码递增，198 种共用桶 58', () => {
    expect(countBitTransitions(1)).toBe(2);
    expect(countBitTransitions(0b10101010)).toBe(8);
    expect(countBitTransitions(255)).toBe(0);
    const table = buildUniformLbpLut();
    expect(table).toHaveLength(256);
    expect(Array.from(table.filter(v => v < 58))).toEqual(Array.from({ length: 58 }, (_, i) => i));
    expect(table.filter(v => v === 58)).toHaveLength(198);
    expect(new Set(table).size).toBe(59);
    for (let code = 0; code < 256; code++) {
      for (let n = 1; n < 8; n++) {
        const rotated = ((code << n) | (code >> (8 - n))) & 255;
        expect(countBitTransitions(rotated)).toBe(countBitTransitions(code));
        expect(table[rotated] === 58).toBe(table[code] === 58);
      }
    }
  });

  it('严格单调增亮保留全部编码，平坦图的边界也生成全 1', () => {
    expect(computeLbpMap(gray.map(v => v * 3 + 10), 3, 3)).toEqual(computeLbpMap(gray, 3, 3));
    const flat = computeLbpMap(new Uint8ClampedArray(4), 2, 2);
    expect([...flat.codes]).toEqual([255, 255, 255, 255]);
    expect(flat.uniformRatio).toBe(1);
    expect(() => computeLbpMap(gray, 4, 4)).toThrow(RangeError);
  });

  it('均衡化扣除首个有效 CDF，保留常量图和输入缓冲区', () => {
    const sample = new Uint8ClampedArray([10, 10, 20, 30]);
    expect(grayHistogram(sample)[10]).toBe(2);
    expect([...equalizeGrayscaleHistogram(sample)]).toEqual([0, 0, 128, 255]);
    expect([...sample]).toEqual([10, 10, 20, 30]);
    for (const input of [new Uint8ClampedArray(), new Uint8ClampedArray([7, 7])]) {
      expect(equalizeGrayscaleHistogram(input)).toEqual(input);
    }
  });
});

describe('空间拼接和距离矩阵', () => {
  const pixels = Uint8ClampedArray.from({ length: 10000 }, (_, i) => (i * 53 + Math.floor(i / 7)) % 256);
  const map = computeLbpMap(pixels, 100, 100);
  it.each([4, 6, 8])('%i 行网格不丢边缘，每个分块分别归一化', n => {
    for (const bins of [59, 256]) {
      const desc = extractBlockLbpDescriptor(bins === 59 ? map.uniformBins : map.codes, 100, 100, n, n, bins === 59);
      expect(desc).toHaveLength(n * n * bins);
      for (let i = 0; i < n ** 2; i++) {
        expect(desc.slice(i * bins, (i + 1) * bins).reduce((a, v) => a + v, 0)).toBeCloseTo(1);
      }
    }
    expect(extractBlockLbpDescriptor(map.uniformBins, 100, 100)).toHaveLength(3776);
  });

  it('行优先拼接，权重直接作用于归一化分块', () => {
    const raw = new Uint8Array([1, 2, 3, 4]);
    const desc = extractBlockLbpDescriptor(raw, 2, 2, 2, 2, true, [1, 2, 3, 4]);
    expect([desc[1], desc[61], desc[121], desc[181]]).toEqual([1, 2, 3, 4]);
    expect(() => extractBlockLbpDescriptor(raw, 2, 2)).toThrow(RangeError);
    expect(() => extractBlockLbpDescriptor(new Uint8Array([255]), 1, 1, 1, 1)).toThrow(RangeError);
  });

  it('验证卡方、交集与欧氏公式，包含空桶及不同维度', () => {
    const p = new Float32Array([1, 0, 0, 0.5, 0.5, 0]);
    const q = new Float32Array([0, 1, 0, 0.5, 0.5, 0]);
    expect(computeChiSquareDistance(p, q)).toBeCloseTo(2);
    expect(computeHistogramIntersectionDistance(p, q)).toBeCloseTo(0.5);
    expect(computeHistogramIntersectionDistance(new Float32Array(2), new Float32Array(2))).toBe(0);
    expect(computeL2Distance(p, q)).toBeCloseTo(Math.SQRT2);
    expect(() => computeL2Distance(p, q.slice(1))).toThrow(RangeError);
  });

  it.each(['chi2', 'intersection', 'euclidean'] as const)('%s 生成真实计算的 5×5 对称矩阵', metric => {
    const descriptors = [0, 1, 2, 3, 4].map(offset => {
      const image = pixels.map((v, i) => (v + offset * (i % 29)) % 256);
      return extractBlockLbpDescriptor(computeLbpMap(image, 100, 100).uniformBins, 100, 100);
    });
    const matrix = computeLbpDistanceMatrix(descriptors, metric);
    expect(matrix).toHaveLength(5);
    matrix.forEach((row, i) => row.forEach((d, j) => {
      expect(d).toBe(matrix[j][i]);
      expect(d).toBeCloseTo(lbpDistances[metric](descriptors[i], descriptors[j]));
      if (i === j) expect(d).toBe(0);
      else expect(d).toBeGreaterThan(0);
      if (metric === 'intersection') expect(d).toBeLessThanOrEqual(1);
    }));
  });
});
