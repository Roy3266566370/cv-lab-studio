import { expect, it } from 'vitest';
import {
  compareDepthwiseSeparable, computeAsppProfile, computeCascadedDilationCoverage,
  computeDilatedKernelGrid, DEEPLAB_EVOLUTION_SPECS, simulateCrfBoundaryRefinement,
} from '../deeplab';

it('扩大采样间距不增加权重，坐标关于中心对称', () => {
  for (const rate of [1, 2, 3, 4, 6]) {
    const g = computeDilatedKernelGrid(3, rate);
    expect(g.effectiveKernel).toBe(2 * rate + 1);
    expect(g.params).toBe(9);
    expect(g.points).toEqual([-rate, 0, rate].flatMap(y => [-rate, 0, rate].map(x => ({ x: x + 8, y: y + 8 }))));
  }
  expect(computeDilatedKernelGrid(5, 3)).toMatchObject({ effectiveKernel: 13, params: 25 });
  expect(computeDilatedKernelGrid(3, 18, 33).points).toEqual([{ x: 16, y: 16 }]);
});

it('级联统计路径总数，仅在感受野包络内计算死角', () => {
  const uniform = computeCascadedDilationCoverage([2, 2]);
  const multi = computeCascadedDilationCoverage([1, 2, 4]);
  expect(uniform).toMatchObject({ deadZones: 56, covered: 25, coverage: 25 / 81 });
  expect(uniform.hitCounts[9][9]).toBe(9);
  expect(uniform.hitCounts[9][10]).toBe(0);
  expect(multi).toMatchObject({ coverage: 1, covered: 225, deadZones: 0 });
  expect(multi.hitCounts.flat().reduce((a, b) => a + b)).toBe(9 ** 3);
  expect(() => computeCascadedDilationCoverage([1, 2, 4], 13)).toThrow(RangeError);
});

it('双边平均场收紧真实阶跃边界，两个尺度均影响后验', () => {
  const m = simulateCrfBoundaryRefinement(5, 5, 0.2);
  expect(m.crf.every(p => p >= 0 && p <= 1)).toBe(true);
  expect(m.unary[12]).toBeCloseTo(-Math.log(m.cnn[12]));
  expect(m.improvement).toBeGreaterThan(0.5);
  expect(m.after).toBeGreaterThan(simulateCrfBoundaryRefinement(5, 5, 0.9).after);
  expect(m.crf).not.toEqual(simulateCrfBoundaryRefinement(5, 1, 0.2).crf);
  expect(() => simulateCrfBoundaryRefinement(5, 0, 1)).toThrow(RangeError);
});

it('两组 v2 参数相同，v3 增加全局分支和 BN，区分中心退化与全图平均', () => {
  const small = computeAsppProfile('v2-s');
  const large = computeAsppProfile('v2-l');
  expect(small.rates).toEqual([2, 4, 8, 12]);
  expect(large.rates).toEqual([6, 12, 18, 24]);
  expect(small.totalParams).toBe(large.totalParams);
  expect(large.branches[3]).toMatchObject({ centerWeights: 1, degenerationRisk: true });
  expect(large.branches[3].validWeightRatio).toBeGreaterThan(1 / 9);
  const v3 = computeAsppProfile('v3');
  expect(v3.rates).toEqual([6, 12, 18]);
  expect(v3.concatChannels).toBe(1280);
  expect(v3.branches[4]).toMatchObject({ kind: 'gap', effectiveKernel: 33, degenerationRisk: false });
  expect(v3.totalParams).toBe(29 * 2048 * 256 + 5 * 512);
  expect(v3.branches.reduce((n, b) => n + b.paramShare, 0)).toBeCloseTo(1);
});

it('深度可分离卷积压缩参数与乘加次数，课件成绩仅到 v3', () => {
  const m = compareDepthwiseSeparable(128, 256);
  expect(m.separableParams).toBeLessThan(m.standardParams);
  expect(m.separableMacs).toBe((9 * 128 + 128 * 256) * 32 ** 2);
  expect(m.ratio).toBeCloseTo(m.separableMacs / m.standardMacs);
  expect(m.savings).toBeCloseTo(0.885, 3);
  expect(DEEPLAB_EVOLUTION_SPECS.map(s => s.miou)).toEqual([71.6, 79.7, 86.9, null]);
});
