import { describe, expect, it } from 'vitest';
import {
  CLASSIC_CNN_BENCHMARK, INCEPTION_3A, compareGapVsFc, compareVggKernelStack,
  computeAlexNetProfile, computeInceptionComparison, computeLayerMetrics, computeVggFamilyProfile,
  simulateActivationSaturation, simulateDropoutGrid, type ConvLayerSpec,
} from '../classicCnn';

describe('单层尺寸与累计感受野', () => {
  const spec: ConvLayerSpec = {
    id: 'c', name: '卷积', kind: 'conv', inH: 10, inW: 13, inC: 3, outC: 6, kernel: 3, stride: 2, padding: 1,
  };
  it('非方形输入向下取整，偏置不计入乘加', () => {
    expect(computeLayerMetrics(spec)).toMatchObject({ outH: 5, outW: 7, params: 168, macs: 5670, jump: 2, receptiveField: 3 });
    expect(computeLayerMetrics({ ...spec, hasBias: false }).params).toBe(162);
    expect(computeLayerMetrics({ ...spec, kind: 'fc', kernel: 0 })).toMatchObject({ outH: 1, outW: 1, params: 2346, macs: 2340 });
  });
  it('池化只改变尺寸与感受野，拒绝无效尺寸', () => {
    const pool = computeLayerMetrics({ ...spec, kind: 'pool', outC: 3 }, { receptiveField: 5, jump: 4 });
    expect(pool).toMatchObject({ params: 0, macs: 0, receptiveField: 13, jump: 8 });
    expect(computeLayerMetrics({ ...spec, kind: 'gap', kernel: 0, outC: 3, stride: 1 }, pool))
      .toMatchObject({ params: 0, macs: 0, outH: 1, outW: 1, receptiveField: 109 });
    for (const invalid of [{ stride: 0 }, { kernel: 30 }, { padding: -1 }, { inC: 1.5 }]) {
      expect(() => computeLayerMetrics({ ...spec, ...invalid })).toThrow(RangeError);
    }
  });
});

describe('AlexNet 单流', () => {
  it.each([224, 227] as const)('输入 %i 的八层与三次池化', size => {
    const a = computeAlexNetProfile(size);
    expect(a.layers[0].padding).toBe(size === 224 ? 2 : 0);
    expect(a.layers.map(l => l.outH)).toEqual([55, 27, 27, 13, 13, 13, 13, 6, 1, 1, 1]);
    expect(a.layers.map(l => l.receptiveField)).toEqual([11, 19, 51, 67, 99, 131, 163, 195, 355, 355, 355]);
    expect(a.layers.filter(l => l.params)).toHaveLength(8);
    expect(a.totalParams).toBe(62378344);
    expect(a.totalMacs).toBe(1135256096);
    expect(a.fc6.params).toBe(9217 * 4096);
    expect(a.fc6.paramSharePct).toBeCloseTo(60.52);
    expect(a.lenet).toEqual({ totalParams: 61706, totalMacs: 416520 });
    expect(a.paramRatio).toBeCloseTo(a.totalParams / 61706);
    expect(a.macRatio).toBeCloseTo(a.totalMacs / 416520);
    for (const key of ['paramSharePct', 'macSharePct'] as const) {
      expect(a.layers.reduce((sum, l) => sum + l[key], 0)).toBeCloseTo(100);
    }
  });
  it('激活值、导数和梯度残留对应同一采样位置', () => {
    const a = simulateActivationSaturation(-2, 2, 5, 8, 0);
    expect(a.samples.map(s => s.z)).toEqual([-2, -1, 0, 1, 2]);
    expect(a.point).toEqual(a.samples[2]);
    expect(a.point.values).toEqual([0, 0.5, 0]);
    expect(a.point.derivative).toEqual([0, 0.25, 1]);
    expect(a.decay.at(-1)).toEqual([0, 0.25 ** 8, 1]);
    expect(a.samples[3].gradient[0]).toBe(1);
    expect(a.samples[1].gradient[0]).toBe(0);
    expect(simulateActivationSaturation(-1, 1, 3, 0).depth).toBe(2);
    expect(simulateActivationSaturation(-1, 1, 3, 20).depth).toBe(16);
    expect(() => simulateActivationSaturation(-1, 1, 1, 8)).toThrow();
  });
  it('同种子固定掩码，推理时原样输出，两种模式共享均值对照', () => {
    const train = simulateDropoutGrid(4, 8, 0.5, 42, true);
    const inference = simulateDropoutGrid(4, 8, 0.5, 42, false);
    expect(train.cells.map(c => c.mask).join('')).toBe('01110101100001011001101001100000');
    expect(train).toEqual(simulateDropoutGrid(4, 8, 0.5, 42, true));
    expect(train.cells).not.toEqual(simulateDropoutGrid(4, 8, 0.5, 43, true).cells);
    train.cells.forEach(({ activation, mask, output }, i) => {
      expect(activation).toBeGreaterThanOrEqual(0.2);
      expect(activation).toBeLessThanOrEqual(1);
      expect(output).toBe(2 * mask * activation);
      expect(inference.cells[i]).toMatchObject({ mask: 1, output: activation });
    });
    expect(inference.retained).toBe(32);
    expect(inference.trainMean).toBe(train.trainMean);
    expect(inference.evalMean).toBe(train.evalMean);
  });
  it('极端丢弃率安全，大样本均值接近', () => {
    expect(simulateDropoutGrid(4, 8, 0, 1, true).retained).toBe(32);
    expect(simulateDropoutGrid(4, 8, 1, 1, true).scale).toBeCloseTo(100);
    const grid = simulateDropoutGrid(100, 200, 0.5, 1, true);
    expect(Math.abs(grid.trainMean - grid.evalMean)).toBeLessThan(0.02);
    expect(() => simulateDropoutGrid(0, 1, 0.4, 1, true)).toThrow();
  });
});

describe('VGG 小核堆叠与家族', () => {
  it.each([1, 2, 3, 4] as const)('%i 层的感受野闭区间与等效开销', n => {
    const s = compareVggKernelStack(n, 32, 56);
    expect(s.equivKernel).toBe(2*n + 1);
    expect(s.ranges.at(-1)).toEqual({ start: 4-n, end: 4+n, side: s.equivKernel });
    expect(s.stackNonlinearities).toBe(n);
    expect(s.singleNonlinearities).toBe(1);
    expect(s.stackParams).toBe(9*n*1024);
    expect(s.singleParams).toBe(s.equivKernel ** 2 * 1024);
    expect(s.stackMacs).toBe(3136 * s.stackParams);
    expect(s.singleMacs).toBe(3136 * s.singleParams);
    expect(s.paramReductionPct).toBeCloseTo([0, 28, 44.898, 55.556][n-1], 2);
  });
  it.each([
    ['vgg11', 132863336], ['vgg13', 133047848], ['vgg16', 138357544], ['vgg19', 143667240],
  ] as const)('%s 参数与各块尺寸', (v, total) => {
    const a = computeVggFamilyProfile(v);
    expect(a.blocks.map(b => b.outH)).toEqual([112, 56, 28, 14, 7]);
    expect(a.layers.filter(l => l.params)).toHaveLength(Number(v.slice(3)));
    expect(a.totalParams).toBe(total);
    expect(a.fcParams).toBe(123642856);
    expect(a.distribution.reduce((sum, l) => sum + l.params, 0)).toBe(total);
    expect(a.convSharePct + a.fcSharePct).toBeCloseTo(100);
    if (v === 'vgg16') expect(a.fcSharePct).toBeCloseTo(89.36);
  });
});

describe('Inception 与分类头', () => {
  it('3a 四路分别核算，投影与偏置计入参数', () => {
    const { naive, bottleneck, macReductionPct, branchSavings } = computeInceptionComparison();
    expect(naive).toMatchObject({ totalOutC: 416, totalParams: 387296, totalMacs: 303464448 });
    expect(bottleneck).toMatchObject({ totalOutC: 256, totalParams: 163696, totalMacs: 128049152 });
    expect(bottleneck.branches.map(b => b.macs)).toEqual([9633792, 101154816, 12443648, 4816896]);
    expect(naive.branches[3]).toMatchObject({ macs: 0, params: 0 });
    expect(macReductionPct).toBeCloseTo(57.8042);
    expect(branchSavings[2]).toBeCloseTo(89.6667);
    expect(branchSavings[3]).toBeNull();
  });
  it('非方形输入和过宽投影允许负收益', () => {
    const result = computeInceptionComparison({ ...INCEPTION_3A, spatialH: 3, spatialW: 4, inC: 64, b3Reduce: 192 });
    expect(result.bottleneck.branches[1].macs).toBe(12 * (64*192 + 9*192*128));
    expect(result.macReductionPct).toBeLessThan(0);
    expect(() => computeInceptionComparison({ ...INCEPTION_3A, b3Reduce: 0 })).toThrow();
  });
  it('分类头含偏置，五代对照使用标准配置', () => {
    const gap = compareGapVsFc();
    expect(gap).toMatchObject({ flattened: 50176, gapParams: 1025000, fcParams: 226403304 });
    expect(gap.compressionRatio).toBeCloseTo(220.88);
    expect(compareGapVsFc(3, 4, 64, 10).gapParams).toBe(650);
    expect(CLASSIC_CNN_BENCHMARK.map(m => m.params)).toEqual([61706, 62378344, 138357544, 6998552, 11689512]);
  });
});
