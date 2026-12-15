import { describe, expect, it } from 'vitest';
import {
  computeUnitCircleZones, evaluateArcFaceStepByStep, FACE_LOSS_COMPARISON, LFW_BENCHMARK_TIMELINE,
  l2NormalizeVec, sampleLossCurves, simulateHypersphereTraining, type MarginLossParams,
} from '../arcface';

const arc: MarginLossParams = { kind: 'arcface', scaleS: 30, marginM: 0.5 };
const soft: MarginLossParams = { ...arc, kind: 'softmax', marginM: 0 };

describe('单位球面与加性角度间隔', () => {
  it('L2 归一化保持方向，零向量没有方向', () => {
    expect(l2NormalizeVec([3, -4])).toEqual([0.6, -0.8]);
    expect(Math.hypot(...l2NormalizeVec([1, 2, 3, 4]))).toBeCloseTo(1);
    expect(() => l2NormalizeVec([0, 0])).toThrow(RangeError);
  });

  it.each([0, 30, 90, 150, 180])('θ=%i° 时零间隔退化为归一化 Softmax', angle => {
    const a = evaluateArcFaceStepByStep(angle, 70, { ...arc, marginM: 0 });
    const b = evaluateArcFaceStepByStep(angle, 70, soft);
    expect(a.marginModifiedCos).toBeCloseTo(b.cosThetaTarget, 12);
    expect(a.crossEntropyLoss).toBeCloseTo(b.crossEntropyLoss, 12);
  });

  it('四步前向与手算一致，增加间隔会降低真实类概率', () => {
    const outcome = evaluateArcFaceStepByStep(60, 90, arc);
    const value = Math.cos(Math.PI / 3 + 0.5);
    expect(outcome.cosThetaTarget).toBeCloseTo(0.5);
    expect(outcome.thetaTargetRad).toBeCloseTo(Math.PI / 3);
    expect(outcome.marginModifiedCos).toBeCloseTo(value);
    expect(outcome.targetLogit).toBeCloseTo(30 * value);
    expect(outcome.otherLogit).toBeCloseTo(0);
    expect(outcome.softmaxProb).toBeCloseTo(1 / (1 + Math.exp(-30 * value)));
    expect(outcome.crossEntropyLoss).toBeCloseTo(-Math.log(outcome.softmaxProb));
    const losses = [0, 0.2, 0.5, 0.7].map(marginM => evaluateArcFaceStepByStep(40, 50, { ...arc, marginM }).crossEntropyLoss);
    expect(losses.every((v, i) => !i || v > losses[i - 1])).toBe(true);
  });

  it('四条曲线覆盖全部整数角，π 附近的单调保护与数值稳定性生效', () => {
    const curves = sampleLossCurves({ ...arc, scaleS: 64 }, 0);
    expect(curves.map(c => c.kind)).toEqual(['softmax', 'sphereface', 'cosface', 'arcface']);
    for (const { points } of curves) {
      expect(points).toHaveLength(181);
      expect(points.every((p, i) => p.thetaDeg === i && Number.isFinite(p.crossEntropyLoss))).toBe(true);
    }
    expect(curves[1].points[60].marginModifiedCos).toBeCloseTo(-0.5);
    expect(curves[2].points[60].marginModifiedCos).toBeCloseTo(0.15);
    const a = curves[3].points;
    expect(a.every((p, i) => !i || p.marginModifiedCos <= a[i - 1].marginModifiedCos)).toBe(true);
    expect(a[180].marginModifiedCos).toBeLessThan(-1);
  });

  it('两侧空带合计 2m，角度旋转和缩放因子不改变宽度', () => {
    expect(computeUnitCircleZones(0, 90, soft).totalMarginDeg).toBe(0);
    expect(computeUnitCircleZones(0, 90, { ...arc, marginM: 0 }).totalMarginDeg).toBe(0);
    for (const m of [0.001, 0.2, 0.5, 0.7]) {
      const { sectors, totalMarginDeg, samples } = computeUnitCircleZones(350, 80, { ...arc, marginM: m, scaleS: 64 });
      expect(samples).toHaveLength(360);
      expect(samples[350].zone).toBe('class1');
      expect(samples[35].zone).toBe('margin');
      expect(samples[80].zone).toBe('class2');
      expect(totalMarginDeg).toBeCloseTo(360 * m / Math.PI, 5);
      expect(sectors.reduce((s, a) => s + a.endDeg - a.startDeg, 0)).toBeCloseTo(360);
    }
    const width = (m: number) => computeUnitCircleZones(0, 90, { ...arc, marginM: m }).samples.filter(s => s.zone === 'class1').length;
    expect(width(0.5)).toBeLessThan(width(0.2));
  });
});

describe('四类样本的梯度优化', () => {
  it('相同种子确定复现，四类始终各 10 个单位向量', () => {
    const frames = simulateHypersphereTraining('arcface', 0.5, 30);
    expect(frames).toHaveLength(21);
    expect(frames).toEqual(simulateHypersphereTraining('arcface', 0.5, 30));
    expect(frames[0]).not.toEqual(simulateHypersphereTraining('arcface', 0.5, 30, 1, 8)[0]);
    frames.forEach(({ points, iter }, i) => {
      expect(iter).toBe(i);
      for (let c = 0; c < 4; c++) expect(points.filter(p => p.classId === c)).toHaveLength(10);
      points.forEach(p => expect(Math.hypot(p.x, p.y)).toBeCloseTo(1, 12));
    });
  });

  it('同一起点，间隔优化后方差、平均角偏差下降，最近异类间隔增大', () => {
    const a = simulateHypersphereTraining('arcface', 0.5, 30);
    const b = simulateHypersphereTraining('softmax', 0, 30);
    expect(a[0]).toEqual(b[0]);
    expect(simulateHypersphereTraining('arcface', 0, 30)).toEqual(b);
    for (const start of [a[0], b[20]]) {
      expect(a[20].angleVariance).toBeLessThan(start.angleVariance);
      expect(a[20].meanSpreadDeg).toBeLessThan(start.meanSpreadDeg);
      expect(a[20].minGapDeg).toBeGreaterThan(start.minGapDeg);
    }
  });

  it('保留课件五个基准值和损失方法', () => {
    expect(LFW_BENCHMARK_TIMELINE.map(p => p.accuracy)).toEqual([97.35, 99.63, 99.42, 99.73, 99.83]);
    expect(FACE_LOSS_COMPARISON.map(row => row[0])).toEqual(['Softmax', 'Center Loss', 'SphereFace', 'CosFace', 'ArcFace']);
  });
});
