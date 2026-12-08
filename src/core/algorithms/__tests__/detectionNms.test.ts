import { describe, it, expect } from 'vitest';
import type { NormalizedDetection } from '../../types';
import { runGreedyNms, runGreedyNmsTrace, computeHogCellHistogram, l2NormalizeHogBlock } from '../detection';

function makeDet(
  id: number,
  classId: number,
  className: string,
  score: number,
  box: [number, number, number, number],
): NormalizedDetection {
  return { id, classId, className, score, box_xyxy: box };
}

describe('runGreedyNmsTrace 逐轮 NMS 状态机', () => {
  it('空输入返回空的 kept / suppressed / rounds', () => {
    const res = runGreedyNmsTrace([], 0.5, 0.45, true);
    expect(res.kept).toHaveLength(0);
    expect(res.suppressed).toHaveLength(0);
    expect(res.rounds).toHaveLength(0);
  });

  it('低于分数阈值的候选被过滤，单框仅一轮且无比较', () => {
    const dets = [makeDet(1, 0, 'car', 0.9, [0, 0, 10, 10]), makeDet(2, 0, 'car', 0.2, [0, 0, 10, 10])];
    const res = runGreedyNmsTrace(dets, 0.5, 0.45, true);
    expect(res.kept.map((d) => d.id)).toEqual([1]);
    expect(res.rounds).toHaveLength(1);
    expect(res.rounds[0].selectedBoxId).toBe(1);
    expect(res.rounds[0].comparisons).toHaveLength(0);
    expect(res.rounds[0].remainingIds).toHaveLength(0);
  });

  it('高重叠同类框：仅保留最高分，其余记为该轮抑制', () => {
    const dets = [
      makeDet(1, 0, 'car', 0.95, [0, 0, 20, 20]),
      makeDet(2, 0, 'car', 0.9, [1, 1, 21, 21]),
      makeDet(3, 0, 'car', 0.8, [40, 40, 50, 50]),
    ];
    const res = runGreedyNmsTrace(dets, 0.5, 0.45, true);
    expect(res.kept.map((d) => d.id).sort()).toEqual([1, 3]);
    expect(res.suppressed).toHaveLength(1);
    expect(res.suppressed[0].det.id).toBe(2);
    expect(res.suppressed[0].suppressedBy).toBe(1);
    // 第 1 轮 keeper=1，比较 2（抑制）与 3（保留）
    const r1 = res.rounds[0];
    expect(r1.selectedBoxId).toBe(1);
    const cmp2 = r1.comparisons.find((c) => c.candidateId === 2);
    const cmp3 = r1.comparisons.find((c) => c.candidateId === 3);
    expect(cmp2?.suppressed).toBe(true);
    expect(cmp3?.suppressed).toBe(false);
    expect(r1.remainingIds).toEqual([3]);
  });

  it('类别感知开关：不同类高重叠在 classAware=true 时互不抑制', () => {
    const dets = [
      makeDet(1, 0, 'car', 0.9, [0, 0, 20, 20]),
      makeDet(2, 1, 'bus', 0.85, [1, 1, 21, 21]),
    ];
    const aware = runGreedyNmsTrace(dets, 0.5, 0.45, true);
    expect(aware.kept.map((d) => d.id).sort()).toEqual([1, 2]);
    expect(aware.suppressed).toHaveLength(0);

    const notAware = runGreedyNmsTrace(dets, 0.5, 0.45, false);
    expect(notAware.kept.map((d) => d.id)).toEqual([1]);
    expect(notAware.suppressed[0].det.id).toBe(2);
    expect(notAware.suppressed[0].suppressedBy).toBe(1);
  });

  it('rounds 轨迹与 runGreedyNms 的 kept / suppressed 完全一致', () => {
    const dets: NormalizedDetection[] = [
      makeDet(1, 0, 'car', 0.92, [2, 3, 30, 28]),
      makeDet(2, 0, 'car', 0.88, [4, 5, 32, 30]),
      makeDet(3, 1, 'ped', 0.83, [60, 60, 80, 90]),
      makeDet(4, 1, 'ped', 0.79, [61, 62, 82, 92]),
      makeDet(5, 0, 'car', 0.75, [120, 40, 160, 80]),
      makeDet(6, 2, 'bike', 0.66, [200, 10, 230, 55]),
      makeDet(7, 2, 'bike', 0.6, [202, 12, 232, 57]),
    ];
    for (const classAware of [true, false]) {
      const ref = runGreedyNms(dets, { scoreThreshold: 0.5, iouThreshold: 0.5, classAware });
      const tr = runGreedyNmsTrace(dets, 0.5, 0.5, classAware);
      const refKept = ref.kept.map((d) => d.id).sort((a, b) => Number(a) - Number(b));
      const trKept = tr.kept.map((d) => d.id).sort((a, b) => Number(a) - Number(b));
      expect(trKept).toEqual(refKept);
      const refSup = ref.suppressed.map((d) => d.id).sort((a, b) => Number(a) - Number(b));
      const trSup = tr.suppressed.map((s) => s.det.id).sort((a, b) => Number(a) - Number(b));
      expect(trSup).toEqual(refSup);
      // 每轮胜出的即一个 kept 框，rounds 数量等于 kept 数量
      expect(tr.rounds).toHaveLength(tr.kept.length);
    }
  });
});

describe('HOG 单元：方向直方图与 Block L2 归一化', () => {
  it('垂直边缘（左暗右亮）方向水平 → 集中在 bin0（0°–20°）', () => {
    const w = 10;
    const h = 10;
    const gray = new Uint8ClampedArray(w * h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        gray[y * w + x] = x < w / 2 ? 40 : 210;
      }
    }
    const hist = computeHogCellHistogram(gray, w, h, 2, 2, 6, 6);
    expect(hist.bins).toHaveLength(9);
    expect(hist.total).toBeGreaterThan(0);
    expect(hist.bins[0]).toBe(hist.total);
  });

  it('水平边缘（上暗下亮）方向竖直 → 集中在 bin4（90°–110°）', () => {
    const w = 10;
    const h = 10;
    const gray = new Uint8ClampedArray(w * h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        gray[y * w + x] = y < h / 2 ? 30 : 220;
      }
    }
    const hist = computeHogCellHistogram(gray, w, h, 2, 2, 6, 6);
    expect(hist.bins[4]).toBe(hist.total);
  });

  it('平坦区域无梯度 → total 为 0', () => {
    const w = 8;
    const h = 8;
    const gray = new Uint8ClampedArray(w * h).fill(128);
    const hist = computeHogCellHistogram(gray, w, h, 1, 1, 6, 6);
    expect(hist.total).toBe(0);
    expect(hist.bins.every((b) => b === 0)).toBe(true);
  });

  it('2×2 Cell Block 拼接 36 维并 L2 归一化为单位向量', () => {
    const w = 24;
    const h = 24;
    const gray = new Uint8ClampedArray(w * h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        gray[y * w + x] = ((x * 7 + y * 13) % 256);
      }
    }
    const cells = [
      computeHogCellHistogram(gray, w, h, 2, 2, 8, 8),
      computeHogCellHistogram(gray, w, h, 10, 2, 8, 8),
      computeHogCellHistogram(gray, w, h, 2, 10, 8, 8),
      computeHogCellHistogram(gray, w, h, 10, 10, 8, 8),
    ];
    const block = l2NormalizeHogBlock(cells);
    expect(block).toHaveLength(36);
    const norm = Math.sqrt(block.reduce((s, v) => s + v * v, 0));
    expect(norm).toBeCloseTo(1, 4);
    expect(block.every((v) => v >= 0 && v <= 1)).toBe(true);
  });

  it('全零 Block 归一化避免除零，返回全 0', () => {
    const w = 16;
    const h = 8;
    const gray = new Uint8ClampedArray(w * h).fill(100);
    const zeroCell = computeHogCellHistogram(gray, w, h, 1, 1, 6, 6);
    expect(zeroCell.total).toBe(0);
    const block = l2NormalizeHogBlock([zeroCell, zeroCell]);
    expect(block).toHaveLength(18);
    expect(block.every((v) => v === 0)).toBe(true);
  });
});
