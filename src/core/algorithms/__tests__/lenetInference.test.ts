import { describe, it, expect } from 'vitest';
import { mapFeatureCellToInputReceptiveField } from '../lenetInference';

describe('LeNet-5 特征单元 → 输入 28×28 感受野反算', () => {
  it('C1 (5×5 same) 中心格感受野边长为 5，边界格裁断至输入内', () => {
    const center = mapFeatureCellToInputReceptiveField('c1', 14, 14);
    expect([center.x1, center.y1, center.x2, center.y2]).toEqual([12, 12, 16, 16]);
    expect(center.size).toBe(5);

    const corner = mapFeatureCellToInputReceptiveField('c1', 0, 0);
    expect([corner.x1, corner.y1, corner.x2, corner.y2]).toEqual([-2, -2, 2, 2]);
    expect([corner.clampedX1, corner.clampedY1, corner.clampedX2, corner.clampedY2]).toEqual([
      0, 0, 2, 2,
    ]);
  });

  it('S2 (Pool 2×2) 感受野边长为 6，覆盖 2 步跨度的 conv1 并集', () => {
    const center = mapFeatureCellToInputReceptiveField('s2', 7, 7);
    expect([center.x1, center.y1, center.x2, center.y2]).toEqual([12, 12, 17, 17]);
    expect(center.size).toBe(6);

    const corner = mapFeatureCellToInputReceptiveField('s2', 0, 0);
    expect([corner.x1, corner.y1, corner.x2, corner.y2]).toEqual([-2, -2, 3, 3]);
  });

  it('C3 (5×5 valid on Pool1) 感受野边长为 14', () => {
    const center = mapFeatureCellToInputReceptiveField('c3', 5, 5);
    expect([center.x1, center.y1, center.x2, center.y2]).toEqual([8, 8, 21, 21]);
    expect(center.size).toBe(14);

    const corner = mapFeatureCellToInputReceptiveField('c3', 0, 0);
    expect([corner.x1, corner.y1, corner.x2, corner.y2]).toEqual([-2, -2, 11, 11]);
  });

  it('S4 (Pool2) 感受野边长为 16，中心格覆盖输入中部', () => {
    const center = mapFeatureCellToInputReceptiveField('s4', 2, 2);
    expect([center.x1, center.y1, center.x2, center.y2]).toEqual([6, 6, 21, 21]);
    expect(center.size).toBe(16);

    const corner = mapFeatureCellToInputReceptiveField('s4', 0, 0);
    expect([corner.x1, corner.y1, corner.x2, corner.y2]).toEqual([-2, -2, 13, 13]);
  });

  it('任意格裁断坐标始终落在 [0,27] 输入边界内', () => {
    const layers = ['c1', 's2', 'c3', 's4'] as const;
    for (const layer of layers) {
      for (const [r, c] of [
        [0, 0],
        [4, 4],
        [13, 13],
        [27, 27],
      ]) {
        const rect = mapFeatureCellToInputReceptiveField(layer, r, c);
        for (const v of [
          rect.clampedX1,
          rect.clampedY1,
          rect.clampedX2,
          rect.clampedY2,
        ]) {
          expect(v).toBeGreaterThanOrEqual(0);
          expect(v).toBeLessThanOrEqual(27);
        }
        expect(rect.clampedX1).toBeLessThanOrEqual(rect.clampedX2);
        expect(rect.clampedY1).toBeLessThanOrEqual(rect.clampedY2);
      }
    }
  });
});
