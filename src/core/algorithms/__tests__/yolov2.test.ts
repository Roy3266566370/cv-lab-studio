import { describe, expect, it } from 'vitest';
import {
  computeAnchorElbowCurve, computeDarknet19Profile, computeOriginAlignedIoU, decodeYoloV2Box,
  generateBenchmarkBoxes, mapPassthroughCoord, runAnchorKMeans, YOLOV2_ABLATION_PATH,
  YOLOV2_MULTI_SCALES, YOLO_GENERATION_MATRIX,
} from '../yolov2';

describe('Darknet-19 与空间重排', () => {
  it.each(YOLOV2_MULTI_SCALES)('%i 输入经过五次池化，保持六阶段卷积权重不变', size => {
    const profile = computeDarknet19Profile(size);
    const s = size / 32;
    expect(profile.gridS).toBe(s);
    expect(profile.outputChannels).toBe(125);
    expect(profile.candidateCount).toBe(s * s * 5);
    expect(profile.stages.map(stage => stage.outC)).toEqual([32, 64, 128, 256, 512, 1024]);
    expect(profile.stages.filter(stage => stage.isPassthroughSource)).toMatchObject([{ outW: 2 * s, stride: 16 }]);
    profile.stages.forEach(({ stride, outW, outH, macs, params }, i) => {
      expect(stride).toBe(2 ** i);
      expect(outW).toBe(size / stride);
      expect(outH).toBe(outW);
      expect(macs).toBe(params * outW ** 2);
    });
    expect(profile.stages[2].params).toBe(9 * 64 * 128 + 128 * 64 + 9 * 64 * 128);
    expect(profile.classifier.params).toBe(1024 * 1000);
    expect(profile.totalParams).toBe(20826976);
    expect(profile.paramsWithoutBottlenecks).toBeGreaterThan(profile.totalParams);
    expect(profile.totalMacs).toBe(9626066944 * s ** 2 / 169);
    expect(profile.detectorMacs).toBe(14680167424 * s ** 2 / 169);
  });

  it('检测头随先验框数和类别数改变', () => {
    expect(computeDarknet19Profile(416)).toMatchObject({ gridS: 13, outputChannels: 125, candidateCount: 845 });
    expect(computeDarknet19Profile(608, 3, 80)).toMatchObject({ gridS: 19, outputChannels: 255, candidateCount: 1083 });
  });

  it('26×26 每个点都能由 13×13 的坐标和通道槽唯一还原', () => {
    const addresses = new Set<number>();
    for (let y = 0; y < 26; y++) {
      for (let x = 0; x < 26; x++) {
        const { dstX, dstY, subChannelSlot: slot } = mapPassthroughCoord(x, y);
        expect([2 * dstX + slot % 2, 2 * dstY + Math.floor(slot / 2)]).toEqual([x, y]);
        addresses.add((dstY * 13 + dstX) * 4 + slot);
      }
    }
    expect(addresses.size * 64).toBe(13 * 13 * 256);
  });
});

describe('先验框聚类', () => {
  const boxes = generateBenchmarkBoxes();
  it('对齐 IoU 对称、同框距离为零、同比缩放不改变 IoU', () => {
    const a = { w: 2, h: 3 };
    const b = { w: 4, h: 1 };
    expect(computeOriginAlignedIoU(a, a)).toBe(1);
    expect(computeOriginAlignedIoU(a, b)).toBe(0.25);
    expect(computeOriginAlignedIoU(b, a)).toBe(0.25);
    expect(computeOriginAlignedIoU({ w: 4, h: 6 }, { w: 8, h: 2 })).toBe(0.25);
  });

  it('标注样本按种子复现，四类宽高均为正且归一化', () => {
    expect(boxes).toHaveLength(160);
    expect(generateBenchmarkBoxes(160, 202605)).toEqual(boxes);
    expect(generateBenchmarkBoxes(160, 123)).not.toEqual(boxes);
    expect(new Set(boxes.map(b => b.categoryTag)).size).toBe(4);
    expect(boxes.every(b => b.w > 0 && b.w <= 1 && b.h > 0 && b.h <= 1)).toBe(true);
  });

  it.each(['iou', 'euclidean'] as const)('%s 迭代收敛，回放与面积排序后的分配、均值和距离一致', metric => {
    const result = runAnchorKMeans(boxes, 5, metric);
    expect(runAnchorKMeans(boxes, 5, metric)).toEqual(result);
    expect(result.iter).toBeLessThan(15);
    expect(result.steps.at(-2)?.assignments).toEqual(result.steps.at(-1)?.assignments);
    expect(result.avgIoU).toBeGreaterThan(result.steps[0].avgIoU);
    const areas = result.centroids.map(c => c.w * c.h);
    expect(areas).toEqual([...areas].sort((a, b) => a - b));
    result.centroids.forEach((c, i) => {
      const group = boxes.filter((_, j) => result.assignments[j] === i);
      expect(c.w).toBeCloseTo(group.reduce((sum, b) => sum + b.w, 0) / group.length);
      expect(c.h).toBeCloseTo(group.reduce((sum, b) => sum + b.h, 0) / group.length);
    });
    for (const frame of [...result.steps, result]) {
      const matches = frame.assignments.map(i => frame.centroids[i]);
      const avg = boxes.reduce((sum, b, i) => sum + computeOriginAlignedIoU(b, matches[i]), 0) / boxes.length;
      expect(frame.avgIoU).toBeCloseTo(avg);
      const euclidean = boxes.reduce((sum, b, i) => sum + Math.hypot(b.w - matches[i].w, b.h - matches[i].h), 0) / boxes.length;
      expect(frame.meanDistance).toBeCloseTo(metric === 'iou' ? 1 - avg : euclidean);
    }
  });

  it('默认合成样本在 K=5 呈现拐点，IoU 距离提升平均覆盖率', () => {
    const curve = computeAnchorElbowCurve(boxes);
    expect(curve.map(p => p.k)).toEqual(Array.from({ length: 12 }, (_, i) => i + 1));
    expect(curve[4].avgIoU).toBeGreaterThan(computeAnchorElbowCurve(boxes, 5, 'euclidean')[4].avgIoU);
    expect(curve[4].avgIoU - curve[3].avgIoU).toBeGreaterThan(curve[5].avgIoU - curve[4].avgIoU);
    expect(curve.every(p => p.avgIoU > 0 && p.avgIoU <= 1)).toBe(true);
  });

  it('重复框导致空簇时保留原中心，拒绝非法聚类数', () => {
    expect(runAnchorKMeans([boxes[0], boxes[0]], 2, 'iou').avgIoU).toBeCloseTo(1);
    expect(() => runAnchorKMeans([], 1, 'iou')).toThrow(RangeError);
    expect(() => runAnchorKMeans(boxes, 0, 'iou')).toThrow(RangeError);
  });
});

describe('直接位置预测与消融', () => {
  const input = { cx: 6, cy: 6, pw: 2, ph: 3, tx: 0, ty: 0, tw: 0, th: 0, to: 0, gridS: 13 };
  it('零偏移时回到格中心和先验宽高', () => {
    expect(decodeYoloV2Box(input)).toMatchObject({ bx: 6.5, by: 6.5, bw: 2, bh: 3, confidence: 0.5, unboundedEscaped: false });
  });
  it.each([-4, 3.5, 4])('极端偏移 %f 时仅线性中心越界', t => {
    const b = decodeYoloV2Box({ ...input, tx: t, ty: -t, tw: -1.5, th: 1.5, to: 1 });
    expect([b.bx, b.by].every(v => v > 6 && v < 7)).toBe(true);
    expect(b.bw).toBeCloseTo(2 * Math.exp(-1.5));
    expect(b.bh).toBeCloseTo(3 * Math.exp(1.5));
    expect(b.confidence).toBeCloseTo(0.731);
    expect(b.unboundedBx).toBe(6 + t * 2);
    expect(b.unboundedBy).toBe(6 - t * 3);
    expect(b.unboundedEscaped).toBe(true);
  });
  it('保留课件九步 mAP 和三代候选框总数', () => {
    expect(YOLOV2_ABLATION_PATH.map(p => p.map)).toEqual([63.4, 65.8, 69.5, 69.2, 69.6, 74.4, 75.4, 76.8, 78.6]);
    expect(YOLOV2_ABLATION_PATH.map(p => p.delta)).toEqual([0, 2.4, 3.7, -0.3, 0.4, 4.8, 1, 1.4, 1.8]);
    expect(YOLO_GENERATION_MATRIX.map(g => g.candidates)).toEqual([98, 845, 10647]);
  });
});
