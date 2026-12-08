import fs from 'node:fs';
import path from 'node:path';
import { describe, it, expect } from 'vitest';
import { runLeNetForward, type LeNetWeightsJson } from '../lenetInference';
import {
  buildIntegralImage,
  queryIntegralRect,
  computeIoUXyxy,
  computeIoUBreakdownXyxy,
  runGreedyNms,
} from '../detection';
import type { NormalizedDetection } from '../../types';

const PUBLIC_ROOT = path.resolve(process.cwd(), 'public');

describe('Stage 3: L2 LeNet-5 前向推理核与检测算子单元测试', () => {
  it('加载真实导出的 LeNet-5 权重对 MNIST 0-9 样图前向推理准确率 >= 90%', () => {
    const weightsPath = path.join(PUBLIC_ROOT, 'models', 'lenet5-weights.json');
    const metaPath = path.join(PUBLIC_ROOT, 'data', 'm2-classify', 'lenet', 'lenet_meta.json');

    const weights = JSON.parse(fs.readFileSync(weightsPath, 'utf-8')) as LeNetWeightsJson;
    const meta = JSON.parse(fs.readFileSync(metaPath, 'utf-8')) as {
      mnistSamples: Array<{ digit: number; pixels28x28: number[][] }>;
    };

    expect(meta.mnistSamples.length).toBe(10);

    let correct = 0;
    for (const sample of meta.mnistSamples) {
      const out = runLeNetForward(sample.pixels28x28, weights);
      expect(out.conv1.length).toBe(6);
      expect(out.conv1[0].length).toBe(28);
      expect(out.conv2.length).toBe(16);
      expect(out.conv2[0].length).toBe(10);
      expect(out.probs.length).toBe(10);

      const probSum = out.probs.reduce((a, b) => a + b, 0);
      expect(probSum).toBeCloseTo(1.0, 5);

      if (out.predictedDigit === sample.digit) {
        correct++;
      }
    }

    const accuracy = correct / meta.mnistSamples.length;
    expect(accuracy).toBeGreaterThanOrEqual(0.9);
  });

  it('二维积分图 O(1) 矩形求和与双重循环暴力求和在边界与内部完全一致', () => {
    const w = 17;
    const h = 13;
    const gray = new Uint8ClampedArray(w * h);
    for (let i = 0; i < gray.length; i++) {
      gray[i] = (i * 37 + 19) % 256;
    }

    const ii = buildIntegralImage(gray, w, h);

    const testRects: Array<[number, number, number, number]> = [
      [0, 0, 0, 0],
      [0, 0, w - 1, h - 1],
      [3, 2, 11, 9],
      [0, 5, 8, 12],
      [14, 0, 16, 7],
    ];

    for (const [x1, y1, x2, y2] of testRects) {
      let brute = 0;
      for (let y = y1; y <= y2; y++) {
        for (let x = x1; x <= x2; x++) {
          brute += gray[y * w + x];
        }
      }
      const res = queryIntegralRect(ii, w, h, x1, y1, x2, y2);
      expect(res.sum).toBe(brute);
      expect(res.D - res.B - res.C + res.A).toBe(brute);
    }
  });

  it('IoU 与贪心 NMS 正确保留最高分框并抑制同类别高重叠冗余框', () => {
    const boxes: NormalizedDetection[] = [
      { id: 'b1', classId: 2, className: 'car', score: 0.95, box_xyxy: [100, 100, 200, 200] },
      { id: 'b2', classId: 2, className: 'car', score: 0.82, box_xyxy: [108, 105, 205, 202] },
      { id: 'b3', classId: 0, className: 'person', score: 0.88, box_xyxy: [104, 102, 202, 198] },
      { id: 'b4', classId: 2, className: 'car', score: 0.25, box_xyxy: [10, 10, 50, 50] },
    ];

    expect(computeIoUXyxy(boxes[0].box_xyxy, boxes[1].box_xyxy)).toBeGreaterThan(0.75);
    const iouParts = computeIoUBreakdownXyxy(boxes[0].box_xyxy, boxes[1].box_xyxy);
    expect(iouParts.intersection).toBeGreaterThan(0);
    expect(iouParts.union).toBeCloseTo(iouParts.areaA + iouParts.areaB - iouParts.intersection, 5);
    expect(iouParts.iou).toBeCloseTo(iouParts.intersection / iouParts.union, 5);

    const { kept, suppressed, trace } = runGreedyNms(boxes, {
      scoreThreshold: 0.4,
      iouThreshold: 0.5,
      classAware: true,
    });

    expect(kept.map((d) => d.id)).toEqual(['b1', 'b3']);
    expect(suppressed.map((d) => d.id)).toEqual(['b2']);
    expect(trace.find((t) => t.boxId === 'b2')?.suppressedById).toBe('b1');
  });

  it('导出资产核验：Mask R-CNN 坐标已转为有效 xyxy 且 FaceNet 距离矩阵对称对角为 0', () => {
    const mrPath = path.join(PUBLIC_ROOT, 'data', 'm4-detection', 'mask_rcnn.json');
    const mr = JSON.parse(fs.readFileSync(mrPath, 'utf-8')) as {
      scenes: Array<{
        imageWidth: number;
        imageHeight: number;
        detections: Array<{ box_xyxy: [number, number, number, number] }>;
      }>;
    };

    expect(mr.scenes.length).toBeGreaterThan(0);
    for (const scene of mr.scenes) {
      for (const det of scene.detections) {
        const [x1, y1, x2, y2] = det.box_xyxy;
        expect(x2).toBeGreaterThan(x1);
        expect(y2).toBeGreaterThan(y1);
        expect(x2).toBeLessThanOrEqual(scene.imageWidth + 1);
        expect(y2).toBeLessThanOrEqual(scene.imageHeight + 1);
      }
    }

    const facePath = path.join(PUBLIC_ROOT, 'data', 'm5-face', 'face_recognition.json');
    const face = JSON.parse(fs.readFileSync(facePath, 'utf-8')) as {
      distanceMatrix: number[][];
    };
    const mat = face.distanceMatrix;
    expect(mat.length).toBeGreaterThanOrEqual(4);
    for (let i = 0; i < mat.length; i++) {
      expect(mat[i][i]).toBe(0);
      for (let j = 0; j < mat.length; j++) {
        expect(mat[i][j]).toBeCloseTo(mat[j][i], 5);
      }
    }
  });
});
