import { describe, it, expect } from 'vitest';
import {
  rgbaToGrayscale,
  buildAffineMatrix2x3,
  invertAffine2x3,
  warpAffineRgba,
  blendImagesRgba,
  traceAffineBackwardPixel,
} from '../imageOps';
import {
  KERNEL_PRESETS,
  computeGradientFields,
  inspectConvolutionWindow,
} from '../convolution';
import {
  solveHomography4Pt,
  projectPointHomography,
  runRansacHomography,
} from '../ransac';
import { inspectCannyPixel, runCanny5Steps } from '../canny';
import {
  runMeanShift2D,
  runSlicSuperpixels,
  runKMeans2DTrace,
} from '../clustering';
import { computeTransposedConv2D } from '../deconv';

describe('L1 核心视觉算子单元测试', () => {
  it('rgbaToGrayscale 与双图 Alpha 融合计算准确', () => {
    const rgbaA = new Uint8ClampedArray([100, 150, 200, 255]);
    const gray = rgbaToGrayscale(rgbaA, 1, 1);
    expect(gray[0]).toBe(Math.round(0.299 * 100 + 0.587 * 150 + 0.114 * 200));

    const rgbaB = new Uint8ClampedArray([200, 50, 0, 255]);
    const blended = blendImagesRgba(rgbaA, 1, 1, rgbaB, 1, 1, 0.25);
    expect(blended[0]).toBe(Math.round(100 * 0.25 + 200 * 0.75));
    expect(blended[1]).toBe(Math.round(150 * 0.25 + 50 * 0.75));
  });

  it('2x3 仿射矩阵求逆与恒等重映射保持原图', () => {
    const m = buildAffineMatrix2x3({
      tx: 12,
      ty: -8,
      angleDeg: 30,
      scale: 1.2,
      shearX: 0.1,
      cx: 16,
      cy: 16,
    });
    const inv = invertAffine2x3(m);
    expect(inv).not.toBeNull();
    if (inv) {
      // 验证 M * inv(M) ≈ I
      const p00 = m[0][0] * inv[0][0] + m[0][1] * inv[1][0];
      const p11 = m[1][0] * inv[0][1] + m[1][1] * inv[1][1];
      expect(p00).toBeCloseTo(1, 5);
      expect(p11).toBeCloseTo(1, 5);
    }

    const identity = buildAffineMatrix2x3({ tx: 0, ty: 0, angleDeg: 0, scale: 1, shearX: 0 });
    const src = new Uint8ClampedArray(4 * 4 * 4).fill(180);
    const out = warpAffineRgba(src, 4, 4, identity);
    expect(out[(1 * 4 + 1) * 4]).toBe(180);
  });

  it('Sobel 垂直阶跃边缘梯度与局部卷积窗口乘加展开一致', () => {
    const w = 6;
    const h = 6;
    const gray = new Uint8ClampedArray(w * h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        gray[y * w + x] = x < 3 ? 20 : 220;
      }
    }

    const { gx, gy, magnitude } = computeGradientFields(gray, w, h, 'sobel');
    const centerIdx = 2 * w + 2;
    expect(gx[centerIdx]).toBeGreaterThan(300);
    expect(Math.abs(gy[centerIdx])).toBe(0);
    expect(magnitude[centerIdx]).toBeCloseTo(gx[centerIdx], 3);

    const insp = inspectConvolutionWindow(
      gray,
      w,
      h,
      2,
      2,
      KERNEL_PRESETS.sobel.weights,
      1,
      false,
    );
    expect(insp.rawSum).toBe(gx[centerIdx]);
  });

  it('4 点单应矩阵求解与 RANSAC 能准确分离内点与异常外点', () => {
    // 构造真实平移+微缩放变换 u = x + 30, v = y - 12
    const matches = [];
    for (let i = 0; i < 16; i++) {
      const x = 20 + (i % 4) * 40;
      const y = 30 + Math.floor(i / 4) * 35;
      matches.push({
        id: i,
        pt2: [x, y] as [number, number],
        pt1: [x + 30, y - 12] as [number, number],
        ratio: 0.42,
      });
    }
    // 注入 4 个离群外点
    for (let j = 0; j < 4; j++) {
      matches.push({
        id: 100 + j,
        pt2: [50 + j * 20, 60] as [number, number],
        pt1: [240 - j * 30, 190] as [number, number],
        ratio: 0.72,
      });
    }

    const H = solveHomography4Pt([
      { src: matches[0].pt2, dst: matches[0].pt1 },
      { src: matches[3].pt2, dst: matches[3].pt1 },
      { src: matches[12].pt2, dst: matches[12].pt1 },
      { src: matches[15].pt2, dst: matches[15].pt1 },
    ]);
    expect(H).not.toBeNull();
    if (H) {
      const proj = projectPointHomography(H, [100, 100]);
      expect(proj?.[0]).toBeCloseTo(130, 3);
      expect(proj?.[1]).toBeCloseTo(88, 3);
    }

    const res = runRansacHomography(matches, { iterations: 30, reprojThreshold: 2.5, seed: 7 });
    expect(res.bestInlierIds.length).toBe(16);
    expect(res.bestInlierIds).not.toContain(100);
  });

  it('Canny 5 步流水线输出强边缘、弱连接与抑制分类', () => {
    const w = 24;
    const h = 24;
    const rgba = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const v = x >= 6 && x <= 17 && y >= 6 && y <= 17 ? 240 : 15;
        const o = (y * w + x) * 4;
        rgba[o] = v;
        rgba[o + 1] = v;
        rgba[o + 2] = v;
        rgba[o + 3] = 255;
      }
    }
    const res = runCanny5Steps(rgba, w, h, { sigma: 1.0, lowThreshold: 25, highThreshold: 70 });
    expect(res.counts.strong).toBeGreaterThan(10);
    expect(res.nms.length).toBe(w * h);
    expect(res.edgeParent.length).toBe(w * h);
    expect(res.edgeHop.length).toBe(w * h);

    let strongestIdx = 0;
    for (let i = 1; i < res.nms.length; i++) {
      if (res.nms[i] > res.nms[strongestIdx]) strongestIdx = i;
    }
    const insp = inspectCannyPixel(res, rgba, strongestIdx % w, Math.floor(strongestIdx / w));
    expect(insp.magnitude).toBeCloseTo(res.gradMag[strongestIdx], 5);
    expect(insp.nmsNeighbors.length).toBe(2);
    expect(insp.edgeClass).toBeGreaterThanOrEqual(0);
  });

  it('Mean Shift 2D、K-Means 轨迹与 SLIC 超像素收敛正确', () => {
    const pts = [
      { x: 40, y: 40 },
      { x: 44, y: 42 },
      { x: 38, y: 45 },
      { x: 200, y: 180 },
      { x: 205, y: 176 },
      { x: 198, y: 184 },
    ];
    const ms = runMeanShift2D(pts, 45, 20);
    expect(ms.centers.length).toBe(2);
    expect(ms.labels[0]).toBe(ms.labels[1]);
    expect(ms.labels[0]).not.toBe(ms.labels[3]);

    const km = runKMeans2DTrace(pts, 2, 8, 42);
    expect(km.length).toBeGreaterThan(0);
    expect(km[km.length - 1].centers.length).toBe(2);

    const w = 32;
    const h = 32;
    const rgba = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      const x = i % w;
      rgba[i * 4] = x < 16 ? 220 : 30;
      rgba[i * 4 + 1] = x < 16 ? 40 : 200;
      rgba[i * 4 + 2] = 80;
      rgba[i * 4 + 3] = 255;
    }
    const slic = runSlicSuperpixels(rgba, w, h, { K: 16, compactness: 20, iterations: 4 });
    expect(slic.superpixelCount).toBeGreaterThan(4);
    expect(slic.segmentedRgba.length).toBe(w * h * 4);
  });

  it('转置卷积步长与重叠累加维度及数值严格匹配理论公式', () => {
    const input = [
      [1, 2],
      [3, 4],
    ];
    const kernel = [
      [1, 1],
      [1, 1],
    ];
    // stride = 1, 2x2 输入 + 2x2 全1核 -> 3x3 输出, 中心 (1,1) 四次重叠和为 1+2+3+4 = 10
    const res1 = computeTransposedConv2D(input, kernel, 1);
    expect(res1.outRows).toBe(3);
    expect(res1.outCols).toBe(3);
    expect(res1.finalGrid[1][1]).toBe(10);
    expect(res1.overlapCountGrid[1][1]).toBe(4);

    // stride = 2 -> (2-1)*2 + 2 = 4x4 无重叠输出
    const res2 = computeTransposedConv2D(input, kernel, 2);
    expect(res2.outRows).toBe(4);
    expect(res2.outCols).toBe(4);
    expect(res2.overlapCountGrid[1][1]).toBe(1);
  });

  it('traceAffineBackwardPixel 逆映射坐标、双线性权重与越界判定精确', () => {
    const w = 8;
    const h = 8;
    // 线性渐变灰度，便于精确核对采样值
    const gray = new Uint8ClampedArray(w * h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        gray[y * w + x] = x + y * 10;
      }
    }

    // 1) 单位矩阵：逆映射回原坐标，落点为整数时精确取该像素
    const identity = buildAffineMatrix2x3({ tx: 0, ty: 0, angleDeg: 0, scale: 1, shearX: 0 });
    const tId = traceAffineBackwardPixel(3, 2, identity, gray, w, h);
    expect(tId).not.toBeNull();
    if (tId) {
      expect(tId.srcX).toBeCloseTo(3, 6);
      expect(tId.srcY).toBeCloseTo(2, 6);
      expect(tId.outOfBounds).toBe(false);
      expect(tId.interpolated).toBe(gray[2 * w + 3]);
      // 双线性可分离权重和为 1
      expect(tId.weights.wx0 + tId.weights.wx1).toBeCloseTo(1, 6);
      expect(tId.weights.wy0 + tId.weights.wy1).toBeCloseTo(1, 6);
      const cornerSum = tId.neighbors.reduce((s, n) => s + n.weight, 0);
      expect(cornerSum).toBeCloseTo(1, 6);
    }

    // 2) 纯整数平移 (+3, +5)：dst(5,6) 逆映射回 src(2,1)，精确取该像素
    const translate = buildAffineMatrix2x3({ tx: 3, ty: 5, angleDeg: 0, scale: 1, shearX: 0 });
    const tTr = traceAffineBackwardPixel(5, 6, translate, gray, w, h);
    expect(tTr).not.toBeNull();
    if (tTr) {
      expect(tTr.srcX).toBeCloseTo(2, 6);
      expect(tTr.srcY).toBeCloseTo(1, 6);
      expect(tTr.interpolated).toBe(gray[1 * w + 2]);
    }

    // 3) 半像素偏移：双线性应落在两邻域像素的算术均值附近
    const halfShift = buildAffineMatrix2x3({ tx: 0.5, ty: 0, angleDeg: 0, scale: 1, shearX: 0 });
    const tHalf = traceAffineBackwardPixel(4, 3, halfShift, gray, w, h);
    expect(tHalf).not.toBeNull();
    if (tHalf) {
      expect(tHalf.srcX).toBeCloseTo(3.5, 6);
      const avg = (gray[3 * w + 3] + gray[3 * w + 4]) / 2;
      expect(tHalf.interpolated).toBeCloseTo(avg, 4);
    }

    // 4) 越界判定：正平移使高列 dst 逆映射到负源坐标
    const pushRight = buildAffineMatrix2x3({ tx: 6, ty: 0, angleDeg: 0, scale: 1, shearX: 0 });
    const tOob = traceAffineBackwardPixel(1, 1, pushRight, gray, w, h);
    expect(tOob).not.toBeNull();
    if (tOob) {
      expect(tOob.srcX).toBeCloseTo(-5, 6);
      expect(tOob.outOfBounds).toBe(true);
    }

    // 5) 90° 旋转：绕中心逆变换后仍为有效内部坐标，权重和恒为 1
    const rot = buildAffineMatrix2x3({ tx: 0, ty: 0, angleDeg: 90, scale: 1, shearX: 0, cx: w / 2, cy: h / 2 });
    const tRot = traceAffineBackwardPixel(2, 5, rot, gray, w, h);
    expect(tRot).not.toBeNull();
    if (tRot) {
      const cornerSum = tRot.neighbors.reduce((s, n) => s + n.weight, 0);
      expect(cornerSum).toBeCloseTo(1, 6);
    }
  });
});
