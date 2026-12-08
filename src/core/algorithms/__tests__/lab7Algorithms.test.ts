import fs from 'node:fs';
import path from 'node:path';
import { describe, it, expect } from 'vitest';
import {
  computeLucasKanadeFlow,
  inspectLkPoint,
  buildTemporalDiffRgba,
  flowVectorsToHsvRgba,
  interpolateFlowToHsvRgba,
  buildDirectionWheelRgba,
  rgbaToGray,
  type LkFlowVector,
} from '../opticalFlow';
import {
  runKalman2DTrace,
  generateNoisy2DTrack,
  filterBodyJointTrajectory,
  computeTraceRmse,
  computeJitterRms,
  type BodyJointFrame,
} from '../kalman';
import {
  computeMotAssociation,
  predictNextBoxesConstantVelocity,
  computeBoxIoU,
  cosineDistance,
  scaleDistance,
  buildAppearanceDescriptor,
  type MotBox,
  type MotFrameBox,
  type PredictedTrack,
  type MotDetection,
} from '../motAssociation';

const PUBLIC_ROOT = path.resolve(process.cwd(), 'public');

/**
 * 平滑双方向纹理（保证结构张量满秩），坐标可取任意实数以便构造精确平移。
 * 振幅控制在 0~255 内不触发截断；空间频率取较低值，使中心差分的离散化偏差
 * （2px 位移下约为 2/cos(k_x)）与 8 位量化噪声都足够小。
 */
function smoothTexture(x: number, y: number): number {
  const v =
    128 +
    95 * Math.sin(0.3 * x + 0.4) * Math.cos(0.27 * y + 0.2) +
    30 * Math.sin(0.35 * x - 0.3 * y + 1.1);
  return Math.max(0, Math.min(255, Math.round(v)));
}

function makeShiftedPair(width: number, height: number, dx: number, dy: number) {
  const prev = new Uint8Array(width * height);
  const next = new Uint8Array(width * height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      prev[y * width + x] = smoothTexture(x, y);
      next[y * width + x] = smoothTexture(x - dx, y - dy);
    }
  }
  return { prev, next };
}

describe('上机 7 · L1 光流 / 卡尔曼 / 多目标关联算法核单元测试', () => {
  // ------------------------------------------------------------------
  // Lucas-Kanade 光流
  // ------------------------------------------------------------------
  it('LK 光流：纯向右平移 2px 的纹理图求得平均 u≈+2 且 |v|<0.3', () => {
    const width = 96;
    const height = 64;
    const { prev, next } = makeShiftedPair(width, height, 2, 0);

    const res = computeLucasKanadeFlow(prev, next, width, height, {
      winRadius: 4,
      gridStep: 8,
      minEigThresh: 1,
    });

    const valid = res.vectors.filter((v) => v.valid);
    expect(valid.length).toBeGreaterThan(res.vectors.length * 0.8);

    const meanU = valid.reduce((s, v) => s + v.u, 0) / valid.length;
    const meanAbsV = valid.reduce((s, v) => s + Math.abs(v.v), 0) / valid.length;
    expect(meanU).toBeGreaterThan(1.9);
    expect(meanU).toBeLessThan(2.25);
    expect(meanAbsV).toBeLessThan(0.15);
    expect(res.stats.validCount).toBe(valid.length);
  });

  it('LK 光流：纯平坦纯色图全部被 minEigThresh 判为低纹理平坦区剔除', () => {
    const width = 64;
    const height = 48;
    const prev = new Uint8Array(width * height).fill(128);
    const next = new Uint8Array(width * height).fill(128);

    const res = computeLucasKanadeFlow(prev, next, width, height, {
      winRadius: 3,
      gridStep: 8,
      minEigThresh: 1,
    });

    expect(res.stats.validCount).toBe(0);
    expect(res.stats.rejectedFlat).toBe(res.stats.totalCount);
    expect(res.vectors.every((v) => !v.valid && v.status === 'flat')).toBe(true);
  });

  it('LK 光流：一维垂直边缘（仅 x 方向有梯度）被判为孔径问题剔除', () => {
    const width = 96;
    const height = 48;
    const prev = new Uint8Array(width * height);
    const next = new Uint8Array(width * height);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const v = x < 48 ? 40 : 200;
        prev[y * width + x] = v;
        next[y * width + x] = v;
      }
    }

    const res = computeLucasKanadeFlow(prev, next, width, height, {
      winRadius: 3,
      gridStep: 4,
      minEigThresh: 1,
    });

    expect(res.stats.validCount).toBe(0);
    expect(res.stats.rejectedAperture).toBeGreaterThan(0);
    expect(res.stats.rejectedFlat).toBeGreaterThan(0);
  });

  it('inspectLkPoint：单点白盒数值与结构张量判定自洽', () => {
    const width = 96;
    const height = 64;
    const { prev, next } = makeShiftedPair(width, height, 2, 0);

    const info = inspectLkPoint(prev, next, width, height, 40, 30, 4, 1);
    expect(info.status).toBe('ok');
    expect(info.valid).toBe(true);
    expect(info.pixelCount).toBe(9 * 9);
    expect(info.sxx).toBeGreaterThan(0);
    expect(info.syy).toBeGreaterThan(0);
    expect(info.det).toBeGreaterThan(0);
    expect(info.lambdaMin).toBeGreaterThan(0);
    expect(info.lambdaMax).toBeGreaterThanOrEqual(info.lambdaMin);
    expect(Math.abs(info.u - 2)).toBeLessThan(0.25);
    expect(Math.abs(info.v)).toBeLessThan(0.15);

    const flat = new Uint8Array(width * height).fill(90);
    const flatInfo = inspectLkPoint(flat, flat, width, height, 40, 30, 4, 1);
    expect(flatInfo.valid).toBe(false);
    expect(flatInfo.status).toBe('flat');
    expect(flatInfo.det).toBe(0);
  });

  it('时间差分热力图：变亮像素着红色、变暗像素着青色、未变化像素保持黑色', () => {
    const width = 4;
    const height = 1;
    const prev = new Uint8Array([10, 200, 50, 0]);
    const next = new Uint8Array([100, 20, 50, 0]);

    const rgba = buildTemporalDiffRgba(prev, next, width, height);
    expect(rgba.length).toBe(width * height * 4);
    // 像素 0 变亮 → 红
    expect(rgba[0]).toBeGreaterThan(0);
    expect(rgba[1]).toBe(0);
    expect(rgba[2]).toBe(0);
    // 像素 1 变暗 → 青
    expect(rgba[4]).toBe(0);
    expect(rgba[5]).toBeGreaterThan(0);
    expect(rgba[6]).toBeGreaterThan(0);
    // 像素 2 未变化 → 黑
    expect(rgba[8]).toBe(0);
    expect(rgba[9]).toBe(0);
    expect(rgba[10]).toBe(0);
    expect(rgba[11]).toBe(255);
  });

  it('HSV 着色与方向色轮：块填充、稠密插值与图例尺寸正确', () => {
    const width = 24;
    const height = 16;
    const vectors: LkFlowVector[] = [
      {
        x: 8,
        y: 8,
        u: 3,
        v: 0,
        speed: 3,
        angleDeg: 0,
        valid: true,
        lambdaMin: 10,
        lambdaMax: 20,
        status: 'ok',
      },
      {
        x: 20,
        y: 8,
        u: 0,
        v: 0,
        speed: 0,
        angleDeg: 0,
        valid: false,
        lambdaMin: 0,
        lambdaMax: 0,
        status: 'flat',
      },
    ];

    const block = flowVectorsToHsvRgba(vectors, width, height, 4, 4);
    expect(block.length).toBe(width * height * 4);
    const pValid = (8 * width + 8) * 4;
    expect(block[pValid + 3]).toBe(255);
    expect(block[pValid]).toBeGreaterThan(0);
    // 无效矢量块应保持深色背景
    const pInvalid = (8 * width + 20) * 4;
    expect(block[pInvalid]).toBe(24);
    expect(block[pInvalid + 1]).toBe(28);
    expect(block[pInvalid + 2]).toBe(36);

    const dense = interpolateFlowToHsvRgba(vectors, width, height, 4, 4);
    expect(dense.length).toBe(width * height * 4);
    for (let p = 3; p < dense.length; p += 4) {
      expect(dense[p]).toBe(255);
    }

    const wheel = buildDirectionWheelRgba(21);
    expect(wheel.length).toBe(21 * 21 * 4);
    expect(wheel[3]).toBe(0); // 左上角在圆外 → 透明
    const center = (10 * 21 + 10) * 4;
    expect(wheel[center + 3]).toBe(255);
  });

  it('rgbaToGray：BT.601 亮度换算正确', () => {
    const rgba = new Uint8ClampedArray([255, 0, 0, 255, 0, 255, 0, 255]);
    const gray = rgbaToGray(rgba, 2, 1);
    expect(gray.length).toBe(2);
    expect(gray[0]).toBe(Math.round(0.299 * 255));
    expect(gray[1]).toBe(Math.round(0.587 * 255));
  });

  // ------------------------------------------------------------------
  // 卡尔曼滤波
  // ------------------------------------------------------------------
  it('卡尔曼滤波：带噪观测下滤波 RMSE 显著低于原始观测 RMSE', () => {
    const track = generateNoisy2DTrack({ length: 120, noiseStd: 6, seed: 42 });
    const result = runKalman2DTrace(track.measurements, {
      processNoiseQ: 1,
      measurementNoiseR: 36,
    });
    const { rawRmse, filteredRmse } = computeTraceRmse(result, track.groundTruth);

    expect(rawRmse).toBeGreaterThan(4);
    expect(filteredRmse).toBeLessThan(rawRmse * 0.7);
    expect(result.records.length).toBe(120);
    expect(result.records.every((r) => r.hasMeasurement)).toBe(true);
  });

  it('卡尔曼滤波：遮挡丢帧区间内协方差椭圆单调膨胀，恢复观测后迅速收缩', () => {
    const track = generateNoisy2DTrack({
      length: 80,
      noiseStd: 3,
      dropoutStart: 30,
      dropoutEnd: 41,
      seed: 7,
    });
    const result = runKalman2DTrace(track.measurements, {
      processNoiseQ: 1,
      measurementNoiseR: 9,
    });

    for (let k = 30; k <= 41; k++) {
      expect(result.records[k].hasMeasurement).toBe(false);
      if (k > 30) {
        expect(result.records[k].covRadiusX).toBeGreaterThan(result.records[k - 1].covRadiusX);
      }
    }
    expect(result.records[41].covRadiusX).toBeGreaterThan(result.records[29].covRadiusX * 1.5);
    expect(result.records[45].covRadiusX).toBeLessThan(result.records[41].covRadiusX * 0.6);
    expect(result.records[41].innovationNorm).toBe(0);
  });

  it('卡尔曼滤波：R 远大于 Q 时位置增益变小且轨迹更平滑', () => {
    const track = generateNoisy2DTrack({ length: 100, noiseStd: 8, seed: 11 });
    const trustMeasurement = runKalman2DTrace(track.measurements, {
      processNoiseQ: 20,
      measurementNoiseR: 1,
    });
    const trustModel = runKalman2DTrace(track.measurements, {
      processNoiseQ: 0.01,
      measurementNoiseR: 100,
    });

    const gainA = trustMeasurement.records[40].kalmanGainPos[0];
    const gainB = trustModel.records[40].kalmanGainPos[0];
    expect(gainB).toBeLessThan(gainA);
    expect(gainB).toBeLessThan(0.2);

    const jitterA = computeJitterRms(trustMeasurement.records.map((r) => r.est));
    const jitterB = computeJitterRms(trustModel.records.map((r) => r.est));
    expect(jitterB).toBeLessThan(jitterA);
  });

  it('带噪轨迹生成：同种子完全可复现，遮挡区间返回 null', () => {
    const a = generateNoisy2DTrack({ length: 40, noiseStd: 4, dropoutStart: 10, dropoutEnd: 15, seed: 99 });
    const b = generateNoisy2DTrack({ length: 40, noiseStd: 4, dropoutStart: 10, dropoutEnd: 15, seed: 99 });
    const c = generateNoisy2DTrack({ length: 40, noiseStd: 4, seed: 100 });

    expect(a.groundTruth).toEqual(b.groundTruth);
    expect(a.measurements).toEqual(b.measurements);
    expect(a.measurements).not.toEqual(c.measurements);
    for (let k = 10; k <= 15; k++) {
      expect(a.measurements[k]).toBeNull();
    }
    expect(a.measurements[9]).not.toBeNull();
    expect(a.measurements[16]).not.toBeNull();
  });

  it('真实资产：205 帧人体关节点卡尔曼去抖抖动 RMS 明显下降', () => {
    const assetPath = path.join(PUBLIC_ROOT, 'data', 'm6-video', 'body_joint_kalman.json');
    const asset = JSON.parse(fs.readFileSync(assetPath, 'utf-8')) as {
      width: number;
      height: number;
      frames: BodyJointFrame[];
      jointNames: string[];
    };

    expect(asset.frames.length).toBe(205);
    expect(asset.jointNames.length).toBe(17);
    expect(asset.frames[0].length).toBe(17);

    const confThreshold = 0.15;
    const res = filterBodyJointTrajectory(asset.frames, 9, {
      processNoiseQ: 1,
      measurementNoiseR: 25,
      confThreshold,
    });

    expect(res.series.length).toBe(205);
    expect(res.measuredCount + res.dropoutCount).toBe(205);
    expect(res.rawJitterRms).toBeGreaterThan(0);
    expect(res.filteredJitterRms).toBeLessThan(res.rawJitterRms);
    expect(res.reductionPct).toBeGreaterThan(20);
    expect(Number.isFinite(res.refErrorRms)).toBe(true);

    // 逐帧核对：是否有观测必须与 available / 置信度阈值一致
    res.series.forEach((pt, i) => {
      const row = asset.frames[i][9];
      const expected = row[3] === 1 && row[2] >= confThreshold;
      expect(pt.hasMeasurement).toBe(expected);
    });
  });

  // ------------------------------------------------------------------
  // 多目标关联
  // ------------------------------------------------------------------
  it('MOT 关联：完全重合框代价为 0 且实现 1-to-1 匹配', () => {
    const tracks: PredictedTrack[] = [
      { trackId: 1, box: [10, 10, 50, 50], prevBox: [10, 10, 50, 50], velocity: [0, 0], hasVelocity: false },
      { trackId: 2, box: [100, 20, 140, 90], prevBox: [100, 20, 140, 90], velocity: [0, 0], hasVelocity: false },
    ];
    const dets: MotDetection[] = [
      { box: [100, 20, 140, 90] },
      { box: [10, 10, 50, 50] },
    ];

    const res = computeMotAssociation(tracks, dets, {
      iouWeight: 0.7,
      appearanceWeight: 0.3,
      gateThreshold: 0.6,
    });

    expect(res.matches.length).toBe(2);
    expect(res.unmatchedTracks).toEqual([]);
    expect(res.unmatchedDetections).toEqual([]);
    const byTrack = new Map(res.matches.map((m) => [m.trackId, m]));
    expect(byTrack.get(1)?.detIdx).toBe(1);
    expect(byTrack.get(2)?.detIdx).toBe(0);
    expect(byTrack.get(1)?.iou).toBeCloseTo(1, 6);
    expect(byTrack.get(1)?.cost).toBeCloseTo(0, 6);
    expect(byTrack.get(2)?.cost).toBeCloseTo(0, 6);
  });

  it('MOT 关联：超过门控阈值的远距离目标被拒配并落入未匹配集合', () => {
    const tracks: PredictedTrack[] = [
      { trackId: 7, box: [0, 0, 20, 20], prevBox: [0, 0, 20, 20], velocity: [0, 0], hasVelocity: false },
    ];
    const dets: MotDetection[] = [{ box: [200, 200, 220, 220] }];

    const res = computeMotAssociation(tracks, dets, {
      iouWeight: 0.7,
      appearanceWeight: 0.3,
      gateThreshold: 0.3,
    });

    expect(res.matches.length).toBe(0);
    expect(res.unmatchedTracks).toEqual([7]);
    expect(res.unmatchedDetections).toEqual([0]);
    expect(res.gatedPairs.length).toBe(1);
    expect(res.gatedPairs[0].cost).toBeGreaterThan(0.3);
    expect(res.iouMatrix[0][0]).toBe(0);
  });

  it('常速度外推：两帧位移被正确外推，缺少前帧记录的轨迹不外推', () => {
    const prev: MotFrameBox[] = [
      [1, 10, 10, 30, 40],
      [2, 200, 100, 240, 180],
    ];
    const prevPrev: MotFrameBox[] = [[1, 6, 8, 26, 38]];

    const predicted = predictNextBoxesConstantVelocity(prev, prevPrev);
    expect(predicted.length).toBe(2);

    const t1 = predicted.find((t) => t.trackId === 1)!;
    expect(t1.hasVelocity).toBe(true);
    expect(t1.velocity).toEqual([4, 2]);
    expect(t1.box).toEqual([14, 12, 34, 42]);

    const t2 = predicted.find((t) => t.trackId === 2)!;
    expect(t2.hasVelocity).toBe(false);
    expect(t2.velocity).toEqual([0, 0]);
    expect(t2.box).toEqual([200, 100, 240, 180]);
  });

  it('匈牙利指派：匹配总代价等于门控内所有指派方案的最小值', () => {
    const tracks: PredictedTrack[] = [
      { trackId: 1, box: [0, 0, 40, 80], prevBox: [0, 0, 40, 80], velocity: [0, 0], hasVelocity: false },
      { trackId: 2, box: [30, 10, 70, 90], prevBox: [30, 10, 70, 90], velocity: [0, 0], hasVelocity: false },
      { trackId: 3, box: [90, 20, 130, 100], prevBox: [90, 20, 130, 100], velocity: [0, 0], hasVelocity: false },
    ];
    const dets: MotDetection[] = [
      { box: [4, 2, 44, 82] },
      { box: [34, 14, 74, 94] },
      { box: [86, 24, 126, 104] },
      { box: [400, 400, 440, 480] },
    ];
    const gate = 0.75;

    const res = computeMotAssociation(tracks, dets, {
      iouWeight: 0.6,
      appearanceWeight: 0.4,
      gateThreshold: gate,
    });

    // 暴力枚举所有单射指派，求门控内最小总代价
    let best = Number.POSITIVE_INFINITY;
    const used = new Array(dets.length).fill(false);
    const dfs = (row: number, acc: number) => {
      if (acc >= best) return;
      if (row === tracks.length) {
        best = acc;
        return;
      }
      for (let j = 0; j < dets.length; j++) {
        if (used[j]) continue;
        const c = res.costMatrix[row][j];
        if (c > gate) continue;
        used[j] = true;
        dfs(row + 1, acc + c);
        used[j] = false;
      }
    };
    dfs(0, 0);

    const matchedTotal = res.matches.reduce((s, m) => s + m.cost, 0);
    expect(res.matches.length).toBe(3);
    expect(matchedTotal).toBeCloseTo(best, 9);
    expect(res.unmatchedDetections).toEqual([3]);
  });

  it('IoU / 余弦距离 / 尺度距离与外观描述子基础算子正确', () => {
    expect(computeBoxIoU([0, 0, 10, 10], [0, 0, 10, 10])).toBeCloseTo(1, 9);
    expect(computeBoxIoU([0, 0, 10, 10], [20, 20, 30, 30])).toBe(0);
    expect(computeBoxIoU([0, 0, 10, 10], [5, 0, 15, 10])).toBeCloseTo(1 / 3, 6);

    expect(cosineDistance([1, 0], [1, 0])).toBeCloseTo(0, 9);
    expect(cosineDistance([1, 0], [0, 1])).toBeCloseTo(0.5, 9);
    expect(cosineDistance([1, 0], [-1, 0])).toBeCloseTo(1, 9);

    expect(scaleDistance([0, 0, 10, 10], [0, 0, 10, 10])).toBeCloseTo(0, 9);
    expect(scaleDistance([0, 0, 10, 10], [0, 0, 20, 20])).toBeGreaterThan(0);

    // 外观描述子：左半红、右半蓝的两块区域应给出不同的直方图
    const w = 20;
    const h = 20;
    const rgba = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const p = (y * w + x) * 4;
        rgba[p] = x < 10 ? 255 : 0;
        rgba[p + 1] = 0;
        rgba[p + 2] = x < 10 ? 0 : 255;
        rgba[p + 3] = 255;
      }
    }
    const redDesc = buildAppearanceDescriptor(rgba, w, h, [0, 0, 10, 20]);
    const blueDesc = buildAppearanceDescriptor(rgba, w, h, [10, 0, 20, 20]);
    expect(redDesc.length).toBe(64);
    expect(cosineDistance(redDesc, redDesc)).toBeCloseTo(0, 9);
    expect(cosineDistance(redDesc, blueDesc)).toBeGreaterThan(0.4);
  });

  it('真实资产：DeepSORT 轨迹帧索引为 0 起始且预汇总与明细一致', () => {
    const assetPath = path.join(PUBLIC_ROOT, 'data', 'm6-video', 'deepsort_tracks.json');
    const asset = JSON.parse(fs.readFileSync(assetPath, 'utf-8')) as {
      width: number;
      height: number;
      totalFrames: number;
      videoUrl: string;
      frames: Record<string, Array<[number, number, number, number, number]>>;
      tracksSummary: Array<{
        trackId: number;
        startFrame: number;
        endFrame: number;
        frameCount: number;
        avgSpeedPx: number;
      }>;
    };

    expect(asset.width).toBe(768);
    expect(asset.height).toBe(576);
    expect(asset.totalFrames).toBe(795);
    expect(asset.videoUrl.endsWith('.mp4')).toBe(true);
    expect(asset.tracksSummary.length).toBe(31);

    const keys = Object.keys(asset.frames).map(Number);
    expect(Math.min(...keys)).toBeGreaterThanOrEqual(0);
    expect(Math.max(...keys)).toBeLessThan(asset.totalFrames);

    // 逐轨迹核对面数与起止帧
    const perTrack = new Map<number, number[]>();
    for (const key of keys) {
      for (const row of asset.frames[key]) {
        const list = perTrack.get(row[0]);
        if (list) list.push(Number(key));
        else perTrack.set(row[0], [Number(key)]);
      }
    }
    for (const summary of asset.tracksSummary) {
      const framesOfTrack = perTrack.get(summary.trackId)!;
      expect(framesOfTrack.length).toBe(summary.frameCount);
      expect(Math.min(...framesOfTrack)).toBe(summary.startFrame);
      expect(Math.max(...framesOfTrack)).toBe(summary.endFrame);
      expect(summary.avgSpeedPx).toBeGreaterThanOrEqual(0);
    }
  });

  it('真实资产：相邻两帧外推预测框与当前帧检测可完成合理关联', () => {
    const assetPath = path.join(PUBLIC_ROOT, 'data', 'm6-video', 'deepsort_tracks.json');
    const asset = JSON.parse(fs.readFileSync(assetPath, 'utf-8')) as {
      frames: Record<string, Array<[number, number, number, number, number]>>;
    };

    const frameIdx = 200;
    const prev = asset.frames[String(frameIdx - 1)] as MotFrameBox[];
    const prevPrev = asset.frames[String(frameIdx - 2)] as MotFrameBox[];
    const current = asset.frames[String(frameIdx)] as MotFrameBox[];
    expect(prev.length).toBeGreaterThan(0);
    expect(current.length).toBeGreaterThan(0);

    const predicted = predictNextBoxesConstantVelocity(prev, prevPrev);
    const dets: MotDetection[] = current.map((row) => ({
      box: [row[1], row[2], row[3], row[4]] as MotBox,
    }));

    const res = computeMotAssociation(predicted, dets, {
      iouWeight: 0.7,
      appearanceWeight: 0.3,
      gateThreshold: 0.7,
    });

    expect(res.matches.length).toBeGreaterThan(0);
    expect(res.matches.length).toBeLessThanOrEqual(Math.min(predicted.length, dets.length));
    for (const m of res.matches) {
      expect(m.cost).toBeLessThanOrEqual(0.7);
      expect(m.iou).toBeGreaterThanOrEqual(0);
      expect(m.iou).toBeLessThanOrEqual(1);
    }
    expect(res.matches.length + res.unmatchedTracks.length).toBe(predicted.length);
    expect(res.matches.length + res.unmatchedDetections.length).toBe(dets.length);
  });
});
