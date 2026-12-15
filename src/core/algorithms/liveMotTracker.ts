/**
 * M06 实时实战 · L2 在线 DeepSORT 多目标跟踪器
 *
 * 严格复用本项目已有的 L1 关联引擎：
 * - `computeMotAssociation`（联合代价矩阵 + 门控 + 匈牙利匹配）
 * - `buildAppearanceDescriptor`（64 维 RGB 归一化外观直方图）
 * 不重复实现匈牙利算法与外观特征提取。
 *
 * 与离线版 DeepSortMotLab 的区别：这里的每条 Track 拥有独立常速度卡尔曼状态，
 * 支持丢失保活（max_age）、转正确认（min_hits）与历史尾迹（trail）。
 */
import {
  buildAppearanceDescriptor,
  computeMotAssociation,
  type MotAssociationResult,
  type MotBox,
  type MotDetection,
  type PredictedTrack,
} from './motAssociation';
import { PointKalmanFilter } from './liveActionEngine';

// ---------------------------------------------------------------------
// 配置与数据结构
// ---------------------------------------------------------------------
export interface OnlineMotOptions {
  /** IoU 权重 λ，默认 0.65 */
  iouWeight: number;
  /** 外观权重 1-λ，默认 0.35 */
  appearanceWeight: number;
  /** 门控阈值 τ_gate，默认 0.72 */
  gateThreshold: number;
  /** 丢失保活最大帧数 max_age，默认 18 */
  maxAge: number;
  /** 转正确认最小命中帧数 min_hits，默认 2 */
  minHits: number;
  /** 历史尾迹最大点数，默认 40 */
  trailLen: number;
  /** 卡尔曼过程噪声强度 Q（可选，默认 1.5） */
  processNoiseQ?: number;
  /** 卡尔曼观测噪声方差 R（可选，默认 4） */
  measurementNoiseR?: number;
}

/** 方案指定的默认配置 */
export const DEFAULT_ONLINE_MOT_OPTIONS: OnlineMotOptions = {
  iouWeight: 0.65,
  appearanceWeight: 0.35,
  gateThreshold: 0.72,
  maxAge: 18,
  minHits: 2,
  trailLen: 40,
};

export type TrackState = 'tentative' | 'confirmed' | 'lost';

/** 实时检测输入（来自 MediaPipe ObjectDetector） */
export interface LiveDetection {
  box: MotBox;
  className: string;
  score: number;
  feature?: number[];
}

export interface OnlineTrack {
  trackId: number;
  className: string;
  score: number;
  state: TrackState;
  /** 当前后验 / 外推框 */
  box: MotBox;
  /** 本帧 Predict 得到的青色虚线框 */
  predictedBox: MotBox;
  /** 中心位移速度（像素/帧） */
  velocity: [number, number];
  /** 64 维外观特征（EMA 更新后 L2 归一化） */
  feature?: number[];
  hits: number;
  missedFrames: number;
  age: number;
  /** 历史中心点尾迹 */
  trail: Array<[number, number]>;
}

export interface OnlineMotStats {
  /** 累计创建过的 Track 数量 */
  totalCreated: number;
  /** 当前 confirmed 轨迹数 */
  confirmedCount: number;
  /** 当前 lost 保活轨迹数 */
  lostCount: number;
  /** 本帧成功匹配数 */
  matchedCount: number;
}

export interface OnlineMotUpdateResult {
  /** 当前存活全部轨迹（含 tentative / confirmed / lost） */
  tracks: OnlineTrack[];
  confirmedTracks: OnlineTrack[];
  lostTracks: OnlineTrack[];
  /** 供 MatrixHeatmap 展示行标签 `ID k` */
  predictedTracks: PredictedTrack[];
  /** 供 MatrixHeatmap 展示列标签 `Det #j` */
  detections: MotDetection[];
  /** 实时联合代价矩阵 / 匹配 / 门控拒配 */
  association: MotAssociationResult;
  stats: OnlineMotStats;
}

/** 外观特征直方图 bins（4³ = 64 维） */
const APPEARANCE_BINS = 4;

/** 宽高 EMA 平滑系数（新观测占比） */
const SIZE_EMA = 0.25;

/** 内部 Track 结构（携带卡尔曼状态） */
interface InternalTrack extends OnlineTrack {
  filter: PointKalmanFilter;
  width: number;
  height: number;
  hasVelocity: boolean;
}

function boxFromCenter(cx: number, cy: number, w: number, h: number): MotBox {
  return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2];
}

function boxCenter(box: MotBox): [number, number] {
  return [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2];
}

/** L2 归一化（零向量原样返回） */
function l2Normalize(v: number[]): number[] {
  let norm = 0;
  for (const x of v) norm += x * x;
  norm = Math.sqrt(norm);
  if (norm < 1e-9) return v;
  return v.map((x) => x / norm);
}

/**
 * 在线 DeepSORT 跟踪器
 * 每帧执行：卡尔曼 Predict → 外观特征提取 → 联合代价 + 匈牙利匹配 →
 * Update / 保活 / 新生 三分支状态机。
 */
export class OnlineDeepSortTracker {
  private tracks: InternalTrack[] = [];
  private nextId = 1;
  private totalCreated = 0;
  private options: OnlineMotOptions;

  constructor(options: Partial<OnlineMotOptions> = {}) {
    this.options = { ...DEFAULT_ONLINE_MOT_OPTIONS, ...options };
  }

  /** 运行中动态调整超参数（不重置已有轨迹） */
  setOptions(options: Partial<OnlineMotOptions>): void {
    this.options = { ...this.options, ...options };
  }

  getOptions(): OnlineMotOptions {
    return { ...this.options };
  }

  /** 清空全部轨迹并重新从 ID 1 开始编号 */
  reset(): void {
    this.tracks = [];
    this.nextId = 1;
    this.totalCreated = 0;
  }

  /**
   * 推进一帧。
   * @param detections 当前帧检测框
   * @param frameRgba 可选 RGBA 帧缓冲，提供时为每个检测框提取外观直方图
   * @param width 帧宽（像素）
   * @param height 帧高（像素）
   */
  update(
    detections: LiveDetection[],
    frameRgba?: Uint8ClampedArray | Uint8Array,
    width = 0,
    height = 0,
  ): OnlineMotUpdateResult {
    const opts = this.options;
    const q = opts.processNoiseQ ?? 1.5;
    const r = opts.measurementNoiseR ?? 4;

    // ---- Step 1：所有存活 Track 执行卡尔曼 Predict ----
    for (const t of this.tracks) {
      t.age++;
      if (t.filter.initialized) {
        t.filter.predict(1, q);
        const pos = t.filter.position;
        t.velocity = t.filter.velocity;
        t.predictedBox = boxFromCenter(pos.x, pos.y, t.width, t.height);
      } else {
        t.predictedBox = [...t.box] as MotBox;
      }
    }

    const predictedTracks: PredictedTrack[] = this.tracks.map((t) => ({
      trackId: t.trackId,
      box: t.predictedBox,
      prevBox: t.box,
      velocity: t.velocity,
      hasVelocity: t.hasVelocity,
      feature: t.feature,
    }));

    // ---- Step 2：过滤退化检测框并提取外观特征 ----
    const validDetections = detections.filter(
      (d) =>
        d.box.every((v) => Number.isFinite(v)) &&
        d.box[2] - d.box[0] > 1e-3 &&
        d.box[3] - d.box[1] > 1e-3,
    );
    const motDetections: MotDetection[] = validDetections.map((d) => {
      let feature = d.feature;
      if (!feature && frameRgba && width > 0 && height > 0) {
        feature = buildAppearanceDescriptor(frameRgba, width, height, d.box, APPEARANCE_BINS);
      }
      return { box: d.box, feature, score: d.score };
    });

    // ---- Step 3：联合代价矩阵 + 门控 + 匈牙利匹配（复用 L1 引擎）----
    const association = computeMotAssociation(predictedTracks, motDetections, {
      iouWeight: opts.iouWeight,
      appearanceWeight: opts.appearanceWeight,
      gateThreshold: opts.gateThreshold,
    });

    const trackById = new Map<number, InternalTrack>();
    for (const t of this.tracks) trackById.set(t.trackId, t);
    const matchedIds = new Set<number>();

    // ---- Step 4：匹配成功的 Track 执行卡尔曼 Update ----
    for (const m of association.matches) {
      const track = trackById.get(m.trackId);
      const det = motDetections[m.detIdx];
      const srcDet = validDetections[m.detIdx];
      if (!track || !det || !srcDet) continue;
      matchedIds.add(track.trackId);

      const [cx, cy] = boxCenter(det.box);
      const detW = Math.max(1e-3, det.box[2] - det.box[0]);
      const detH = Math.max(1e-3, det.box[3] - det.box[1]);

      if (!track.filter.initialized) {
        track.filter.init(cx, cy);
        track.width = detW;
        track.height = detH;
      } else {
        track.filter.update(cx, cy, r);
        track.width = (1 - SIZE_EMA) * track.width + SIZE_EMA * detW;
        track.height = (1 - SIZE_EMA) * track.height + SIZE_EMA * detH;
      }

      const pos = track.filter.position;
      track.velocity = track.filter.velocity;
      track.hasVelocity = true;
      track.box = boxFromCenter(pos.x, pos.y, track.width, track.height);
      track.predictedBox = boxFromCenter(
        boxCenter(track.predictedBox)[0],
        boxCenter(track.predictedBox)[1],
        track.width,
        track.height,
      );

      // 外观特征 EMA 更新并重新 L2 归一化
      if (det.feature) {
        if (track.feature && track.feature.length === det.feature.length) {
          track.feature = l2Normalize(
            track.feature.map((v, i) => 0.8 * v + 0.2 * det.feature![i]),
          );
        } else {
          track.feature = l2Normalize(det.feature);
        }
      }

      track.className = srcDet.className;
      track.score = srcDet.score;
      track.hits++;
      track.missedFrames = 0;
      if (track.hits >= opts.minHits) track.state = 'confirmed';

      // 追加中心点至尾迹并裁断长度
      track.trail.push([pos.x, pos.y]);
      while (track.trail.length > opts.trailLen) track.trail.shift();
    }

    // ---- Step 5：未匹配 Track 进入丢失保活 ----
    const survivors: InternalTrack[] = [];
    for (const t of this.tracks) {
      if (matchedIds.has(t.trackId)) {
        survivors.push(t);
        continue;
      }
      t.missedFrames++;
      // tentative 阶段即丢帧直接淘汰；超过 maxAge 也淘汰
      if (t.state === 'tentative' || t.missedFrames > opts.maxAge) continue;

      // 若传入画幅尺寸且外推框已完全离开画布边界，提前淘汰不再保留画面外幽灵保活框
      if (
        width > 0 &&
        height > 0 &&
        (t.predictedBox[2] < 0 ||
          t.predictedBox[0] > width ||
          t.predictedBox[3] < 0 ||
          t.predictedBox[1] > height)
      ) {
        continue;
      }

      t.state = 'lost';
      // 继续以预测框外推，支持遮挡保活
      t.box = [...t.predictedBox] as MotBox;
      const [px, py] = boxCenter(t.predictedBox);
      t.trail.push([px, py]);
      while (t.trail.length > opts.trailLen) t.trail.shift();
      survivors.push(t);
    }
    this.tracks = survivors;

    // ---- Step 6：未匹配检测诞生新 tentative Track ----
    for (const detIdx of association.unmatchedDetections) {
      const det = motDetections[detIdx];
      const srcDet = validDetections[detIdx];
      if (!det || !srcDet) continue;
      const [cx, cy] = boxCenter(det.box);
      const w = Math.max(1e-3, det.box[2] - det.box[0]);
      const h = Math.max(1e-3, det.box[3] - det.box[1]);
      const filter = new PointKalmanFilter();
      filter.init(cx, cy);
      this.tracks.push({
        trackId: this.nextId++,
        className: srcDet.className,
        score: srcDet.score,
        state: 'tentative',
        box: boxFromCenter(cx, cy, w, h),
        predictedBox: boxFromCenter(cx, cy, w, h),
        velocity: [0, 0],
        feature: det.feature ? l2Normalize(det.feature) : undefined,
        hits: 1,
        missedFrames: 0,
        age: 1,
        trail: [[cx, cy]],
        filter,
        width: w,
        height: h,
        hasVelocity: false,
      });
      this.totalCreated++;
    }

    const tracks = this.tracks.map((t) => this.toPublicTrack(t));
    return {
      tracks,
      confirmedTracks: tracks.filter((t) => t.state === 'confirmed'),
      lostTracks: tracks.filter((t) => t.state === 'lost'),
      predictedTracks,
      detections: motDetections,
      association,
      stats: {
        totalCreated: this.totalCreated,
        confirmedCount: tracks.filter((t) => t.state === 'confirmed').length,
        lostCount: tracks.filter((t) => t.state === 'lost').length,
        matchedCount: association.matches.length,
      },
    };
  }

  /** 剥离内部卡尔曼状态，输出只读 Track 视图 */
  private toPublicTrack(t: InternalTrack): OnlineTrack {
    return {
      trackId: t.trackId,
      className: t.className,
      score: t.score,
      state: t.state,
      box: [...t.box] as MotBox,
      predictedBox: [...t.predictedBox] as MotBox,
      velocity: [...t.velocity] as [number, number],
      feature: t.feature,
      hits: t.hits,
      missedFrames: t.missedFrames,
      age: t.age,
      trail: t.trail.map((p) => [p[0], p[1]] as [number, number]),
    };
  }
}
