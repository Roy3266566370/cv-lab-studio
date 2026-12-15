/**
 * M06 实时实战 · MediaPipe 离线运行时封装
 *
 * 护栏：
 * 1. 全部模型与 WASM 路径通过 `resolveAssetUrl('models/mediapipe/...')` 加载，零外网 CDN 请求；
 * 2. 通过动态 `import('@mediapipe/tasks-vision')` 懒加载，不影响首页与其他实验页首屏；
 * 3. 视频模式时间戳严格单调递增（`Math.max(lastTs + 1, Math.round(performance.now()))`），
 *    避免切视频 / 循环播放 / 暂停恢复时 MediaPipe 抛错中断推理循环；
 * 4. GPU 优先，失败自动降级 CPU，并对外暴露实际后端。
 */
import { resolveAssetUrl } from '../assetLoader';
import type { PoseLandmark2D } from './liveActionEngine';
import type { MotBox } from './motAssociation';

// ---------------------------------------------------------------------
// 类型定义
// ---------------------------------------------------------------------
export type VisionBackend = 'WebGL GPU' | 'WASM CPU';
export type VisionRunningMode = 'IMAGE' | 'VIDEO';

/** 加载阶段回调（用于在 UI 上展示中文加载进度） */
export type VisionStageCallback = (message: string) => void;

export interface LivePoseResult {
  /** 每个人的 33 点归一化关键点 */
  poses: PoseLandmark2D[][];
  /** 本次推理耗时（ms） */
  inferenceMs: number;
}

export interface LiveObjectDetection {
  /** [x1, y1, x2, y2] 像素坐标 */
  box: MotBox;
  className: string;
  score: number;
}

export interface LiveDetectionResult {
  detections: LiveObjectDetection[];
  inferenceMs: number;
}

export interface VisionLoadResult {
  backend: VisionBackend;
}

/** 离线资产相对路径（全部走 resolveAssetUrl，严禁外网 URL） */
const WASM_DIR = 'models/mediapipe/wasm';
const POSE_MODEL = 'models/mediapipe/pose_landmarker_lite.task';
const DETECTOR_MODEL = 'models/mediapipe/efficientdet_lite0.tflite';

type VisionModule = typeof import('@mediapipe/tasks-vision');
type PoseLandmarkerInstance = import('@mediapipe/tasks-vision').PoseLandmarker;
type ObjectDetectorInstance = import('@mediapipe/tasks-vision').ObjectDetector;
type ImageSource = import('@mediapipe/tasks-vision').ImageSource;
type WasmFileset = Awaited<
  ReturnType<typeof import('@mediapipe/tasks-vision').FilesetResolver.forVisionTasks>
>;

// ---------------------------------------------------------------------
// 懒加载与单例缓存
// ---------------------------------------------------------------------
let visionModulePromise: Promise<VisionModule> | null = null;
let filesetPromise: Promise<WasmFileset> | null = null;

/**
 * 运行时代数：每次 disposeVisionRuntime() 递增。
 * 异步 createFromOptions 返回后若代数已过期，必须立即 close() 该实例，
 * 避免 React StrictMode 模拟卸载 / 快速重挂载时并发创建两份实例并泄漏显存。
 */
let runtimeGeneration = 0;

function loadVisionModule(): Promise<VisionModule> {
  if (!visionModulePromise) {
    visionModulePromise = import('@mediapipe/tasks-vision');
  }
  return visionModulePromise;
}

function getFileset(): Promise<WasmFileset> {
  if (!filesetPromise) {
    filesetPromise = loadVisionModule().then((vision) =>
      vision.FilesetResolver.forVisionTasks(resolveAssetUrl(WASM_DIR)),
    );
  }
  return filesetPromise;
}

// ---------------------------------------------------------------------
// 严格单调递增的视频时间戳
// ---------------------------------------------------------------------
let lastVideoTimestamp = 0;

/**
 * 生成严格单调递增的视频帧时间戳（毫秒）。
 * MediaPipe `detectForVideo` 要求时间戳严格递增，
 * 切视频 / 循环播放 / 暂停恢复时必须走此计数器，否则会抛错中断推理循环。
 */
export function nextVideoTimestamp(): number {
  const now = Math.round(performance.now());
  const ts = Math.max(lastVideoTimestamp + 1, now);
  lastVideoTimestamp = ts;
  return ts;
}

// ---------------------------------------------------------------------
// 姿态估计器
// ---------------------------------------------------------------------
let poseLandmarker: PoseLandmarkerInstance | null = null;
let poseBackend: VisionBackend = 'WASM CPU';
let poseMode: VisionRunningMode = 'VIDEO';
let poseNumPoses = 1;
let poseLoading: Promise<VisionLoadResult> | null = null;

/**
 * 按需懒加载 MediaPipe PoseLandmarker（33 点全身关键点）。
 * 优先 `delegate: 'GPU'`，抛错时自动降级 `delegate: 'CPU'`。
 */
export async function loadPoseLandmarker(
  onStage?: VisionStageCallback,
): Promise<VisionLoadResult> {
  if (poseLandmarker) return { backend: poseBackend };
  if (poseLoading) return poseLoading;

  const generation = runtimeGeneration;
  poseLoading = (async () => {
    try {
      onStage?.('正在加载 MediaPipe WASM 运行时…');
      const [vision, fileset] = await Promise.all([loadVisionModule(), getFileset()]);
      const modelAssetPath = resolveAssetUrl(POSE_MODEL);

      let instance: PoseLandmarkerInstance;
      let backend: VisionBackend;
      try {
        onStage?.('正在以 WebGL GPU 加速加载姿态模型…');
        instance = await vision.PoseLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath, delegate: 'GPU' },
          runningMode: 'VIDEO',
          numPoses: poseNumPoses,
        });
        backend = 'WebGL GPU';
      } catch {
        onStage?.('GPU 不可用，已自动降级到 WASM CPU…');
        instance = await vision.PoseLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath, delegate: 'CPU' },
          runningMode: 'VIDEO',
          numPoses: poseNumPoses,
        });
        backend = 'WASM CPU';
      }

      // 加载期间运行时已被释放（如 StrictMode 模拟卸载）：立即关闭本次实例，避免显存泄漏
      if (generation !== runtimeGeneration) {
        try {
          instance.close();
        } catch {
          // 关闭失败不影响后续流程
        }
        throw new Error('MediaPipe 运行时已被释放，本次加载结果作废');
      }

      poseLandmarker = instance;
      poseBackend = backend;
      poseMode = 'VIDEO';
      onStage?.('姿态模型就绪');
      return { backend: poseBackend };
    } finally {
      // 仅当代数未变时清理缓存，避免过期加载器清掉新一轮的 loading promise
      if (generation === runtimeGeneration) poseLoading = null;
    }
  })();

  return poseLoading;
}

/** 仅在参数变化时才调用 setOptions，避免逐帧重复设置 */
async function ensurePoseOptions(mode: VisionRunningMode, numPoses: number): Promise<void> {
  if (!poseLandmarker) throw new Error('姿态模型尚未加载，请先调用 loadPoseLandmarker()');
  if (poseMode === mode && poseNumPoses === numPoses) return;
  await poseLandmarker.setOptions({ runningMode: mode, numPoses });
  poseMode = mode;
  poseNumPoses = numPoses;
}

/** 视频帧姿态推理（时间戳严格单调递增） */
export async function detectPoseOnVideo(
  video: HTMLVideoElement,
  numPoses = 1,
): Promise<LivePoseResult> {
  await ensurePoseOptions('VIDEO', numPoses);
  if (!poseLandmarker) throw new Error('姿态模型已释放');
  const t0 = performance.now();
  const result = poseLandmarker.detectForVideo(video, nextVideoTimestamp());
  const inferenceMs = performance.now() - t0;
  return { poses: mapPoseLandmarks(result.landmarks), inferenceMs };
}

/** 静态图姿态推理（默认最多检出 2 人，便于在多人合影中选出中央主体） */
export async function detectPoseOnImage(img: ImageSource, numPoses = 2): Promise<LivePoseResult> {
  await ensurePoseOptions('IMAGE', numPoses);
  if (!poseLandmarker) throw new Error('姿态模型已释放');
  const t0 = performance.now();
  const result = poseLandmarker.detect(img);
  const inferenceMs = performance.now() - t0;
  return { poses: mapPoseLandmarks(result.landmarks), inferenceMs };
}

function mapPoseLandmarks(
  landmarks: ReadonlyArray<ReadonlyArray<import('@mediapipe/tasks-vision').NormalizedLandmark>>,
): PoseLandmark2D[][] {
  return landmarks.map((pose) =>
    pose.map((lm) => ({
      x: lm.x,
      y: lm.y,
      z: lm.z,
      visibility: lm.visibility,
    })),
  );
}

// ---------------------------------------------------------------------
// 目标检测器
// ---------------------------------------------------------------------
let objectDetector: ObjectDetectorInstance | null = null;
let detectorBackend: VisionBackend = 'WASM CPU';
let detectorMode: VisionRunningMode = 'VIDEO';
let detectorScoreThreshold = 0.4;
let detectorLoading: Promise<VisionLoadResult> | null = null;

/**
 * 按需懒加载 MediaPipe ObjectDetector（EfficientDet-Lite0，COCO 80 类）。
 * 优先 `delegate: 'GPU'`，抛错时自动降级 `delegate: 'CPU'`。
 */
export async function loadObjectDetector(
  onStage?: VisionStageCallback,
): Promise<VisionLoadResult> {
  if (objectDetector) return { backend: detectorBackend };
  if (detectorLoading) return detectorLoading;

  const generation = runtimeGeneration;
  detectorLoading = (async () => {
    try {
      onStage?.('正在加载 MediaPipe WASM 运行时…');
      const [vision, fileset] = await Promise.all([loadVisionModule(), getFileset()]);
      const modelAssetPath = resolveAssetUrl(DETECTOR_MODEL);

      let instance: ObjectDetectorInstance;
      let backend: VisionBackend;
      try {
        onStage?.('正在以 WebGL GPU 加速加载检测模型…');
        instance = await vision.ObjectDetector.createFromOptions(fileset, {
          baseOptions: { modelAssetPath, delegate: 'GPU' },
          runningMode: 'VIDEO',
          scoreThreshold: detectorScoreThreshold,
        });
        backend = 'WebGL GPU';
      } catch {
        onStage?.('GPU 不可用，已自动降级到 WASM CPU…');
        instance = await vision.ObjectDetector.createFromOptions(fileset, {
          baseOptions: { modelAssetPath, delegate: 'CPU' },
          runningMode: 'VIDEO',
          scoreThreshold: detectorScoreThreshold,
        });
        backend = 'WASM CPU';
      }

      // 加载期间运行时已被释放（如 StrictMode 模拟卸载）：立即关闭本次实例，避免显存泄漏
      if (generation !== runtimeGeneration) {
        try {
          instance.close();
        } catch {
          // 关闭失败不影响后续流程
        }
        throw new Error('MediaPipe 运行时已被释放，本次加载结果作废');
      }

      objectDetector = instance;
      detectorBackend = backend;
      detectorMode = 'VIDEO';
      onStage?.('检测模型就绪');
      return { backend: detectorBackend };
    } finally {
      // 仅当代数未变时清理缓存，避免过期加载器清掉新一轮的 loading promise
      if (generation === runtimeGeneration) detectorLoading = null;
    }
  })();

  return detectorLoading;
}

async function ensureDetectorOptions(
  mode: VisionRunningMode,
  scoreThreshold: number,
): Promise<void> {
  if (!objectDetector) throw new Error('检测模型尚未加载，请先调用 loadObjectDetector()');
  const thresholdChanged = Math.abs(detectorScoreThreshold - scoreThreshold) > 1e-6;
  if (detectorMode === mode && !thresholdChanged) return;
  await objectDetector.setOptions({ runningMode: mode, scoreThreshold });
  detectorMode = mode;
  detectorScoreThreshold = scoreThreshold;
}

/** 视频帧目标检测（时间戳严格单调递增） */
export async function detectObjectsOnVideo(
  video: HTMLVideoElement,
  scoreThreshold = 0.4,
): Promise<LiveDetectionResult> {
  await ensureDetectorOptions('VIDEO', scoreThreshold);
  if (!objectDetector) throw new Error('检测模型已释放');
  const t0 = performance.now();
  const result = objectDetector.detectForVideo(video, nextVideoTimestamp());
  const inferenceMs = performance.now() - t0;
  return { detections: mapDetections(result.detections), inferenceMs };
}

/** 静态图目标检测 */
export async function detectObjectsOnImage(
  img: ImageSource,
  scoreThreshold = 0.4,
): Promise<LiveDetectionResult> {
  await ensureDetectorOptions('IMAGE', scoreThreshold);
  if (!objectDetector) throw new Error('检测模型已释放');
  const t0 = performance.now();
  const result = objectDetector.detect(img);
  const inferenceMs = performance.now() - t0;
  return { detections: mapDetections(result.detections), inferenceMs };
}

function mapDetections(
  detections: ReadonlyArray<import('@mediapipe/tasks-vision').Detection>,
): LiveObjectDetection[] {
  const out: LiveObjectDetection[] = [];
  for (const det of detections) {
    const bb = det.boundingBox;
    const cat = det.categories?.[0];
    if (!bb || !cat) continue;
    out.push({
      box: [bb.originX, bb.originY, bb.originX + bb.width, bb.originY + bb.height],
      className: cat.categoryName || `class_${cat.index}`,
      score: cat.score,
    });
  }
  return out;
}

// ---------------------------------------------------------------------
// 状态查询与资源释放
// ---------------------------------------------------------------------
/** 当前实际推理后端（未加载时返回 null） */
export function getVisionBackend(): VisionBackend | null {
  if (poseLandmarker) return poseBackend;
  if (objectDetector) return detectorBackend;
  return null;
}

/** 姿态模型是否已加载 */
export function isPoseReady(): boolean {
  return poseLandmarker !== null;
}

/** 检测模型是否已加载 */
export function isDetectorReady(): boolean {
  return objectDetector !== null;
}

/**
 * 释放全部 MediaPipe 实例（释放 WebGL / WASM 内存）。
 * 组件卸载或切换模式时调用，避免显存泄漏。
 * 注意：不重置时间戳计数器，保证后续推理时间戳依旧单调递增。
 */
export function disposeVisionRuntime(): void {
  // 递增代数：让所有在途的 createFromOptions 结果在返回后自行 close()
  runtimeGeneration++;
  try {
    poseLandmarker?.close();
  } catch {
    // 关闭失败不影响后续流程
  }
  try {
    objectDetector?.close();
  } catch {
    // 关闭失败不影响后续流程
  }
  poseLandmarker = null;
  objectDetector = null;
  poseLoading = null;
  detectorLoading = null;
  poseMode = 'VIDEO';
  poseNumPoses = 1;
  detectorMode = 'VIDEO';
  detectorScoreThreshold = 0.4;
}
