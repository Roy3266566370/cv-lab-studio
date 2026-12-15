/**
 * L2 纯前端人脸识别系统引擎
 * 设计原则：纯数学/检索逻辑与浏览器 TF.js 推理调用严格分离，
 * 保证纯函数部分可在 Node/Vitest 环境脱离 WebGL 独立单测。
 * 所有模型权重通过 resolveAssetUrl('models/face-api') 离线加载，零外网请求。
 */
import { resolveAssetUrl } from '../assetLoader';

export type DetectorType = 'ssd' | 'tiny';

export interface GallerySample {
  id: string;
  /** 128 维特征向量（普通数组，便于 JSON 持久化） */
  descriptor: number[];
  /** 压缩后的 96x96 人脸头像 dataURL，用于底库卡片展示 */
  thumbnailDataUrl: string;
  createdAt: number;
}

export interface GalleryIdentity {
  id: string;
  name: string;
  /** 是否为系统内置示例身份 */
  isPreset?: boolean;
  samples: GallerySample[];
}

export interface MatchRankItem {
  identityId: string;
  name: string;
  /** 与该身份所有注册样本的最小欧氏距离 */
  minDistance: number;
  /** 匹配到的样本数量 */
  sampleCount: number;
}

export interface DetectedFaceResult {
  id: string;
  box: { x: number; y: number; width: number; height: number };
  score: number;
  /** 68 关键点像素坐标 */
  landmarks68: Array<[number, number]>;
  /** 提取的 5 语义关键点（左眼中心、右眼中心、鼻尖、左嘴角、右嘴角），与 Tab 1 概念对齐 */
  landmarks5: Array<[number, number]>;
  descriptor: number[];
  /** 人脸裁剪缩略图 dataURL（单张图识别时生成，摄像头逐帧模式可省略以保帧率） */
  cropDataUrl?: string;
}

export interface RecognizedFaceResult extends DetectedFaceResult {
  /** 按最小欧氏距离升序排列的底库候选排行 */
  rankings: MatchRankItem[];
  bestMatch: MatchRankItem | null;
  /** 是否通过阈值 τ（bestMatch != null && bestMatch.minDistance < threshold） */
  accepted: boolean;
  displayLabel: string;
}

export const GALLERY_STORAGE_KEY = 'cv_lab_face_gallery_v1';

// =====================================================================
// 纯函数算法核（可单测，不依赖浏览器推理环境）
// =====================================================================

/** 128D 欧氏距离：sqrt(Σ(ai - bi)²) */
export function computeEuclideanDistance(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (a.length !== b.length) {
    throw new Error(`特征向量维度不一致: ${a.length} vs ${b.length}`);
  }
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    sum += d * d;
  }
  return Math.sqrt(sum);
}

/**
 * 1:N 开集识别匹配：对待测 128D 向量与底库每个身份的所有注册样本取最小欧氏距离，
 * 多样本策略显著提升不同角度/光照下的召回率；按距离升序排出 rankings。
 */
export function matchDescriptorAgainstGallery(
  descriptor: number[],
  gallery: GalleryIdentity[],
  threshold: number,
): {
  rankings: MatchRankItem[];
  bestMatch: MatchRankItem | null;
  accepted: boolean;
  displayLabel: string;
} {
  const rankings: MatchRankItem[] = [];
  for (const identity of gallery) {
    if (identity.samples.length === 0) continue;
    let minDistance = Infinity;
    for (const sample of identity.samples) {
      const d = computeEuclideanDistance(descriptor, sample.descriptor);
      if (d < minDistance) minDistance = d;
    }
    rankings.push({
      identityId: identity.id,
      name: identity.name,
      minDistance,
      sampleCount: identity.samples.length,
    });
  }
  rankings.sort((x, y) => x.minDistance - y.minDistance);

  const bestMatch = rankings.length > 0 ? rankings[0] : null;
  const accepted = bestMatch != null && bestMatch.minDistance < threshold;
  return {
    rankings,
    bestMatch,
    accepted,
    displayLabel: accepted && bestMatch ? bestMatch.name : 'Unknown',
  };
}

/**
 * 关键体验优化：拖动阈值 τ 或增删底库后，直接基于已提取的 128D descriptor
 * 毫秒级重新判定，无需重新运行神经网络推理。
 */
export function reapplyThreshold(
  faces: DetectedFaceResult[],
  gallery: GalleryIdentity[],
  threshold: number,
): RecognizedFaceResult[] {
  return faces.map((face) => {
    const verdict = matchDescriptorAgainstGallery(face.descriptor, gallery, threshold);
    return { ...face, ...verdict };
  });
}

/**
 * 从 68 关键点计算 5 语义关键点：
 * 左眼中心(36..41 均值)、右眼中心(42..47 均值)、鼻尖(30)、左嘴角(48)、右嘴角(54)
 * 与模块 5 Tab 1 的 RetinaFace 5 点概念无缝呼应。
 */
export function extract5KeypointsFrom68(pts68: Array<[number, number]>): Array<[number, number]> {
  if (pts68.length < 68) {
    throw new Error(`68 关键点数量不足: ${pts68.length}`);
  }
  const meanOf = (indices: number[]): [number, number] => {
    let sx = 0;
    let sy = 0;
    for (const i of indices) {
      sx += pts68[i][0];
      sy += pts68[i][1];
    }
    return [sx / indices.length, sy / indices.length];
  };
  const range = (a: number, b: number) => Array.from({ length: b - a + 1 }, (_, i) => a + i);
  return [
    meanOf(range(36, 41)),
    meanOf(range(42, 47)),
    [pts68[30][0], pts68[30][1]],
    [pts68[48][0], pts68[48][1]],
    [pts68[54][0], pts68[54][1]],
  ];
}

// =====================================================================
// 底库持久化（localStorage，容错与容量防护）
// =====================================================================

export function serializeGallery(gallery: GalleryIdentity[]): string {
  return JSON.stringify({ version: 1, identities: gallery });
}

/** 区分尚未建库与用户主动删除全部身份。只接受本地图片和数值型特征。 */
function parseGallery(raw: string | null): GalleryIdentity[] | null {
  if (!raw) return null;
  try {
    const parsed = JSON.parse(raw) as { identities?: GalleryIdentity[] };
    if (!parsed || !Array.isArray(parsed.identities)) return null;
    const valid = parsed.identities
      .filter(
        (it) =>
          it &&
          typeof it.id === 'string' && it.id.trim() &&
          typeof it.name === 'string' && it.name.trim() &&
          Array.isArray(it.samples),
      )
      .map((it) => ({
        id: it.id,
        name: it.name,
        isPreset: it.isPreset === true,
        samples: it.samples
          .filter((s) => s && Array.isArray(s.descriptor) && s.descriptor.length === 128 &&
            s.descriptor.every(Number.isFinite))
          .map((s) => ({
            id: String(s.id),
            descriptor: s.descriptor,
            thumbnailDataUrl: typeof s.thumbnailDataUrl === 'string' &&
              /^data:image\/(?:jpeg|png|webp|gif|bmp|avif);base64,[a-z0-9+/]+=*$/i.test(s.thumbnailDataUrl)
              ? s.thumbnailDataUrl : '',
            createdAt: Number.isFinite(s.createdAt) ? s.createdAt : 0,
          })),
      }))
      .filter((it) => it.samples.length > 0);
    if (new Set(valid.map(it => it.id)).size !== valid.length) return null;
    return parsed.identities.length && !valid.length ? null : valid;
  } catch {
    return null;
  }
}

export function deserializeGallery(raw: string | null): GalleryIdentity[] {
  return parseGallery(raw) ?? [];
}

export function persistGallery(gallery: GalleryIdentity[], storage?: Storage): boolean {
  try {
    const target = storage ?? (typeof localStorage !== 'undefined' ? localStorage : undefined);
    if (!target) return false;
    target.setItem(GALLERY_STORAGE_KEY, serializeGallery(gallery));
    return true;
  } catch {
    // base64 缩略图过多可能撑爆 storage 配额，静默失败并保留内存态
    return false;
  }
}

type GallerySnapshot =
  | { status: 'missing' | 'unreadable' }
  | { status: 'saved'; identities: GalleryIdentity[] };

export function readGallerySnapshot(storage?: Storage): GallerySnapshot {
  try {
    const target = storage ?? (typeof localStorage !== 'undefined' ? localStorage : undefined);
    if (!target) return { status: 'unreadable' };
    const raw = target.getItem(GALLERY_STORAGE_KEY);
    if (raw === null) return { status: 'missing' };
    const identities = parseGallery(raw);
    return identities === null ? { status: 'unreadable' } : { status: 'saved', identities };
  } catch {
    return { status: 'unreadable' };
  }
}

export function loadPersistedGallery(storage?: Storage): GalleryIdentity[] {
  const snapshot = readGallerySnapshot(storage);
  return snapshot.status === 'saved' ? snapshot.identities : [];
}

// =====================================================================
// 浏览器推理封装（动态导入 face-api，避免单测/首屏被 TF.js 拖累）
// =====================================================================

type FaceApi = typeof import('@vladmandic/face-api');

let modelsPromise: Promise<{ backend: string }> | null = null;

/** 单例 Promise 缓存的离线模型加载：4 个网络顺序加载并回报进度 */
export function loadFaceModels(
  onProgress?: (stage: string, percent: number) => void,
): Promise<{ backend: string }> {
  if (!modelsPromise) {
    modelsPromise = (async () => {
      const faceapi: FaceApi = await import('@vladmandic/face-api');

      // face-api 内置完整 tfjs 运行时，但其类型声明中的 tf 命名空间不完整，此处做最小接口断言
      const tfBackend = faceapi.tf as unknown as {
        setBackend: (name: string) => Promise<boolean> | boolean;
        ready: () => Promise<void>;
        getBackend: () => string;
      };

      // 优先 WebGL 后端，失败回退 CPU
      let backend = 'cpu';
      try {
        await tfBackend.setBackend('webgl');
        await tfBackend.ready();
        backend = tfBackend.getBackend();
      } catch {
        try {
          await tfBackend.setBackend('cpu');
          await tfBackend.ready();
          backend = tfBackend.getBackend();
        } catch {
          backend = 'cpu';
        }
      }

      const modelBase = resolveAssetUrl('models/face-api');
      const stages: Array<[string, () => Promise<unknown>]> = [
        ['SSD MobileNetV1 高精度检测器', () => faceapi.nets.ssdMobilenetv1.loadFromUri(modelBase)],
        ['TinyFace 极速检测器', () => faceapi.nets.tinyFaceDetector.loadFromUri(modelBase)],
        ['68 点关键点对齐网络', () => faceapi.nets.faceLandmark68TinyNet.loadFromUri(modelBase)],
        ['ResNet-34 128D 识别网络', () => faceapi.nets.faceRecognitionNet.loadFromUri(modelBase)],
      ];
      for (let i = 0; i < stages.length; i++) {
        onProgress?.(`正在离线加载${stages[i][0]}`, Math.round((i / stages.length) * 100));
        await stages[i][1]();
        onProgress?.(`${stages[i][0]}就绪`, Math.round(((i + 1) / stages.length) * 100));
      }
      return { backend };
    })();
    modelsPromise.catch(() => {
      modelsPromise = null;
    });
  }
  return modelsPromise;
}

/** 正方形带 15% 外扩边距的人脸缩略图（96×96 JPEG，约 3~5KB） */
export function cropFaceThumbnail(
  source: HTMLImageElement | HTMLVideoElement | HTMLCanvasElement,
  box: { x: number; y: number; width: number; height: number },
  outputSize = 96,
): string {
  const srcW = source instanceof HTMLVideoElement ? source.videoWidth : (source as HTMLImageElement).naturalWidth || (source as HTMLCanvasElement).width;
  const srcH = source instanceof HTMLVideoElement ? source.videoHeight : (source as HTMLImageElement).naturalHeight || (source as HTMLCanvasElement).height;

  const side = Math.max(box.width, box.height) * 1.3;
  const cx = box.x + box.width / 2;
  const cy = box.y + box.height / 2;
  const sx = Math.max(0, Math.min(srcW - side, cx - side / 2));
  const sy = Math.max(0, Math.min(srcH - side, cy - side / 2));
  const safeSide = Math.min(side, srcW, srcH);

  const canvas = document.createElement('canvas');
  canvas.width = outputSize;
  canvas.height = outputSize;
  const ctx = canvas.getContext('2d');
  if (!ctx) return '';
  ctx.drawImage(source, sx, sy, safeSide, safeSide, 0, 0, outputSize, outputSize);
  return canvas.toDataURL('image/jpeg', 0.72);
}

export interface DetectOptions {
  detector: DetectorType;
  minConfidence: number;
  withCrop?: boolean;
}

/** 检测 + 68 关键点 + 128D 特征一次链式推理 */
export async function detectAndEmbedFaces(
  input: HTMLImageElement | HTMLVideoElement | HTMLCanvasElement,
  options: DetectOptions,
): Promise<{ faces: DetectedFaceResult[]; elapsedMs: number }> {
  const faceapi: FaceApi = await import('@vladmandic/face-api');
  const t0 = performance.now();

  const detOpts =
    options.detector === 'ssd'
      ? new faceapi.SsdMobilenetv1Options({ minConfidence: options.minConfidence })
      : new faceapi.TinyFaceDetectorOptions({ inputSize: 320, scoreThreshold: options.minConfidence });

  const results = await faceapi
    .detectAllFaces(input as HTMLImageElement, detOpts)
    .withFaceLandmarks(true)
    .withFaceDescriptors();

  const elapsedMs = performance.now() - t0;

  const faces: DetectedFaceResult[] = results.map((r, idx) => {
    const box = r.detection.box;
    const pts68 = r.landmarks.positions.map((p) => [p.x, p.y] as [number, number]);
    return {
      id: `face-${idx}-${Math.round(box.x)}-${Math.round(box.y)}`,
      box: { x: box.x, y: box.y, width: box.width, height: box.height },
      score: r.detection.score,
      landmarks68: pts68,
      landmarks5: extract5KeypointsFrom68(pts68),
      descriptor: Array.from(r.descriptor),
      cropDataUrl: options.withCrop
        ? cropFaceThumbnail(input, { x: box.x, y: box.y, width: box.width, height: box.height })
        : undefined,
    };
  });

  return { faces, elapsedMs };
}

let idCounter = 0;
export function nextSampleId(): string {
  idCounter += 1;
  return `s-${Date.now().toString(36)}-${idCounter}`;
}
