import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Camera,
  CameraOff,
  Download,
  ImagePlus,
  ScanFace,
  Trash2,
  Upload,
  UserCheck,
  UserPlus,
  UserX,
} from 'lucide-react';
import { CanvasViewport } from '../../components/workbench/CanvasViewport';
import { AlgorithmFlowchartPanel } from '../../components/workbench/AlgorithmFlowchartPanel';
import { FACE_LIVE_FLOWCHART } from './flowcharts';
import { ProcessFlowStrip } from '../../components/workbench/ProcessFlowStrip';
import { loadImageElement } from '../../core/assetLoader';
import {
  detectAndEmbedFaces,
  computeEuclideanDistance,
  loadFaceModels,
  reapplyThreshold,
  persistGallery,
  loadPersistedGallery,
  serializeGallery,
  deserializeGallery,
  nextSampleId,
  type DetectorType,
  type DetectedFaceResult,
  type GalleryIdentity,
  type RecognizedFaceResult,
} from '../../core/algorithms/faceSystemEngine';

type LoadState = 'idle' | 'loading' | 'ready' | 'error';
type InputMode = 'image' | 'camera';
type LandmarkView = '5' | '68' | 'off';
type InspectStage = 0 | 1 | 2 | 3;

const PRESET_SAMPLES = [
  { key: 'group', label: '上机6 合影', url: 'data/m5-face/group_clean.jpg' },
  { key: 'probe', label: 'Hopkins 单人照', url: 'data/m5-face/hopkins_probe.jpg' },
  { key: 'retina', label: 'RetinaFace 多人测试图', url: 'data/m5-face/retina_test.jpg' },
] as const;

const PRESET_HOPKINS_URL = 'data/m5-face/hopkins_ref.jpg';
const FACE_STAGE_LABELS = [
  '人脸检测框与置信度',
  '关键点与对齐裁剪',
  'ResNet-34 128D 嵌入',
  'Top-K 最近邻与阈值闸门',
];

function drawFaceOverlay(
  ctx: CanvasRenderingContext2D,
  faces: RecognizedFaceResult[],
  selectedId: string | null,
  stage: InspectStage,
  landmarkView: LandmarkView,
  camera = false,
) {
  const width = ctx.canvas.width;
  const fontSize = camera ? 14 : Math.max(11, Math.round(width / 55));
  const landmarks = stage === 1 ? (landmarkView === '68' ? '68' : '5') : stage === 3 ? landmarkView : 'off';
  for (const face of faces) {
    const { y, width: w, height: h } = face.box;
    const x = camera ? width - face.box.x - w : face.box.x;
    const selected = face.id === selectedId;
    const color = stage === 3 ? (face.accepted ? '#059669' : '#E11D48') : '#0891B2';
    ctx.strokeStyle = selected && (!camera || stage !== 3) ? '#06B6D4' : color;
    ctx.lineWidth = selected && (!camera || stage !== 3) ? 3.5 : camera ? 2.5 : 2;
    ctx.strokeRect(x, y, w, h);

    if (stage === 0 || stage === 3) {
      const tag = stage === 0
        ? `conf=${face.score.toFixed(2)}`
        : `${face.displayLabel} (d=${face.bestMatch?.minDistance.toFixed(2) ?? '--'})`;
      ctx.font = `bold ${fontSize}px monospace`;
      const labelWidth = Math.min(width, ctx.measureText(tag).width + 8);
      const labelX = Math.max(0, Math.min(x, width - labelWidth));
      const labelY = Math.max(0, y - fontSize - 6);
      ctx.fillStyle = color;
      ctx.fillRect(labelX, labelY, labelWidth, fontSize + 6);
      ctx.fillStyle = '#FFFFFF';
      ctx.fillText(tag, labelX + 4, labelY + fontSize + 1, Math.max(1, labelWidth - 8));
    }

    if (landmarks !== 'off') {
      const pts = landmarks === '5' ? face.landmarks5 : face.landmarks68;
      const radius = landmarks === '5' ? Math.max(2, width / 240) : Math.max(1.2, width / 420);
      ctx.fillStyle = landmarks === '5' ? '#F59E0B' : 'rgba(56,189,248,0.85)';
      for (const [px, py] of pts) {
        ctx.beginPath();
        ctx.arc(camera ? width - px : px, py, radius, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }
}

function drawAlignedFace(
  canvas: HTMLCanvasElement,
  source: HTMLImageElement | HTMLCanvasElement,
  face: DetectedFaceResult,
) {
  const [leftEye, rightEye] = face.landmarks5;
  if (!leftEye || !rightEye) return;
  const dx = rightEye[0] - leftEye[0];
  const dy = rightEye[1] - leftEye[1];
  const distance = Math.hypot(dx, dy);
  if (distance < 1) return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.clearRect(0, 0, 160, 160);
  // 用两眼的中点、连线角度和距离，将人脸相似变换到固定观察窗。
  ctx.save();
  ctx.translate(80, 62);
  ctx.scale(58 / distance, 58 / distance);
  ctx.rotate(-Math.atan2(dy, dx));
  ctx.translate(-(leftEye[0] + rightEye[0]) / 2, -(leftEye[1] + rightEye[1]) / 2);
  ctx.drawImage(source, 0, 0);
  ctx.restore();
}

const FaceEmbeddingPanel: React.FC<{ face: RecognizedFaceResult; gallery: GalleryIdentity[] }> = ({ face, gallery }) => {
  const { vector, norm, cosine } = useMemo(() => {
    const sourceNorm = Math.hypot(...face.descriptor);
    const vector = face.descriptor.map((value) => sourceNorm > 0 ? value / sourceNorm : 0);
    let nearest: number[] | undefined;
    let nearestDistance = Infinity;
    const match = gallery.find(({ id }) => id === face.bestMatch?.identityId);
    for (const { descriptor } of match?.samples ?? []) {
      const distance = computeEuclideanDistance(face.descriptor, descriptor);
      if (distance < nearestDistance) {
        nearest = descriptor;
        nearestDistance = distance;
      }
    }
    const targetNorm = nearest ? Math.hypot(...nearest) : 0;
    const cosine = nearest && targetNorm > 0 && sourceNorm > 0
      ? vector.reduce((dot, value, index) => dot + value * nearest[index] / targetNorm, 0) : null;
    return { vector, norm: Math.hypot(...vector), cosine };
  }, [face, gallery]);
  const peak = Math.max(1e-6, ...vector.map(Math.abs));

  return (
    <div className="spectral-panel space-y-2.5 p-3.5 text-xs">
      <div className="font-bold" style={{ color: 'var(--text-primary)' }}>128D L2 归一化嵌入</div>
      <svg role="img" aria-label="128 维 16×8 双极嵌入热力矩阵" viewBox="0 0 256 128"
        className="w-full rounded-lg" style={{ background: 'var(--bg-surface-alt)' }}>
        {vector.map((value, index) => (
          <rect key={index} x={index % 16 * 16 + 1} y={Math.floor(index / 16) * 16 + 1} width="14" height="14" rx="2"
            fill={value < 0 ? 'var(--sem-outlier)' : 'var(--accent-secondary)'} fillOpacity={Math.abs(value) / peak}>
            <title>{`e[${index}] = ${value >= 0 ? '+' : ''}${value.toFixed(4)}`}</title>
          </rect>
        ))}
      </svg>
      <div className="mono flex flex-wrap justify-between gap-x-2">
        <span>‖e‖₂ = {norm.toFixed(3)}</span>
        <span><span style={{ color: 'var(--accent-secondary)' }}>青正</span> · <span style={{ color: 'var(--sem-outlier)' }}>玫红负</span></span>
      </div>
      <div className="mono rounded-md px-2 py-1.5" style={{ background: 'var(--bg-surface-alt)' }}>
        {face.bestMatch
          ? `最近底库样本 · 欧氏距离 ${face.bestMatch.minDistance.toFixed(3)} · 余弦相似度 ${cosine?.toFixed(3) ?? '—'}`
          : '底库暂无样本可供比较'}
      </div>
    </div>
  );
};

export const FaceLiveSystemLab: React.FC = () => {
  // ===== 模型加载状态 =====
  const [loadState, setLoadState] = useState<LoadState>('idle');
  const [progressPct, setProgressPct] = useState(0);
  const [progressStage, setProgressStage] = useState('');
  const [backend, setBackend] = useState('');
  const [loadError, setLoadError] = useState('');

  // ===== 底库状态 =====
  const [gallery, setGallery] = useState<GalleryIdentity[]>([]);
  const [presetNote, setPresetNote] = useState('');

  // ===== 输入与识别状态 =====
  const [inputMode, setInputMode] = useState<InputMode>('image');
  const [detector, setDetector] = useState<DetectorType>('ssd');
  const [minConf, setMinConf] = useState(0.5);
  const [tau, setTau] = useState(0.52);
  const [landmarkView, setLandmarkView] = useState<LandmarkView>('5');
  const [inspectStage, setInspectStage] = useState<InspectStage>(3);

  const [imgEl, setImgEl] = useState<HTMLImageElement | null>(null);
  const [imgKey, setImgKey] = useState<string>('');
  const [rawFaces, setRawFaces] = useState<DetectedFaceResult[]>([]);
  const [faces, setFaces] = useState<RecognizedFaceResult[]>([]);
  const [selectedFaceId, setSelectedFaceId] = useState<string | null>(null);
  const [lastInferMs, setLastInferMs] = useState<number | null>(null);
  const [inferBusy, setInferBusy] = useState(false);

  // ===== 摄像头状态 =====
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState('');
  const [fps, setFps] = useState(0);

  // ===== 注册表单状态 =====
  const [regName, setRegName] = useState('');
  const [regBusy, setRegBusy] = useState(false);
  const [regMessage, setRegMessage] = useState('');

  const [darkSlot, setDarkSlot] = useState(true);

  const stageCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const camCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const alignedCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const camInputRef = useRef<HTMLCanvasElement | null>(null);
  const camFrameRef = useRef<HTMLCanvasElement | null>(null);
  const cameraFocusRef = useRef<DetectedFaceResult['box'] | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const camLoopRef = useRef<number | null>(null);
  const camInferringRef = useRef(false);
  const cameraActiveRef = useRef(false);
  const uploadInputRef = useRef<HTMLInputElement | null>(null);
  const regUploadRef = useRef<HTMLInputElement | null>(null);
  const importInputRef = useRef<HTMLInputElement | null>(null);

  // 供异步回调读取最新状态
  const galleryRef = useRef(gallery);
  galleryRef.current = gallery;
  const tauRef = useRef(tau);
  tauRef.current = tau;
  const detectorRef = useRef(detector);
  detectorRef.current = detector;
  const minConfRef = useRef(minConf);
  minConfRef.current = minConf;
  const inspectStageRef = useRef(inspectStage);
  inspectStageRef.current = inspectStage;
  const landmarkViewRef = useRef(landmarkView);
  landmarkViewRef.current = landmarkView;

  // =====================================================================
  // 模型加载与预设底库冷启动
  // =====================================================================
  useEffect(() => {
    setLoadState('loading');
    loadFaceModels((stage, pct) => {
      setProgressStage(stage);
      setProgressPct(pct);
    })
      .then(async ({ backend: be }) => {
        setBackend(be);
        setLoadState('ready');

        // 读取持久化底库；为空则用真实推理初始化 Hopkins 预设身份
        const persisted = loadPersistedGallery();
        if (persisted.length > 0) {
          setGallery(persisted);
          return;
        }
        try {
          const img = await loadImageElement(PRESET_HOPKINS_URL);
          const { faces: detFaces } = await detectAndEmbedFaces(img, {
            detector: 'ssd',
            minConfidence: 0.3,
            withCrop: true,
          });
          if (detFaces.length > 0) {
            const best = detFaces.reduce((a, b) =>
              a.box.width * a.box.height >= b.box.width * b.box.height ? a : b,
            );
            const preset: GalleryIdentity = {
              id: 'preset-hopkins',
              name: 'Anthony Hopkins',
              isPreset: true,
              samples: [
                {
                  id: nextSampleId(),
                  descriptor: best.descriptor,
                  thumbnailDataUrl: best.cropDataUrl ?? '',
                  createdAt: Date.now(),
                },
              ],
            };
            setGallery([preset]);
            persistGallery([preset]);
            setPresetNote('已用真实推理预置底库身份 Anthony Hopkins（hopkins_ref.jpg）');
          } else {
            setPresetNote('预设人脸检测失败，可手动上传照片注册底库');
          }
        } catch {
          setPresetNote('预设底库初始化失败，可手动上传照片注册');
        }
      })
      .catch((err) => {
        setLoadState('error');
        setLoadError(err instanceof Error ? err.message : String(err));
      });
  }, []);

  // 底库变化自动持久化
  useEffect(() => {
    if (gallery.length > 0) persistGallery(gallery);
  }, [gallery]);

  // =====================================================================
  // 图像识别：加载样图并运行真推理
  // =====================================================================
  const runInferenceOn = useCallback(
    async (img: HTMLImageElement, key: string) => {
      setInferBusy(true);
      try {
        const { faces: detFaces, elapsedMs } = await detectAndEmbedFaces(img, {
          detector: detectorRef.current,
          minConfidence: minConfRef.current,
          withCrop: true,
        });
        setRawFaces(detFaces);
        setFaces(reapplyThreshold(detFaces, galleryRef.current, tauRef.current));
        setLastInferMs(elapsedMs);
        setImgKey(key);
        if (detFaces.length > 0) setSelectedFaceId(detFaces[0].id);
        else setSelectedFaceId(null);
      } finally {
        setInferBusy(false);
      }
    },
    [],
  );

  const selectSample = useCallback(
    async (key: string, url: string) => {
      const img = await loadImageElement(url);
      setImgEl(img);
      await runInferenceOn(img, key);
    },
    [runInferenceOn],
  );

  // 模型就绪后自动加载默认合影样图
  useEffect(() => {
    if (loadState === 'ready' && !imgEl && inputMode === 'image') {
      selectSample('group', PRESET_SAMPLES[0].url).catch(() => {});
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [loadState]);

  // τ 或底库变化：毫秒级重判，无需重新推理
  useEffect(() => {
    setFaces(reapplyThreshold(rawFaces, gallery, tau));
  }, [rawFaces, gallery, tau]);

  // 检测器/置信度变化：重新推理当前图片
  useEffect(() => {
    if (imgEl && inputMode === 'image' && loadState === 'ready') {
      runInferenceOn(imgEl, imgKey).catch(() => {});
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [detector, minConf]);

  // =====================================================================
  // 图像模式主画布绘制
  // =====================================================================
  useEffect(() => {
    if (inputMode !== 'image') return;
    const c = stageCanvasRef.current;
    if (!c || !imgEl) return;
    const w = imgEl.naturalWidth;
    const h = imgEl.naturalHeight;
    c.width = w;
    c.height = h;
    const ctx = c.getContext('2d');
    if (!ctx) return;

    ctx.drawImage(imgEl, 0, 0, w, h);

    drawFaceOverlay(ctx, faces, selectedFaceId, inspectStage, landmarkView);
  }, [imgEl, faces, selectedFaceId, landmarkView, inputMode, inspectStage]);

  const cameraFacesRef = useRef<RecognizedFaceResult[]>([]);
  const cameraSelectedIdRef = useRef<string | null>(null);
  const paintCameraOverlay = useCallback(() => {
    const canvas = camCanvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    drawFaceOverlay(ctx, cameraFacesRef.current, cameraSelectedIdRef.current, inspectStageRef.current, landmarkViewRef.current, true);
  }, []);

  useEffect(() => {
    if (inputMode === 'camera') paintCameraOverlay();
  }, [inspectStage, landmarkView, inputMode, paintCameraOverlay]);

  const selectFace = (face: RecognizedFaceResult) => {
    setSelectedFaceId(face.id);
    if (inputMode === 'camera') {
      cameraFocusRef.current = face.box;
      cameraSelectedIdRef.current = face.id;
      paintCameraOverlay();
    }
  };

  const handleStageClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const c = e.currentTarget;
    const rect = c.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const viewX = (e.clientX - rect.left) / rect.width;
    const px = (inputMode === 'camera' ? 1 - viewX : viewX) * c.width;
    const py = ((e.clientY - rect.top) / rect.height) * c.height;
    for (const f of faces) {
      if (
        px >= f.box.x &&
        px <= f.box.x + f.box.width &&
        py >= f.box.y &&
        py <= f.box.y + f.box.height
      ) {
        selectFace(f);
        return;
      }
    }
  };

  // =====================================================================
  // 摄像头实时刷脸
  // =====================================================================
  const stopCamera = useCallback(() => {
    cameraActiveRef.current = false;
    if (camLoopRef.current != null) {
      window.clearTimeout(camLoopRef.current);
      camLoopRef.current = null;
    }
    if (streamRef.current) {
      for (const track of streamRef.current.getTracks()) track.stop();
      streamRef.current = null;
    }
    if (videoRef.current) videoRef.current.srcObject = null;
    cameraFacesRef.current = [];
    cameraSelectedIdRef.current = null;
    cameraFocusRef.current = null;
    camFrameRef.current = null;
    setCameraActive(false);
    setFps(0);
  }, []);

  const camLoopTick = useCallback(async () => {
    if (!cameraActiveRef.current) return;
    const video = videoRef.current;
    const canvas = camCanvasRef.current;
    if (video && canvas && video.readyState >= 2 && !camInferringRef.current) {
      camInferringRef.current = true;
      const t0 = performance.now();
      const stream = streamRef.current;
      try {
        if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
          canvas.width = video.videoWidth;
          canvas.height = video.videoHeight;
        }
        const snapshot = camInputRef.current ?? document.createElement('canvas');
        if (snapshot.width !== canvas.width || snapshot.height !== canvas.height) {
          snapshot.width = canvas.width;
          snapshot.height = canvas.height;
        }
        const inputCtx = snapshot.getContext('2d');
        if (!inputCtx) throw new Error('无法读取摄像头画布');
        inputCtx.drawImage(video, 0, 0, snapshot.width, snapshot.height);
        const { faces: detFaces } = await detectAndEmbedFaces(snapshot, {
          detector: detectorRef.current,
          minConfidence: minConfRef.current,
          withCrop: false,
        });
        if (!cameraActiveRef.current || streamRef.current !== stream) return;
        const recognized = reapplyThreshold(detFaces, galleryRef.current, tauRef.current);

        camInputRef.current = camFrameRef.current;
        camFrameRef.current = snapshot;
        cameraFacesRef.current = recognized;
        const previous = cameraFocusRef.current;
        const distance = ({ box }: RecognizedFaceResult) => previous
          ? Math.hypot(box.x + box.width / 2 - previous.x - previous.width / 2,
            box.y + box.height / 2 - previous.y - previous.height / 2) : 0;
        const focused = recognized.reduce<RecognizedFaceResult | null>(
          (best, face) => !best || distance(face) < distance(best) ? face : best, null,
        );
        cameraFocusRef.current = focused?.box ?? null;
        cameraSelectedIdRef.current = focused?.id ?? null;
        paintCameraOverlay();
        setSelectedFaceId(cameraSelectedIdRef.current);
        setRawFaces(detFaces);
        setFaces(recognized);
        const dt = performance.now() - t0;
        setLastInferMs(dt);
        setFps((prev) => Math.round((prev * 0.7 + (1000 / Math.max(1, dt)) * 0.3) * 10) / 10);
      } catch {
        // 单帧失败不中断循环
      } finally {
        camInferringRef.current = false;
      }
    }
    if (cameraActiveRef.current) {
      camLoopRef.current = window.setTimeout(() => void camLoopTick(), 80);
    }
  }, [paintCameraOverlay]);

  const startCamera = useCallback(async () => {
    setCameraError('');
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError('当前环境不支持摄像头访问（需要 localhost 或 HTTPS 安全上下文），图片识别功能不受影响');
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, facingMode: 'user' },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      cameraActiveRef.current = true;
      setCameraActive(true);
      void camLoopTick();
    } catch (err) {
      setCameraError(
        err instanceof DOMException && err.name === 'NotAllowedError'
          ? '摄像头授权被拒绝：请在浏览器地址栏允许摄像头权限后重试；图片注册与识别功能不受影响'
          : `摄像头启动失败：${err instanceof Error ? err.message : String(err)}`,
      );
    }
  }, [camLoopTick]);

  // 切模式/卸载时务必释放摄像头流
  useEffect(() => {
    if (inputMode !== 'camera') stopCamera();
  }, [inputMode, stopCamera]);
  useEffect(() => () => stopCamera(), [stopCamera]);

  // 进入摄像头模式默认切换极速检测器
  useEffect(() => {
    if (inputMode === 'camera') setDetector('tiny');
    else setDetector('ssd');
  }, [inputMode]);

  // =====================================================================
  // 底库注册
  // =====================================================================
  const registerFromImage = useCallback(
    async (img: HTMLImageElement | HTMLCanvasElement) => {
      const name = regName.trim();
      if (!name) {
        setRegMessage('请先输入姓名再注册');
        return;
      }
      setRegBusy(true);
      setRegMessage('');
      try {
        const { faces: detFaces } = await detectAndEmbedFaces(img as HTMLImageElement, {
          detector: 'ssd',
          minConfidence: 0.3,
          withCrop: true,
        });
        if (detFaces.length === 0) {
          setRegMessage('未检测到清晰人脸，请更换正脸照片');
          return;
        }
        const best = detFaces.reduce((a, b) =>
          a.box.width * a.box.height >= b.box.width * b.box.height ? a : b,
        );
        const note = detFaces.length > 1 ? `（检测到 ${detFaces.length} 张脸，已取最大人脸）` : '';

        setGallery((prev) => {
          const existing = prev.find((g) => g.name === name);
          const sample = {
            id: nextSampleId(),
            descriptor: best.descriptor,
            thumbnailDataUrl: best.cropDataUrl ?? '',
            createdAt: Date.now(),
          };
          if (existing) {
            return prev.map((g) => (g.id === existing.id ? { ...g, samples: [...g.samples, sample] } : g));
          }
          return [...prev, { id: `id-${Date.now().toString(36)}`, name, samples: [sample] }];
        });
        setRegMessage(`注册成功${note}：「${name}」${galleryRef.current.find((g) => g.name === name) ? '追加 1 张样本' : '新建身份'}，当前画布人脸已自动重新判定`);
      } catch {
        setRegMessage('注册推理失败，请重试');
      } finally {
        setRegBusy(false);
      }
    },
    [regName],
  );

  const handleRegUpload = (file: File) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      void registerFromImage(img);
      URL.revokeObjectURL(url);
    };
    img.src = url;
  };

  const captureFromCamera = useCallback(async () => {
    const video = videoRef.current;
    if (!video || !cameraActive) {
      setRegMessage('请先开启摄像头');
      return;
    }
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.drawImage(video, 0, 0);
    await registerFromImage(canvas);
  }, [cameraActive, registerFromImage]);

  // =====================================================================
  // 底库管理操作
  // =====================================================================
  const deleteIdentity = (id: string) => {
    setGallery((prev) => {
      const next = prev.filter((g) => g.id !== id);
      persistGallery(next);
      return next;
    });
  };

  const exportGallery = () => {
    const blob = new Blob([serializeGallery(gallery)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'face-gallery.json';
    a.click();
    URL.revokeObjectURL(a.href);
  };

  const importGallery = (file: File) => {
    const reader = new FileReader();
    reader.onload = () => {
      const parsed = deserializeGallery(typeof reader.result === 'string' ? reader.result : '');
      if (parsed.length > 0) {
        setGallery(parsed);
        persistGallery(parsed);
        setRegMessage(`成功导入 ${parsed.length} 个身份的底库`);
      } else {
        setRegMessage('导入失败：文件中没有可用的底库数据');
      }
    };
    reader.readAsText(file);
  };

  const resetPresetGallery = () => {
    try {
      localStorage.removeItem('cv_lab_face_gallery_v1');
    } catch {
      /* ignore */
    }
    setGallery([]);
    setRegMessage('底库已清空，正在重新初始化预设身份…');
    loadImageElement(PRESET_HOPKINS_URL)
      .then(async (img) => {
        const { faces: detFaces } = await detectAndEmbedFaces(img, {
          detector: 'ssd',
          minConfidence: 0.3,
          withCrop: true,
        });
        if (detFaces.length > 0) {
          const best = detFaces.reduce((a, b) =>
            a.box.width * a.box.height >= b.box.width * b.box.height ? a : b,
          );
          const preset: GalleryIdentity = {
            id: 'preset-hopkins',
            name: 'Anthony Hopkins',
            isPreset: true,
            samples: [
              {
                id: nextSampleId(),
                descriptor: best.descriptor,
                thumbnailDataUrl: best.cropDataUrl ?? '',
                createdAt: Date.now(),
              },
            ],
          };
          setGallery([preset]);
          persistGallery([preset]);
          setRegMessage('预设底库已恢复');
        }
      })
      .catch(() => setRegMessage('预设恢复失败，请手动注册'));
  };

  const selectedFace = useMemo(
    () => faces.find((f) => f.id === selectedFaceId) ?? null,
    [faces, selectedFaceId],
  );
  const shownLandmarks = inspectStage === 1 && landmarkView === 'off' ? '5' : landmarkView;

  useEffect(() => {
    const source = inputMode === 'image' ? imgEl : camFrameRef.current;
    if (inspectStage === 1 && alignedCanvasRef.current && selectedFace && source) {
      drawAlignedFace(alignedCanvasRef.current, source, selectedFace);
    }
  }, [inputMode, imgEl, inspectStage, selectedFace]);

  const stats = useMemo(
    () => ({
      total: faces.length,
      accepted: faces.filter((f) => f.accepted).length,
      rejected: faces.filter((f) => !f.accepted).length,
    }),
    [faces],
  );

  const totalSamples = useMemo(
    () => gallery.reduce((acc, g) => acc + g.samples.length, 0),
    [gallery],
  );

  const handleStageSelect = (index: number) => setInspectStage(index as InspectStage);

  // =====================================================================
  // 渲染
  // =====================================================================
  return (
    <div className="spectral-card space-y-3 p-4">
      {/* ===== 顶部标题与引擎状态 ===== */}
      <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-2">
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <h2 className="text-base font-bold" style={{ color: 'var(--text-primary)' }}>
            选做实战 · 纯前端离线人脸识别系统
          </h2>
          <span
            className="mono shrink-0 rounded-full px-2 py-0.5 text-[11px] font-semibold"
            style={{ background: 'var(--accent-secondary-soft)', color: 'var(--accent-secondary)' }}
            title="L2 浏览器真推理 · SSD/TinyFace 检测 + 68 点对齐 + ResNet-34 128D 嵌入 + 本地底库 1:N 开集识别"
          >
            L2
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {loadState === 'ready' ? (
            <span
              className="flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[11px] font-bold"
              style={{ background: 'rgba(5,150,105,0.1)', color: 'var(--sem-inlier)' }}
            >
              <span className="inline-block h-2 w-2 rounded-full" style={{ background: 'var(--sem-inlier)' }} />
              离线模型就绪 · 后端: {backend === 'webgl' ? 'WebGL' : 'CPU'}
              {lastInferMs != null && ` · 推理 ${lastInferMs.toFixed(0)}ms`}
            </span>
          ) : loadState === 'error' ? (
            <span className="rounded-full px-2.5 py-1 text-[11px] font-bold" style={{ background: 'rgba(225,29,72,0.1)', color: 'var(--sem-outlier)' }}>
              模型加载失败：{loadError}
            </span>
          ) : (
            <span className="rounded-full px-2.5 py-1 text-[11px] font-bold" style={{ background: 'rgba(245,158,11,0.12)', color: 'var(--sem-anchor)' }}>
              {progressStage || '正在初始化…'} {progressPct}%
            </span>
          )}

          <div className="flex rounded-full border p-0.5" style={{ borderColor: 'var(--border-subtle)' }}>
            {(
              [
                ['image', '图像识别模式'],
                ['camera', '摄像头实时刷脸'],
              ] as const
            ).map(([mode, label]) => (
              <button
                key={mode}
                type="button"
                onClick={() => setInputMode(mode)}
                className="cursor-pointer rounded-full px-3 py-1 text-[11px] font-semibold"
                style={
                  inputMode === mode
                    ? { background: 'var(--accent-primary)', color: '#fff' }
                    : { color: 'var(--text-secondary)' }
                }
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {loadState === 'loading' && (
        <div className="h-2 overflow-hidden rounded-full" style={{ background: 'var(--border-subtle)' }}>
          <div
            className="h-full rounded-full transition-all"
            style={{ width: `${progressPct}%`, background: 'var(--accent-primary)' }}
          />
        </div>
      )}

      {/* ===== 三区工作台 ===== */}
      <AlgorithmFlowchartPanel
        spec={FACE_LIVE_FLOWCHART}
        currentStep={inspectStage}
        onStepChange={handleStageSelect}
        stepLabelPrefix="阶段"
        liveMetrics={{
          mc: `conf≥${minConf.toFixed(2)}`,
          desc: '128D',
          match: `${totalSamples} 样本`,
          th: `τ=${tau.toFixed(2)}`,
        }}
      />
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        {/* ===== 区域 A：底库管理 ===== */}
        <aside className="space-y-3 xl:col-span-3">
          <div className="spectral-panel space-y-2.5 p-3.5 text-xs">
            <div className="flex items-center justify-between">
              <span className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                人脸底库（{gallery.length} 身份 · {totalSamples} 样本）
              </span>
            </div>
            {presetNote && (
              <div className="rounded-lg px-2 py-1 text-[10.5px]" style={{ background: 'rgba(6,182,212,0.08)', color: 'var(--text-secondary)' }}>
                {presetNote}
              </div>
            )}

            <div className="max-h-[210px] space-y-1.5 overflow-y-auto">
              {gallery.map((g) => (
                <div
                  key={g.id}
                  className="flex items-center gap-2 rounded-lg border bg-white p-1.5"
                  style={{ borderColor: 'var(--border-subtle)' }}
                >
                  <div className="flex -space-x-2">
                    {g.samples.slice(0, 3).map((s) =>
                      s.thumbnailDataUrl ? (
                        <img
                          key={s.id}
                          src={s.thumbnailDataUrl}
                          alt={g.name}
                          className="h-8 w-8 rounded-full border-2 border-white object-cover shadow"
                        />
                      ) : (
                        <span key={s.id} className="flex h-8 w-8 items-center justify-center rounded-full border-2 border-white bg-slate-200 text-[10px] font-bold text-slate-500 shadow">
                          ?
                        </span>
                      ),
                    )}
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="truncate font-semibold" style={{ color: 'var(--text-primary)' }}>
                      {g.name}
                      {g.isPreset && (
                        <span className="ml-1 rounded-full px-1 text-[9px]" style={{ background: 'rgba(79,70,229,0.1)', color: '#4F46E5' }}>
                          预设
                        </span>
                      )}
                    </div>
                    <div style={{ color: 'var(--text-muted)' }}>{g.samples.length} 张注册样本</div>
                  </div>
                  <button
                    type="button"
                    onClick={() => deleteIdentity(g.id)}
                    className="cursor-pointer rounded-md p-1 hover:bg-red-50"
                    title="删除该身份"
                  >
                    <Trash2 className="h-3.5 w-3.5" style={{ color: 'var(--sem-outlier)' }} />
                  </button>
                </div>
              ))}
              {gallery.length === 0 && (
                <div className="py-4 text-center" style={{ color: 'var(--text-muted)' }}>
                  底库为空，请先注册人脸
                </div>
              )}
            </div>

            {/* 注册表单 */}
            <div className="space-y-1.5 border-t pt-2" style={{ borderColor: 'var(--border-subtle)' }}>
              <input
                type="text"
                value={regName}
                onChange={(e) => setRegName(e.target.value)}
                placeholder="输入姓名（重名则追加样本）"
                className="w-full rounded-lg border px-2 py-1.5 text-xs"
                style={{ borderColor: 'var(--border-subtle)' }}
              />
              <div className="flex gap-1.5">
                <button
                  type="button"
                  disabled={regBusy || loadState !== 'ready'}
                  onClick={() => regUploadRef.current?.click()}
                  className="flex flex-1 cursor-pointer items-center justify-center gap-1 rounded-lg px-2 py-1.5 text-[11px] font-semibold text-white disabled:opacity-50"
                  style={{ background: 'var(--accent-primary)' }}
                >
                  <UserPlus className="h-3.5 w-3.5" />
                  照片注册
                </button>
                <button
                  type="button"
                  disabled={regBusy || !cameraActive}
                  onClick={() => void captureFromCamera()}
                  className="flex flex-1 cursor-pointer items-center justify-center gap-1 rounded-lg border px-2 py-1.5 text-[11px] font-semibold disabled:opacity-50"
                  style={{ borderColor: 'var(--border-subtle)', color: 'var(--text-secondary)' }}
                >
                  <ScanFace className="h-3.5 w-3.5" />
                  抓拍注册
                </button>
              </div>
              <input
                ref={regUploadRef}
                type="file"
                accept="image/*"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) handleRegUpload(f);
                  e.target.value = '';
                }}
              />
              {regMessage && (
                <div className="rounded-lg px-2 py-1 text-[10.5px] leading-relaxed" style={{ background: 'rgba(245,158,11,0.1)', color: 'var(--text-secondary)' }}>
                  {regMessage}
                </div>
              )}
            </div>

            {/* 导入导出 */}
            <div className="flex gap-1.5 border-t pt-2" style={{ borderColor: 'var(--border-subtle)' }}>
              <button type="button" onClick={exportGallery} className="flex flex-1 cursor-pointer items-center justify-center gap-1 rounded-lg border px-1.5 py-1 text-[10.5px]" style={{ borderColor: 'var(--border-subtle)', color: 'var(--text-secondary)' }}>
                <Download className="h-3 w-3" /> 导出
              </button>
              <button type="button" onClick={() => importInputRef.current?.click()} className="flex flex-1 cursor-pointer items-center justify-center gap-1 rounded-lg border px-1.5 py-1 text-[10.5px]" style={{ borderColor: 'var(--border-subtle)', color: 'var(--text-secondary)' }}>
                <Upload className="h-3 w-3" /> 导入
              </button>
              <button type="button" onClick={resetPresetGallery} className="flex flex-1 cursor-pointer items-center justify-center rounded-lg border px-1.5 py-1 text-[10.5px]" style={{ borderColor: 'var(--border-subtle)', color: 'var(--text-secondary)' }}>
                恢复预设
              </button>
              <input
                ref={importInputRef}
                type="file"
                accept="application/json"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) importGallery(f);
                  e.target.value = '';
                }}
              />
            </div>
          </div>
        </aside>

        {/* ===== 区域 B：主识别舞台 ===== */}
        <div className="xl:col-span-5">
          <CanvasViewport
            darkSlot={darkSlot}
            onDarkSlotChange={setDarkSlot}
            width={imgEl?.naturalWidth ?? 520}
            height={imgEl?.naturalHeight ?? 340}
            captionLeft={
              inspectStage < 3 ? FACE_STAGE_LABELS[inspectStage] : inputMode === 'image'
                ? '点击画布中人脸框查看 1:N 距离排行；绿框=识别通过，红框=Unknown 拒识'
                : cameraActive
                  ? `实时刷脸中 · ${stats.total} 人 · FPS ${fps}`
                  : '点击「开启摄像头」开始实时刷脸；关闭或切换模式后立即释放摄像头'
            }
            captionRight={
              inspectStage < 3
                ? `检出 ${stats.total}${inputMode === 'camera' && cameraActive ? ` · ${fps} FPS` : ''}`
                : inputMode === 'image'
                ? `检出 ${stats.total} · 通过 ${stats.accepted} · 拒识 ${stats.rejected}`
                : undefined
            }
          >
            {inputMode === 'image' ? (
              <>
                {/* 快捷样图 + 上传 */}
                <div className="mb-2 flex flex-wrap items-center gap-1.5">
                  {PRESET_SAMPLES.map((s) => (
                    <button
                      key={s.key}
                      type="button"
                      disabled={loadState !== 'ready' || inferBusy}
                      onClick={() => void selectSample(s.key, s.url)}
                      className="cursor-pointer rounded-full border px-2.5 py-1 text-[11px] font-semibold disabled:opacity-50"
                      style={
                        imgKey === s.key
                          ? { borderColor: 'var(--accent-primary)', background: 'var(--accent-primary-soft)', color: 'var(--accent-primary)' }
                          : { borderColor: 'var(--border-subtle)', color: 'var(--text-secondary)' }
                      }
                    >
                      {s.label}
                    </button>
                  ))}
                  <button
                    type="button"
                    disabled={loadState !== 'ready' || inferBusy}
                    onClick={() => uploadInputRef.current?.click()}
                    className="flex cursor-pointer items-center gap-1 rounded-full border px-2.5 py-1 text-[11px] font-semibold disabled:opacity-50"
                    style={{ borderColor: 'var(--border-subtle)', color: 'var(--text-secondary)' }}
                  >
                    <ImagePlus className="h-3.5 w-3.5" /> 上传本地图片
                  </button>
                  <input
                    ref={uploadInputRef}
                    type="file"
                    accept="image/*"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) {
                        const url = URL.createObjectURL(f);
                        const img = new Image();
                        img.onload = () => {
                          setImgEl(img);
                          void runInferenceOn(img, 'upload');
                          URL.revokeObjectURL(url);
                        };
                        img.src = url;
                      }
                      e.target.value = '';
                    }}
                  />
                  {inferBusy && (
                    <span className="text-[11px]" style={{ color: 'var(--sem-anchor)' }}>
                      推理中…
                    </span>
                  )}
                </div>
                <canvas
                  ref={stageCanvasRef}
                  aria-label={FACE_STAGE_LABELS[inspectStage]}
                  onClick={handleStageClick}
                  className="max-h-[420px] max-w-full cursor-pointer rounded-lg shadow-md"
                />
              </>
            ) : (
              <div className="space-y-2">
                <div className="flex flex-wrap items-center gap-2">
                  {!cameraActive ? (
                    <button
                      type="button"
                      disabled={loadState !== 'ready'}
                      onClick={() => void startCamera()}
                      className="flex cursor-pointer items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold text-white disabled:opacity-50"
                      style={{ background: 'var(--sem-inlier)' }}
                    >
                      <Camera className="h-4 w-4" /> 开启摄像头
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={stopCamera}
                      className="flex cursor-pointer items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold text-white"
                      style={{ background: 'var(--sem-outlier)' }}
                    >
                      <CameraOff className="h-4 w-4" /> 停止摄像头
                    </button>
                  )}
                </div>
                {cameraError && (
                  <div className="rounded-lg px-2.5 py-2 text-[11px] leading-relaxed" style={{ background: 'rgba(225,29,72,0.08)', color: 'var(--sem-outlier)' }}>
                    {cameraError}
                  </div>
                )}
                <div className="relative inline-block overflow-hidden rounded-lg shadow-md">
                  <video ref={videoRef} playsInline muted className="block max-h-[400px] max-w-full" style={{ transform: 'scaleX(-1)' }} />
                  <canvas ref={camCanvasRef} aria-label={FACE_STAGE_LABELS[inspectStage]} onClick={handleStageClick}
                    className="absolute inset-0 h-full w-full cursor-pointer" />
                </div>
              </div>
            )}
          </CanvasViewport>
        </div>

        {/* ===== 区域 C：阈值闸门与系统联调控制台 ===== */}
        <aside className="space-y-3 xl:col-span-4">
          {inspectStage === 1 && (
            <div className="spectral-panel space-y-2 p-3.5 text-xs">
              <div className="font-bold" style={{ color: 'var(--text-primary)' }}>选中人脸 · 160×160 对齐裁剪</div>
              {selectedFace ? (
                <canvas ref={alignedCanvasRef} width={160} height={160} aria-label="160×160 对齐人脸"
                  className="mx-auto block max-w-full rounded-lg" style={{ background: 'var(--bg-surface-alt)' }} />
              ) : <div style={{ color: 'var(--text-muted)' }}>等待画面中出现人脸</div>}
            </div>
          )}
          {inspectStage === 2 && (selectedFace ? (
            <FaceEmbeddingPanel face={selectedFace} gallery={gallery} />
          ) : (
            <div className="spectral-panel p-3.5 text-xs" style={{ color: 'var(--text-muted)' }}>等待画面中出现人脸以显示 128D 嵌入</div>
          ))}
          <div className="spectral-panel space-y-3 p-3.5 text-xs">
            <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
              阈值闸门与检测参数
            </div>

            <div>
              <div className="mb-1 flex justify-between">
                <span>开集判定阈值 τ</span>
                <span className="mono font-bold" style={{ color: 'var(--accent-primary)' }}>
                  {tau.toFixed(2)}
                </span>
              </div>
              <input type="range" min={0.3} max={0.85} step={0.01} value={tau} onChange={(e) => setTau(Number(e.target.value))} />
              <div className="text-[10px] leading-relaxed" style={{ color: 'var(--text-muted)' }}>
                ResNet-34 128D 嵌入空间：同人距离典型 0.25~0.50，异人 0.60~0.95（与上机 6 FaceNet 的 τ=0.95 尺度不同，两套网络不可混用阈值）
              </div>
            </div>

            <div className="flex items-center justify-between gap-2">
              <span>检测器</span>
              <div className="flex gap-1">
                {(
                  [
                    ['ssd', 'SSD 高精度'],
                    ['tiny', 'TinyFace 极速'],
                  ] as const
                ).map(([d, label]) => (
                  <button
                    key={d}
                    type="button"
                    onClick={() => setDetector(d)}
                    className="cursor-pointer rounded-full border px-2 py-0.5 text-[10.5px] font-bold"
                    style={
                      detector === d
                        ? { background: 'var(--accent-primary)', color: '#fff', borderColor: 'transparent' }
                        : { background: '#fff', borderColor: 'var(--border-subtle)' }
                    }
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="mb-1 flex justify-between">
                <span>最小检测置信度 conf_det</span>
                <span className="mono font-bold">{minConf.toFixed(2)}</span>
              </div>
              <input type="range" min={0.2} max={0.9} step={0.05} value={minConf} onChange={(e) => setMinConf(Number(e.target.value))} />
            </div>

            <div className="flex items-center justify-between gap-2">
              <span>关键点视图</span>
              <div className="flex gap-1">
                {(
                  [
                    ['5', '5 点'],
                    ['68', '68 点'],
                    ['off', '隐藏'],
                  ] as const
                ).map(([v, label]) => (
                  <button
                    key={v}
                    type="button"
                    onClick={() => setLandmarkView(v)}
                    className="cursor-pointer rounded-full border px-2 py-0.5 text-[10.5px] font-bold"
                    style={
                      landmarkView === v
                        ? { background: 'var(--accent-primary)', color: '#fff', borderColor: 'transparent' }
                        : { background: '#fff', borderColor: 'var(--border-subtle)' }
                    }
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* 选中人脸 1:N 排行卡 */}
          {inspectStage === 3 && selectedFace && (
            <div className="spectral-panel space-y-2 p-3.5 text-xs">
              <div className="flex items-center gap-2">
                {selectedFace.cropDataUrl && (
                  <img src={selectedFace.cropDataUrl} alt="选中人脸" className="h-11 w-11 rounded-lg border object-cover" style={{ borderColor: selectedFace.accepted ? 'var(--sem-inlier)' : 'var(--sem-outlier)' }} />
                )}
                <div className="flex-1">
                  <div className="font-bold" style={{ color: 'var(--text-primary)' }}>
                    选中人脸 1:N 距离排行
                  </div>
                  <div className="flex items-center gap-1.5">
                    <span className="mono" style={{ color: 'var(--text-muted)' }}>
                      conf={selectedFace.score.toFixed(2)}
                    </span>
                    <span
                      className="flex items-center gap-0.5 rounded-full px-1.5 py-0.5 text-[10px] font-bold"
                      style={{
                        background: selectedFace.accepted ? 'rgba(5,150,105,0.1)' : 'rgba(225,29,72,0.1)',
                        color: selectedFace.accepted ? 'var(--sem-inlier)' : 'var(--sem-outlier)',
                      }}
                    >
                      {selectedFace.accepted ? <UserCheck className="h-3 w-3" /> : <UserX className="h-3 w-3" />}
                      {selectedFace.accepted ? '识别通过' : '未知拒识'}
                    </span>
                  </div>
                </div>
              </div>

              {selectedFace.rankings.length === 0 && (
                <div style={{ color: 'var(--text-muted)' }}>底库为空，所有人脸一律判为 Unknown</div>
              )}
              {selectedFace.rankings.map((r) => {
                const ratio = Math.min(1, r.minDistance / 1.0);
                const tauPos = Math.min(1, tau / 1.0) * 100;
                return (
                  <div key={r.identityId} className="space-y-0.5">
                    <div className="flex justify-between text-[11px]">
                      <span className="font-semibold" style={{ color: 'var(--text-secondary)' }}>
                        {r.name}
                        <span className="ml-1" style={{ color: 'var(--text-muted)' }}>({r.sampleCount}样本)</span>
                      </span>
                      <span className="mono font-bold" style={{ color: r.minDistance < tau ? 'var(--sem-inlier)' : 'var(--sem-outlier)' }}>
                        {r.minDistance.toFixed(3)}
                      </span>
                    </div>
                    <div className="relative h-2.5 overflow-hidden rounded-full" style={{ background: 'var(--border-subtle)' }}>
                      <div
                        className="h-full rounded-full"
                        style={{
                          width: `${ratio * 100}%`,
                          background: r.minDistance < tau ? 'var(--sem-inlier)' : 'var(--sem-outlier)',
                        }}
                      />
                      <div
                        className="absolute top-0 h-full w-0.5"
                        style={{ left: `${tauPos}%`, background: 'var(--sem-anchor)' }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          {/* 终端风格系统输出 */}
          <div
            className="mono overflow-hidden rounded-xl border text-[11px]"
            style={{ borderColor: 'var(--border-subtle)', background: darkSlot ? '#0B1020' : '#FFFFFF' }}
          >
            <div
              className="border-b px-2.5 py-1.5 font-bold"
              style={{ borderColor: 'var(--border-subtle)', color: darkSlot ? '#94A3B8' : '#64748B' }}
            >
              系统实时输出 · 检出 {stats.total}
              {inspectStage === 3 && ` · 通过 ${stats.accepted} · 拒识 ${stats.rejected}`}
              {lastInferMs != null && ` · ${lastInferMs.toFixed(0)}ms`}
            </div>
            <div className="max-h-[150px] overflow-y-auto">
              {faces.map((f, i) => (
                <div
                  key={f.id}
                  onClick={() => selectFace(f)}
                  className="flex cursor-pointer items-center gap-2 border-b px-2.5 py-1 last:border-b-0"
                  style={{
                    borderColor: 'var(--border-subtle)',
                    background: f.id === selectedFaceId ? 'rgba(6,182,212,0.08)' : undefined,
                  }}
                >
                  <span style={{ color: darkSlot ? '#E2E8F0' : '#1E293B' }}>face#{i + 1}</span>
                  <span style={{ color: darkSlot ? '#94A3B8' : '#64748B' }}>conf={f.score.toFixed(2)}</span>
                  {inspectStage === 3 && <>
                    <span style={{ color: darkSlot ? '#94A3B8' : '#64748B' }}>
                      d_min={f.bestMatch ? f.bestMatch.minDistance.toFixed(3) : '--'}
                    </span>
                    <span className="ml-auto font-bold" style={{ color: f.accepted ? 'var(--sem-inlier)' : 'var(--sem-outlier)' }}>
                      {f.displayLabel}
                    </span>
                  </>}
                </div>
              ))}
              {faces.length === 0 && (
                <div className="px-2.5 py-2" style={{ color: 'var(--text-muted)' }}>
                  {inputMode === 'camera' && !cameraActive ? '摄像头未开启' : '当前画面未检测到人脸'}
                </div>
              )}
            </div>
          </div>
        </aside>
      </div>

      {/* ===== 实时推理流水线（仅在每帧推理完成、状态刷新时更新） ===== */}
      <ProcessFlowStrip
        title="实时端到端流水线 · 每完成一帧推理刷新一次"
        currentStep={inspectStage}
        onStepSelect={handleStageSelect}
        nodes={[
          {
            id: 'detect',
            title: '① 人脸检测',
            inputLabel: `${detector === 'ssd' ? 'SSD 高精度' : 'TinyFace 极速'} · conf≥${minConf.toFixed(2)}`,
            outputLabel: `检出 ${stats.total} 张脸`,
            shapeBadge: `${lastInferMs != null ? Math.round(lastInferMs) : '--'} ms`,
            latencyLabel: inputMode === 'camera' && cameraActive ? `${fps} FPS` : undefined,
          },
          {
            id: 'align',
            title: '② 关键点定位对齐',
            inputLabel: `${shownLandmarks === '68' ? '68 点' : '5 点'} 相似变换`,
            outputLabel: selectedFace ? '已对齐裁剪 160²' : '无选中人脸',
            shapeBadge: shownLandmarks === 'off' ? '隐藏' : shownLandmarks === '68' ? '68pt' : '5pt',
            thumbnailUrl: selectedFace?.cropDataUrl || undefined,
          },
          {
            id: 'embed',
            title: '③ ResNet-34 128D 嵌入',
            inputLabel: `对齐脸 L2 归一化`,
            outputLabel: `‖e‖₂=1 · ${backend === 'webgl' ? 'WebGL' : backend === 'cpu' ? 'CPU' : '待加载'}`,
            shapeBadge: '128D',
          },
          {
            id: 'gate',
            title: '④ Top-K 最近邻 · τ 闸门',
            inputLabel: `底库 ${gallery.length} 身份 / ${totalSamples} 样本`,
            outputLabel: selectedFace?.bestMatch
              ? `d_min=${selectedFace.bestMatch.minDistance.toFixed(3)} ${selectedFace.bestMatch.minDistance < tau ? '<' : '≥'} τ=${tau.toFixed(2)}`
              : `${stats.accepted} 通过 / ${stats.rejected} 拒识`,
            shapeBadge: selectedFace?.accepted ? '识别通过' : 'Unknown',
            retentionPercent: stats.total > 0 ? (stats.accepted / stats.total) * 100 : undefined,
          },
        ]}
      />
    </div>
  );
};

export default FaceLiveSystemLab;
