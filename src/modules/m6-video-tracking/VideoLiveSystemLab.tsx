import { CameraDevicePicker } from '../../components/workbench/CameraDevicePicker';
import { useCameraStream } from '../../components/workbench/useCameraStream';
import { IMAGE_TYPES, useLocalImage } from '../../components/workbench/useLocalImage';
import { classLabel, trackColor, drawActionOverlay, drawMotOverlay, type InspectStage, type ActionPoints } from './liveOverlays';
import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  Camera,
  CameraOff,
  Film,
  ImagePlus,
  Play,
  RefreshCw,
  Square,
  Target,
  Video,
} from 'lucide-react';
import { CanvasViewport } from '../../components/workbench/CanvasViewport';
import { AlgorithmFlowchartPanel } from '../../components/workbench/AlgorithmFlowchartPanel';
import { LIVE_ACTION_FLOWCHART, LIVE_MOT_FLOWCHART } from './flowcharts';
import { ProcessFlowStrip } from '../../components/workbench/ProcessFlowStrip';
import { FormulaCodeCard } from '../../components/workbench/FormulaCodeCard';
import { MatrixHeatmap } from '../../components/charts/MatrixHeatmap';
import { resolveAssetUrl } from '../../core/assetLoader';
import type { AlgorithmLabProps } from '../../core/types';
import {
  ACTION_CLASSES,
  ACTION_LABEL_CN,
  OnlineActionRecognizer,
  OnlinePoseKalmanSmoother,
  computePoseAnchorCenter,
  selectPrimaryPose,
  type ActionFrameResult,
} from '../../core/algorithms/liveActionEngine';
import {
  DEFAULT_ONLINE_MOT_OPTIONS,
  OnlineDeepSortTracker,
  type LiveDetection,
  type OnlineMotUpdateResult,
} from '../../core/algorithms/liveMotTracker';
import {
  detectObjectsOnImage,
  detectObjectsOnVideo,
  detectPoseOnImage,
  detectPoseOnVideo,
  disposeVisionRuntime,
  loadObjectDetector,
  loadPoseLandmarker,
  type LiveObjectDetection,
  type VisionBackend,
} from '../../core/algorithms/visionLiveRuntime';

// ---------------------------------------------------------------------
// 常量定义
// ---------------------------------------------------------------------
/** 双核心模式 */
type LabMode = 'action' | 'mot';
/** 输入源类型 */
type SourceKind = 'sample' | 'upload' | 'camera';
/** 上传内容类型 */
type Upload = { kind: 'video'; url: string; name: string }
  | { kind: 'image'; image: HTMLImageElement; name: string };
/** 模型加载状态 */
type LoadState = 'idle' | 'loading' | 'ready' | 'error';
/** 右侧检视区 Tab */
type InspectorTab = 'live' | 'formula' | 'guide';
type StageData = {
  inferenceMs: number;
  fpsVal: number;
  staticImage: boolean;
} & (
  | { mode: 'action'; points: ActionPoints; result: ActionFrameResult }
  | { mode: 'mot'; detections: LiveDetection[]; result: OnlineMotUpdateResult }
);
type StageFrame = StageData & { image: HTMLCanvasElement };

const STAGE_CAPTIONS = {
  action: [
    '输入帧 · FPS 与画面分辨率',
    'MediaPipe 原始 33 点 · 淡红连线与红色关节点',
    '卡尔曼去抖对比 · 红色原始点、绿色平滑骨骼、琥珀色外推环',
    '几何特征与滑窗投票 · 肘膝角度与肩中点到髋中点的基准线',
    '动作标签与计数 · 绿色骨骼，琥珀色外推环',
  ],
  mot: [
    '输入帧 · FPS 与画面分辨率',
    'EfficientDet 检测 · 当前帧类别及置信度',
    '卡尔曼预测与外观 · 青色虚线预测框、速度箭头和 64 维 RGB 直方图',
    '联合代价与匹配 · 翠绿线为匹配，红色虚线为门控拒配',
    '轨迹状态与尾迹 · 彩色确认框、青色预测框、红色保活框',
  ],
};

/** 内置样例视频（直接复用 M06 已有 H.264 资产，保证没摄像头也能秒玩全套实时推理） */
const SAMPLE_VIDEOS = [
  { id: 'pose', label: 'pose.mp4 · 街头姿态', path: 'data/m6-video/i3d/pose.mp4' },
  { id: 'archery', label: 'archery.mp4 · 射箭动作', path: 'data/m6-video/i3d/archery.mp4' },
  { id: 'mot', label: 'vtest_mot.mp4 · 街景行人', path: 'data/m6-video/mot/vtest_mot.mp4' },
] as const;

/** 目标跟踪类别过滤 */
type ClassFilter = 'all' | 'person' | 'desk';

const DESK_CLASSES = ['cup', 'cell phone', 'book', 'laptop', 'bottle'];

// ---------------------------------------------------------------------
// 组件
// ---------------------------------------------------------------------
export const VideoLiveSystemLab: React.FC<AlgorithmLabProps> = ({ initialView, focusMode }) => {
  // ===== 模式与输入源 =====
  const focusedMode = focusMode === 'mot' || focusMode === 'action' ? focusMode : undefined;
  const [selectedMode, setMode] = useState<LabMode>(initialView === 'mot' ? 'mot' : 'action');
  const mode = focusedMode ?? selectedMode;
  const [source, setSource] = useState<SourceKind>('sample');
  const [sampleId, setSampleId] = useState<string>(mode === 'mot' ? 'mot' : 'pose');
  const [upload, setUpload] = useState<Upload | null>(null);
  const uploadKind = upload?.kind;
  const uploadName = upload?.name;
  const [mirror, setMirror] = useState<boolean>(true);

  // ===== 模型加载状态 =====
  const [loadState, setLoadState] = useState<LoadState>('idle');
  const [loadStage, setLoadStage] = useState<string>('');
  const [loadError, setLoadError] = useState<string>('');
  const [videoError, setVideoError] = useState('');
  const [videoAttempt, setVideoAttempt] = useState(0);
  const [backend, setBackend] = useState<VisionBackend | null>(null);

  // ===== 实时指标 =====
  const [fps, setFps] = useState<number>(0);
  const [inferMs, setInferMs] = useState<number>(0);
  const [running, setRunning] = useState<boolean>(false);

  // ===== 模式 1：姿态与动作识别参数 =====
  const [kalmanEnabled, setKalmanEnabled] = useState<boolean>(true);
  const [showRawPoints, setShowRawPoints] = useState<boolean>(false);
  const [showAngles, setShowAngles] = useState<boolean>(true);
  const [processNoiseQ, setProcessNoiseQ] = useState<number>(1e-6);
  const [measurementNoiseR, setMeasurementNoiseR] = useState<number>(1e-4);
  const [minVisibility, setMinVisibility] = useState<number>(0.5);
  const [actionResult, setActionResult] = useState<ActionFrameResult | null>(null);
  const [jitterPct, setJitterPct] = useState<number>(0);
  const [rawJitterRms, setRawJitterRms] = useState<number>(0);

  // ===== 模式 2：目标检测与 DeepSORT 参数 =====
  const [classFilter, setClassFilter] = useState<ClassFilter>('all');
  const [scoreThreshold, setScoreThreshold] = useState<number>(0.4);
  const [iouWeight, setIouWeight] = useState<number>(DEFAULT_ONLINE_MOT_OPTIONS.iouWeight);
  const [gateThreshold, setGateThreshold] = useState<number>(DEFAULT_ONLINE_MOT_OPTIONS.gateThreshold);
  const [maxAge, setMaxAge] = useState<number>(DEFAULT_ONLINE_MOT_OPTIONS.maxAge);
  const [trailLen, setTrailLen] = useState<number>(DEFAULT_ONLINE_MOT_OPTIONS.trailLen);
  const [showPredicted, setShowPredicted] = useState<boolean>(true);
  const [focusedTrackId, setFocusedTrackId] = useState<number | null>(null);
  const [motResult, setMotResult] = useState<OnlineMotUpdateResult | null>(null);

  // ===== 界面状态 =====
  const [activeTab, setActiveTab] = useState<InspectorTab>('live');
  const [inspectStage, setInspectStage] = useState<InspectStage>(4);
  const [darkSlot, setDarkSlot] = useState<boolean>(true);
  const [stageSize, setStageSize] = useState<{ w: number; h: number }>({ w: 640, h: 360 });

  // ===== 引用 =====
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const stageCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const workCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const lastStageFrameRef = useRef<StageFrame | null>(null);
  const rafRef = useRef<number | null>(null);
  const runningRef = useRef<boolean>(false);
  const loopVersion = useRef(0);
  const uploadInputRef = useRef<HTMLInputElement | null>(null);
  const lastTickRef = useRef<number>(0);
  const fpsEmaRef = useRef<number>(0);
  const primaryPoseCenterRef = useRef<{ x: number; y: number } | null>(null);
  /** 上一次已推理的视频时间戳：避免高刷屏对同一静止帧重复推理 */
  const lastVideoTimeRef = useRef<number>(-1);
  /** 组件是否仍挂载：卸载后禁止回写状态与启动残留循环 */
  const mountedRef = useRef<boolean>(true);
  /** 静态图模式下已加载的图片，供关键参数变化时重新推理 */
  const staticImgRef = useRef<HTMLImageElement | null>(null);
  const staticRequestRef = useRef(0);

  const [{ smoother, recognizer, tracker }] = useState(() => ({
    smoother: new OnlinePoseKalmanSmoother(),
    recognizer: new OnlineActionRecognizer(),
    tracker: new OnlineDeepSortTracker(),
  }));

  // 供异步循环读取最新参数，避免闭包陈旧
  const modeRef = useRef(mode);
  modeRef.current = mode;
  const inspectStageRef = useRef(inspectStage);
  inspectStageRef.current = inspectStage;
  const sourceRef = useRef(source);
  sourceRef.current = source;
  const mirrorRef = useRef(mirror);
  mirrorRef.current = mirror;
  const backendRef = useRef<VisionBackend | null>(backend);
  backendRef.current = backend;
  const kalmanEnabledRef = useRef(kalmanEnabled);
  kalmanEnabledRef.current = kalmanEnabled;
  const showRawRef = useRef(showRawPoints);
  showRawRef.current = showRawPoints;
  const showAnglesRef = useRef(showAngles);
  showAnglesRef.current = showAngles;
  const qRef = useRef(processNoiseQ);
  qRef.current = processNoiseQ;
  const rRef = useRef(measurementNoiseR);
  rRef.current = measurementNoiseR;
  const minVisRef = useRef(minVisibility);
  minVisRef.current = minVisibility;
  const classFilterRef = useRef(classFilter);
  classFilterRef.current = classFilter;
  const scoreRef = useRef(scoreThreshold);
  scoreRef.current = scoreThreshold;
  const showPredictedRef = useRef(showPredicted);
  showPredictedRef.current = showPredicted;
  const focusedRef = useRef(focusedTrackId);
  focusedRef.current = focusedTrackId;
  const maxAgeRef = useRef(maxAge);
  maxAgeRef.current = maxAge;
  const trailLenRef = useRef(trailLen);
  trailLenRef.current = trailLen;

  // 跟踪器超参数实时同步（不重置已有轨迹）
  useEffect(() => {
    tracker.setOptions({
      iouWeight,
      appearanceWeight: Number((1 - iouWeight).toFixed(4)),
      gateThreshold,
      maxAge,
      trailLen,
    });
  }, [tracker, iouWeight, gateThreshold, maxAge, trailLen]);

  // -------------------------------------------------------------------
  // 工具：清空引擎与绘制
  // -------------------------------------------------------------------
  const resetEngines = useCallback(() => {
    const hadFrame = lastStageFrameRef.current !== null;
    smoother.reset();
    recognizer.reset();
    tracker.reset();
    primaryPoseCenterRef.current = null;
    lastStageFrameRef.current = null;
    if (hadFrame && stageCanvasRef.current) {
      const c = stageCanvasRef.current;
      const ctx = c.getContext('2d');
      ctx?.clearRect(0, 0, c.width, c.height);
    }
    setActionResult(null);
    setMotResult(null);
    setFocusedTrackId(null);
    setJitterPct(0);
    setRawJitterRms(0);
  }, [smoother, recognizer, tracker]);

  /** 镜像仅在摄像头模式下生效；内置样例视频与上传内容不做任何翻转 */
  const isMirrored = useCallback(
    () => sourceRef.current === 'camera' && mirrorRef.current,
    [],
  );

  const pauseLoop = useCallback(() => {
    loopVersion.current++;
    runningRef.current = false;
    setRunning(false);
    if (rafRef.current != null) window.cancelAnimationFrame(rafRef.current);
    rafRef.current = null;
    videoRef.current?.pause();
    fpsEmaRef.current = 0;
    setFps(0);
  }, []);

  const stopPlayback = useCallback(() => {
    pauseLoop();
    lastVideoTimeRef.current = -1;
    const video = videoRef.current;
    if (video?.hasAttribute('src')) {
      video.removeAttribute('src');
      video.load();
    }
  }, [pauseLoop]);

  const ensureWorkCanvas = useCallback((): HTMLCanvasElement => {
    if (!workCanvasRef.current) {
      workCanvasRef.current = document.createElement('canvas');
    }
    return workCanvasRef.current;
  }, []);

  /** 把当前视频帧（未镜像）画到离屏工作画布，作为显示与外观特征提取的统一来源 */
  const syncWorkCanvas = useCallback(
    (source: HTMLVideoElement | HTMLImageElement, w: number, h: number): CanvasRenderingContext2D | null => {
      const wc = ensureWorkCanvas();
      if (wc.width !== w || wc.height !== h) {
        wc.width = w;
        wc.height = h;
      }
      const ctx = wc.getContext('2d', { willReadFrequently: true });
      if (!ctx) return null;
      ctx.drawImage(source, 0, 0, w, h);
      return ctx;
    },
    [ensureWorkCanvas],
  );

  /** 把工作画布帧绘制到舞台画布（摄像头开启镜像时水平翻转画面，文字保持正向可读） */
  const drawFrameToStage = useCallback(
    (ctx: CanvasRenderingContext2D, image: HTMLCanvasElement) => {
      const { width: w, height: h } = image;
      if (isMirrored()) {
        ctx.save();
        ctx.translate(w, 0);
        ctx.scale(-1, 1);
        ctx.drawImage(image, 0, 0, w, h);
        ctx.restore();
      } else {
        ctx.drawImage(image, 0, 0, w, h);
      }
    },
    [isMirrored],
  );

  /** 准备舞台画布尺寸并返回 2D 上下文 */
  const prepareStage = useCallback((w: number, h: number): CanvasRenderingContext2D | null => {
    const c = stageCanvasRef.current;
    if (!c) return null;
    if (c.width !== w || c.height !== h) {
      c.width = w;
      c.height = h;
    }
    return c.getContext('2d');
  }, []);

  /** 画面左上角性能 HUD（后端读取 ref，避免 loopTick 闭包陈旧导致永久显示 --） */
  const drawHud = useCallback(
    (ctx: CanvasRenderingContext2D, w: number, h: number, ms: number, fpsVal: number, stage: InspectStage) => {
      const compact = w < 420;
      const text = stage === 0 ? `${fpsVal.toFixed(1)} FPS · ${w}×${h}` : `${fpsVal.toFixed(1)} FPS · 推理 ${ms.toFixed(0)} ms · ${
        modeRef.current === 'action' ? '姿态动作' : '检测跟踪'
      } / ${backendRef.current ?? '--'}`;
      ctx.font = compact ? 'bold 10px monospace' : 'bold 12px monospace';
      const pad = compact ? 10 : 14;
      const hudHeight = compact ? 18 : 22;
      const tw = Math.min(w - 12, ctx.measureText(text).width + pad);
      ctx.fillStyle = 'rgba(15, 23, 42, 0.72)';
      ctx.fillRect(6, 6, tw, hudHeight);
      ctx.fillStyle = '#E2E8F0';
      ctx.textBaseline = 'middle';
      ctx.fillText(text, 6 + pad / 2, 6 + hudHeight / 2, tw - pad);
    },
    [],
  );

  // -------------------------------------------------------------------
  // 类别过滤
  // -------------------------------------------------------------------
  const filterDetections = useCallback(
    (dets: LiveObjectDetection[]): LiveDetection[] => {
      const f = classFilterRef.current;
      if (f === 'all') return dets.map((d) => ({ ...d }));
      const allow = f === 'person' ? ['person'] : DESK_CLASSES;
      return dets.filter((d) => allow.includes(d.className)).map((d) => ({ ...d }));
    },
    [],
  );

  // -------------------------------------------------------------------
  // 单帧推理（视频）
  // -------------------------------------------------------------------
  const paintStageFrame = useCallback(() => {
    const frame = lastStageFrameRef.current;
    if (!frame || frame.mode !== modeRef.current) return;
    const { width: w, height: h } = frame.image;
    const ctx = prepareStage(w, h);
    if (!ctx) return;
    const stage = inspectStageRef.current;
    ctx.save();
    drawFrameToStage(ctx, frame.image);
    if (frame.mode === 'action') {
      drawActionOverlay(ctx, w, h, frame.points, frame.result, stage, {
        mirrored: isMirrored(), showRaw: showRawRef.current, showAngles: showAnglesRef.current,
      });
    } else {
      drawMotOverlay(ctx, w, frame.result, frame.detections, stage, frame.staticImage, {
        mirrored: isMirrored(), focus: focusedRef.current, maxAge: maxAgeRef.current,
        showPredicted: showPredictedRef.current,
      });
    }
    drawHud(ctx, w, h, frame.inferenceMs, frame.fpsVal, stage);
    ctx.restore();
  }, [drawFrameToStage, drawHud, isMirrored, prepareStage]);

  const presentStageFrame = useCallback((data: StageData) => {
    const image = workCanvasRef.current;
    if (!image) return;
    // 轮换两块离屏画布，展示帧在下一次推理期间仍能独立重绘。
    workCanvasRef.current = lastStageFrameRef.current?.image ?? null;
    lastStageFrameRef.current = { ...data, image };
    paintStageFrame();
  }, [paintStageFrame]);

  // 静态上传与暂停视频共用最近的推理结果，仅重绘显示层。
  useEffect(() => {
    paintStageFrame();
  }, [inspectStage, mirror, showRawPoints, showAngles, showPredicted, focusedTrackId, paintStageFrame]);

  const readFrameFps = useCallback(() => {
    const now = performance.now();
    const delta = now - lastTickRef.current;
    lastTickRef.current = now;
    const value = delta > 0 ? Math.min(120, 1000 / delta) : 0;
    const smooth = fpsEmaRef.current === 0 ? value : fpsEmaRef.current * 0.7 + value * 0.3;
    fpsEmaRef.current = smooth;
    setFps(smooth);
    return smooth;
  }, []);

  const processVideoFrame = useCallback(
    async (video: HTMLVideoElement, version: number) => {
      const w = video.videoWidth;
      const h = video.videoHeight;
      if (w <= 0 || h <= 0) return;

      // 首帧元数据就绪后同步真实分辨率，避免分镜条长期停留在 640×360 兜底值
      setStageSize((prev) => (prev.w === w && prev.h === h ? prev : { w, h }));

      const workCtx = syncWorkCanvas(video, w, h);
      if (!workCtx) return;

      const frameMode = modeRef.current;
      const looped = lastVideoTimeRef.current >= 0 && video.currentTime < lastVideoTimeRef.current;

      if (frameMode === 'action') {
        const timeMs = video.currentTime * 1000;
        const { poses, inferenceMs } = await detectPoseOnVideo(video, sourceRef.current === 'camera' ? 1 : 2);
        // 推理返回后复核循环与模式，避免快速切换时旧结果回写覆盖新模式状态
        if (version !== loopVersion.current || !runningRef.current || modeRef.current !== frameMode || !mountedRef.current) return;
        if (looped) {
          smoother.reset();
          primaryPoseCenterRef.current = null;
        }
        const raw = selectPrimaryPose(poses, {
          minVisibility: minVisRef.current,
          previousCenter: primaryPoseCenterRef.current ?? undefined,
        });
        const smoothed = smoother.update(raw, {
          enabled: kalmanEnabledRef.current,
          processNoiseQ: qRef.current,
          measurementNoiseR: rRef.current,
          minVisibility: minVisRef.current,
        });
        primaryPoseCenterRef.current = computePoseAnchorCenter(smoothed.points, minVisRef.current);
        const result = recognizer.update(smoothed.points, smoothed.jitterReductionPct, {
          raw,
          timeMs,
          minVisibility: minVisRef.current,
          poseSwitched: smoothed.didReset,
          aspectRatio: w / h,
        });
        setActionResult(result);
        setJitterPct(smoothed.jitterReductionPct);
        setRawJitterRms(smoothed.rawJitterRms);
        setInferMs(inferenceMs);

        presentStageFrame({ mode: 'action', points: smoothed.points, result, inferenceMs, fpsVal: readFrameFps(), staticImage: false });
      } else {
        const { detections, inferenceMs } = await detectObjectsOnVideo(video, scoreRef.current);
        if (version !== loopVersion.current || !runningRef.current || modeRef.current !== frameMode || !mountedRef.current) return;
        if (looped) {
          // 视频循环回到开头时清空上一轮轨迹，防止跨轮次错乱尾迹与满屏保活红框
          tracker.reset();
          setFocusedTrackId(null);
        }
        const live = filterDetections(detections);
        // 外观直方图基于未镜像帧与未镜像检测框，保证关联正确
        const rgba = workCtx.getImageData(0, 0, w, h).data;
        const res = tracker.update(live, rgba, w, h);
        setMotResult(res);
        setInferMs(inferenceMs);

        presentStageFrame({ mode: 'mot', detections: live, result: res, inferenceMs, fpsVal: readFrameFps(), staticImage: false });
      }
    },
    [filterDetections, presentStageFrame, readFrameFps, recognizer, smoother, syncWorkCanvas, tracker],
  );

  // -------------------------------------------------------------------
  // 实时循环
  // -------------------------------------------------------------------
  const startLoop = useCallback(() => {
    if (runningRef.current) return;
    const version = ++loopVersion.current;
    runningRef.current = true;
    setRunning(true);
    lastTickRef.current = performance.now();
    // 每次推理完成后才排下一帧，旧循环在切源后不能重新启动。
    const tick = async () => {
      if (version !== loopVersion.current) return;
      const video = videoRef.current;
      if (video && video.readyState >= 2 && !video.paused && !video.ended &&
          video.currentTime !== lastVideoTimeRef.current) {
        const time = video.currentTime;
        try {
          await processVideoFrame(video, version);
          if (version === loopVersion.current) lastVideoTimeRef.current = time;
        } catch {
          // 单帧推理失败不中断循环
        }
      }
      if (version === loopVersion.current) rafRef.current = window.requestAnimationFrame(tick);
    };
    rafRef.current = window.requestAnimationFrame(tick);
  }, [processVideoFrame]);

  /** 从暂停态恢复：重新播放视频（保留 src）后重启推理循环 */
  // 模型就绪和视频可解码是两个独立状态。只有自动播放策略拦截才保留手动继续入口。
  const reportVideoFailure = useCallback((err?: unknown) => {
    if (sourceRef.current === 'camera') return;
    if (err instanceof DOMException && err.name === 'NotAllowedError') return;
    pauseLoop();
    setVideoError(sourceRef.current === 'upload'
      ? '视频解码失败，请检查文件是否损坏，或重新选择浏览器支持的视频。'
      : '样例视频加载失败，请重试或切换样例。');
  }, [pauseLoop]);

  const resumeLoop = useCallback(async () => {
    const v = videoRef.current;
    if (!v || !v.src) return;
    const version = loopVersion.current;
    try {
      await v.play();
    } catch (err) {
      if (version === loopVersion.current && mountedRef.current) reportVideoFailure(err);
      return;
    }
    if (version !== loopVersion.current) return;
    lastVideoTimeRef.current = -1;
    startLoop();
  }, [startLoop, reportVideoFailure]);

  // -------------------------------------------------------------------
  // 模型按需懒加载
  // -------------------------------------------------------------------
  const ensureModel = useCallback(
    async (targetMode: LabMode, isCurrent: () => boolean): Promise<boolean> => {
      setLoadState('loading');
      setLoadError('');
      try {
        const onStage = (msg: string) => { if (isCurrent()) setLoadStage(msg); };
        const { backend: be } =
          targetMode === 'action'
            ? await loadPoseLandmarker(onStage)
            : await loadObjectDetector(onStage);
        if (!isCurrent()) return false;
        setBackend(be);
        setLoadState('ready');
        setLoadStage('');
        return true;
      } catch (err) {
        if (!isCurrent()) return false;
        setLoadState('error');
        setLoadError(
          `离线模型加载失败：${err instanceof Error ? err.message : String(err)}。请确认 public/models/mediapipe/ 下模型与 WASM 文件完整（可运行 npm run sync-vision-models 重新同步）`,
        );
        return false;
      }
    },
    [],
  );

  // -------------------------------------------------------------------
  // 静态图：一次性真推理（关键参数变化时可重复调用）
  // -------------------------------------------------------------------
  const runStaticImageInference = useCallback(
    async (img: HTMLImageElement, targetMode: LabMode): Promise<void> => {
      const request = ++staticRequestRef.current;
      const isCurrent = () => mountedRef.current && modeRef.current === targetMode
        && staticImgRef.current === img && staticRequestRef.current === request;
      const w = img.naturalWidth;
      const h = img.naturalHeight;
      if (w <= 0 || h <= 0) return;

      const workCtx = syncWorkCanvas(img, w, h);
      if (!workCtx) return;
      setStageSize({ w, h });

      if (targetMode === 'action') {
        const { poses, inferenceMs } = await detectPoseOnImage(img);
        if (!isCurrent()) return;
        const raw = selectPrimaryPose(poses, { minVisibility: minVisRef.current });
        const smoothed = smoother.update(raw, {
          enabled: kalmanEnabledRef.current,
          processNoiseQ: qRef.current,
          measurementNoiseR: rRef.current,
          minVisibility: minVisRef.current,
        });
        const result = recognizer.update(smoothed.points, smoothed.jitterReductionPct, {
          raw,
          timeMs: 0,
          minVisibility: minVisRef.current,
          aspectRatio: w / h,
        });
        setActionResult(result);
        setJitterPct(smoothed.jitterReductionPct);
        setRawJitterRms(smoothed.rawJitterRms);
        setInferMs(inferenceMs);
        presentStageFrame({ mode: 'action', points: smoothed.points, result, inferenceMs, fpsVal: 0, staticImage: true });
      } else {
        const { detections, inferenceMs } = await detectObjectsOnImage(img, scoreRef.current);
        if (!isCurrent()) return;
        const live = filterDetections(detections);
        const rgba = workCtx.getImageData(0, 0, w, h).data;
        const res = tracker.update(live, rgba, w, h);
        setMotResult(res);
        setInferMs(inferenceMs);
        presentStageFrame({ mode: 'mot', detections: live, result: res, inferenceMs, fpsVal: 0, staticImage: true });
      }
    },
    [filterDetections, presentStageFrame, recognizer, smoother, syncWorkCanvas, tracker],
  );

  // -------------------------------------------------------------------
  // 输入源：样例视频 / 上传视频（自动启动）；摄像头需用户点击开启
  // -------------------------------------------------------------------
  useEffect(() => {
    setVideoError('');
    if (source === 'camera') return;
    let cancelled = false;

    const run = async () => {
      stopPlayback();
      resetEngines();
      staticImgRef.current = null;
      if (source === 'upload' && !upload) return;

      const ok = await ensureModel(mode, () => !cancelled);
      if (cancelled || !ok) return;

      if (source === 'upload' && upload?.kind === 'image') {
        // 复用校验时已解码的图片，避免为大图再创建一份解码缓冲区。
        staticImgRef.current = upload.image;
        try {
          await runStaticImageInference(upload.image, mode);
        } catch {
          if (!cancelled) {
            setLoadState('error');
            setLoadError('图片推理失败，请尝试其他图片。');
          }
        }
        return;
      }

      const video = videoRef.current;
      if (!video) return;
      video.src = source === 'upload' && upload?.kind === 'video'
        ? upload.url
        : resolveAssetUrl(SAMPLE_VIDEOS.find(s => s.id === sampleId)?.path ?? SAMPLE_VIDEOS[0].path);
      video.loop = true;
      video.muted = true;
      video.playsInline = true;
      const version = loopVersion.current;
      try {
        await video.play();
      } catch (err) {
        if (!cancelled && version === loopVersion.current) reportVideoFailure(err);
        return;
      }
      if (cancelled || !mountedRef.current || version !== loopVersion.current) return;
      lastVideoTimeRef.current = -1;
      setStageSize({ w: video.videoWidth || 640, h: video.videoHeight || 360 });
      startLoop();
    };

    void run();
    return () => {
      cancelled = true;
      setLoadState(state => state === 'loading' ? 'idle' : state);
      setLoadStage('');
      staticImgRef.current = null;
      stopPlayback();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, source, sampleId, upload, videoAttempt]);

  /** 静态图模式下关键参数变化时重新推理，保证画布与右侧面板即时联动 */
  useEffect(() => {
    const img = staticImgRef.current;
    if (!img || source !== 'upload' || uploadKind !== 'image') return;
    resetEngines();
    void runStaticImageInference(img, mode).catch(() => {
      // 单次推理失败忽略
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    classFilter,
    scoreThreshold,
    kalmanEnabled,
    processNoiseQ,
    measurementNoiseR,
    minVisibility,
  ]);

  // -------------------------------------------------------------------
  // 输入源：摄像头
  // -------------------------------------------------------------------
  const stopCameraPlayback = useCallback(() => {
    stopPlayback();
    setLoadState(state => state === 'loading' ? 'idle' : state);
    setLoadStage('');
  }, [stopPlayback]);

  const { startCamera, stopCamera, cameraPending, cameraActive, cameraError, devicePicker } = useCameraStream({
    scope: source === 'camera' ? mode : null,
    videoRef,
    prepare(isCurrent) {
      resetEngines();
      return ensureModel(mode, isCurrent);
    },
    onReady(video) {
      setStageSize({ w: video.videoWidth || 640, h: video.videoHeight || 360 });
      startLoop();
    },
    onStop: stopCameraPlayback,
  });

  /** 挂载标记：卸载后禁止回写状态与启动残留循环（兼容 StrictMode 模拟卸载） */
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  /** 组件卸载：释放摄像头流、rAF 循环与 MediaPipe 实例 */
  useEffect(
    () => () => {
      stopPlayback();
      disposeVisionRuntime();
    },
    [stopPlayback],
  );

  // -------------------------------------------------------------------
  // 上传本地视频 / 图片
  // -------------------------------------------------------------------
  const imageUpload = useLocalImage();
  const clearImage = imageUpload.clear;
  const handleUpload = (file: File) => {
    if (file.type.startsWith('video/')) {
      clearImage();
      setUpload({ kind: 'video', url: URL.createObjectURL(file), name: file.name });
    } else {
      imageUpload.select(file, (_, image) => setUpload({ kind: 'image', image, name: file.name }));
    }
  };

  useEffect(() => () => {
    if (upload?.kind === 'video') URL.revokeObjectURL(upload.url);
  }, [upload]);

  useEffect(() => {
    if (source !== 'upload') {
      clearImage();
      setUpload(null);
    }
  }, [source, clearImage]);

  // -------------------------------------------------------------------
  // 画布点击：聚焦某个 Track ID
  // -------------------------------------------------------------------
  const handleStageClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (mode !== 'mot' || !motResult) return;
    const c = stageCanvasRef.current;
    if (!c) return;
    const rect = c.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const px = ((e.clientX - rect.left) / rect.width) * c.width;
    const py = ((e.clientY - rect.top) / rect.height) * c.height;
    // 还原到未镜像坐标再与可见检测框比对（镜像仅在摄像头模式生效）
    const ux = isMirrored() ? c.width - px : px;
    const allowTentative = source === 'upload' && uploadKind === 'image';
    for (const t of motResult.tracks) {
      if (t.state === 'tentative' && !allowTentative) continue;
      const [x1, y1, x2, y2] = t.box;
      if (ux >= x1 && ux <= x2 && py >= y1 && py <= y2) {
        setFocusedTrackId((prev) => (prev === t.trackId ? null : t.trackId));
        return;
      }
    }
    setFocusedTrackId(null);
  };

  // -------------------------------------------------------------------
  // 派生数据
  // -------------------------------------------------------------------
  /** 当前是否为「上传静态图」模式（无视频流，不提供暂停/继续） */
  const isStaticImage = source === 'upload' && uploadKind === 'image';

  const sampleLabel = useMemo(
    () => SAMPLE_VIDEOS.find((s) => s.id === sampleId)?.label ?? '',
    [sampleId],
  );

  const sourceLabel = useMemo(() => {
    if (source === 'camera') return '实时摄像头';
    if (source === 'upload') return `上传：${uploadName || '本地文件'}`;
    return `内置样例：${sampleLabel}`;
  }, [source, uploadName, sampleLabel]);

  const matrixRowLabels = useMemo(
    () => (motResult?.predictedTracks ?? []).map((t) => `ID ${t.trackId}`),
    [motResult],
  );
  const matrixColLabels = useMemo(
    () => (motResult?.detections ?? []).map((_, i) => `Det #${i + 1}`),
    [motResult],
  );

  const handleStageSelect = (index: number) => {
    setInspectStage(index as InspectStage);
    if (mode === 'mot' && index === 3) setActiveTab('live');
  };

  // -------------------------------------------------------------------
  // 渲染
  // -------------------------------------------------------------------
  return (
    <div className="space-y-3">
      {/* ===== 顶部标题与引擎状态 ===== */}
      <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-2">
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <h2 className="text-base font-bold" style={{ color: 'var(--text-primary)' }}>
            {focusedMode === 'mot'
              ? '摄像头实时多目标跟踪（EfficientDet + DeepSORT）'
              : focusedMode === 'action'
                ? '摄像头实时骨骼动作识别（MediaPipe + 卡尔曼）'
                : '实时实战 · 摄像头动作识别与多目标跟踪'}
          </h2>
          <span
            className="mono shrink-0 rounded-full px-2 py-0.5 text-[11px] font-semibold"
            style={{
              background: 'var(--accent-secondary-soft)',
              color: 'var(--accent-secondary)',
            }}
            title={
              focusedMode === 'mot'
                ? 'L2 浏览器离线真推理 · EfficientDet + 自研 DeepSORT 关联引擎'
                : focusedMode === 'action'
                  ? 'L2 浏览器离线真推理 · MediaPipe WASM/WebGL + 自研卡尔曼滤波'
                  : 'L2 浏览器离线真推理 · MediaPipe WASM/WebGL + 自研卡尔曼与 DeepSORT 关联引擎'
            }
          >
            L2 · 浏览器离线真推理
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {loadState === 'ready' ? (
            <span
              className="flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[11px] font-bold"
              style={{ background: 'rgba(5,150,105,0.1)', color: 'var(--sem-inlier)' }}
            >
              <span
                className="inline-block h-2 w-2 rounded-full"
                style={{ background: 'var(--sem-inlier)' }}
              />
              离线模型就绪 · {backend ?? '--'}
              {running && ` · ${fps.toFixed(1)} FPS`}
            </span>
          ) : loadState === 'error' ? (
            <span
              className="rounded-full px-2.5 py-1 text-[11px] font-bold"
              style={{ background: 'rgba(225,29,72,0.1)', color: 'var(--sem-outlier)' }}
            >
              模型运行失败
            </span>
          ) : (
            <span
              className="rounded-full px-2.5 py-1 text-[11px] font-bold"
              style={{ background: 'rgba(245,158,11,0.12)', color: 'var(--sem-anchor)' }}
            >
              {loadStage || '等待启动…'}
            </span>
          )}
        </div>
      </div>

      {loadState === 'error' && loadError && (
        <div
          className="rounded-lg px-3 py-2 text-xs leading-relaxed"
          style={{ background: 'rgba(225,29,72,0.08)', color: 'var(--sem-outlier)' }}
        >
          {loadError}
        </div>
      )}

      {/* ===== 双核心模式切换 + 输入源切换栏 ===== */}
      <div className="flex flex-wrap items-center gap-2">
        {!focusedMode && (
          <div
            className="flex rounded-full border p-0.5"
            style={{ borderColor: 'var(--border-subtle)' }}
          >
            {(
              [
                ['action', '模式 1 · 实时姿态与动作识别'],
                ['mot', '模式 2 · 实时目标检测与 DeepSORT 跟踪'],
              ] as const
            ).map(([m, label]) => (
              <button
                key={m}
                type="button"
                aria-pressed={mode === m}
                onClick={() => {
                  if (m !== mode) {
                    setMode(m);
                    setInspectStage(4);
                  }
                }}
                className="cursor-pointer rounded-full px-3 py-1 text-[11px] font-semibold"
                style={
                  mode === m
                    ? { background: 'var(--accent-primary)', color: '#fff' }
                    : { color: 'var(--text-secondary)' }
                }
              >
                {label}
              </button>
            ))}
          </div>
        )}

        <div
          className="flex rounded-full border p-0.5"
          style={{ borderColor: 'var(--border-subtle)' }}
        >
          {(
            [
              ['camera', '实时摄像头'],
              ['sample', '内置样例视频'],
              ['upload', '上传本地视频 / 图片'],
            ] as const
          ).map(([s, label]) => (
            <button
              key={s}
              type="button"
              onClick={() => setSource(s)}
              className="cursor-pointer rounded-full px-3 py-1 text-[11px] font-semibold"
              style={
                source === s
                  ? { background: 'var(--accent-secondary)', color: '#fff' }
                  : { color: 'var(--text-secondary)' }
              }
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      <AlgorithmFlowchartPanel
        spec={mode === 'action' ? LIVE_ACTION_FLOWCHART : LIVE_MOT_FLOWCHART}
        currentStep={inspectStage}
        onStepChange={handleStageSelect}
        stepLabelPrefix="阶段"
        liveMetrics={
          mode === 'action'
            ? {
                cam: running ? `${fps.toFixed(1)} FPS` : undefined,
                vis: `τ=${minVisibility.toFixed(2)}`,
                out: actionResult?.labelCn,
              }
            : {
                cam: running ? `${fps.toFixed(1)} FPS` : undefined,
                det: `conf≥${scoreThreshold.toFixed(2)}`,
                conf: motResult ? `${motResult.stats.confirmedCount + motResult.stats.lostCount} 条轨迹` : undefined,
              }
        }
      />

      {/* ===== 主解剖台玻璃容器 ===== */}
      <section className="spectral-card vf-corners overflow-x-clip">
        <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1.45fr)_minmax(340px,1fr)] lg:items-start">
          {/* ===== 左侧 sticky 舞台 ===== */}
          <div
            className="border-b p-4 lg:sticky lg:top-[72px] lg:border-r lg:border-b-0"
            style={{ borderColor: 'var(--border-subtle)' }}
          >
            <div className="space-y-2.5">
              {/* 输入源快捷操作栏 */}
              <div className="flex flex-wrap items-center gap-1.5">
                {source === 'camera' && (
                  <>
                    <CameraDevicePicker {...devicePicker} />
                    {!cameraActive && !cameraPending ? (
                      <button
                        type="button"
                        onClick={() => void startCamera()}
                        className="flex cursor-pointer items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold text-white disabled:opacity-60"
                        style={{ background: 'var(--sem-inlier)' }}
                      >
                        <Camera className="h-4 w-4" />
                        开启摄像头
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={stopCamera}
                        className="flex cursor-pointer items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold text-white"
                        style={{ background: 'var(--sem-outlier)' }}
                      >
                        <CameraOff className="h-4 w-4" /> {cameraPending ? '取消开启摄像头' : '停止摄像头'}
                      </button>
                    )}
                    <label
                      className="flex cursor-pointer items-center gap-1 rounded-full border px-2.5 py-1 text-[11px] font-semibold"
                      style={{
                        borderColor: 'var(--border-subtle)',
                        color: 'var(--text-secondary)',
                      }}
                    >
                      <input
                        type="checkbox"
                        checked={mirror}
                        onChange={(e) => setMirror(e.target.checked)}
                      />
                      水平镜像
                    </label>
                  </>
                )}

                {source === 'sample' &&
                  SAMPLE_VIDEOS.map((s) => (
                    <button
                      key={s.id}
                      type="button"
                      onClick={() => setSampleId(s.id)}
                      className="flex cursor-pointer items-center gap-1 rounded-full border px-2.5 py-1 text-[11px] font-semibold"
                      style={
                        sampleId === s.id
                          ? {
                              borderColor: 'var(--accent-primary)',
                              background: 'var(--accent-primary-soft)',
                              color: 'var(--accent-primary)',
                            }
                          : {
                              borderColor: 'var(--border-subtle)',
                              color: 'var(--text-secondary)',
                            }
                      }
                    >
                      <Film className="h-3 w-3" /> {s.label}
                    </button>
                  ))}

                {source === 'upload' && (
                  <button
                    type="button"
                    onClick={() => uploadInputRef.current?.click()}
                    className="flex cursor-pointer items-center gap-1 rounded-full border px-2.5 py-1 text-[11px] font-semibold"
                    style={{
                      borderColor: 'var(--border-subtle)',
                      color: 'var(--text-secondary)',
                    }}
                  >
                    <ImagePlus className="h-3.5 w-3.5" /> 选择本地视频 / 图片
                  </button>
                )}

                <input
                  ref={uploadInputRef}
                  type="file"
                  accept={[...IMAGE_TYPES, 'video/*'].join(',')}
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) handleUpload(f);
                    e.target.value = '';
                  }}
                />

                {running && source !== 'camera' && !isStaticImage && (
                  <button
                    type="button"
                    onClick={pauseLoop}
                    className="flex cursor-pointer items-center gap-1 rounded-full border px-2.5 py-1 text-[11px] font-semibold"
                    style={{
                      borderColor: 'var(--border-subtle)',
                      color: 'var(--text-secondary)',
                    }}
                  >
                    <Square className="h-3 w-3" /> 暂停推理
                  </button>
                )}
                {!running && !videoError && (source === 'sample' || (source === 'upload' && uploadKind === 'video')) && loadState === 'ready' && (
                  <button
                    type="button"
                    onClick={() => void resumeLoop()}
                    className="flex cursor-pointer items-center gap-1 rounded-full border px-2.5 py-1 text-[11px] font-semibold"
                    style={{
                      borderColor: 'var(--border-subtle)',
                      color: 'var(--text-secondary)',
                    }}
                  >
                    <Play className="h-3 w-3" /> 继续推理
                  </button>
                )}
              </div>

              {videoError && <div role="alert" className="flex items-center gap-2 text-xs text-rose-700">
                {videoError}
                {source === 'sample' && <button type="button" className="cursor-pointer underline"
                  onClick={() => setVideoAttempt(n => n + 1)}>重试视频</button>}
              </div>}
              {imageUpload.error && <p role="alert" className="text-xs text-rose-700">{imageUpload.error}</p>}
              {cameraError && (
                <div
                  role="alert" className="space-y-1.5 rounded-lg px-2.5 py-2 text-[11px] leading-relaxed"
                  style={{ background: 'rgba(225,29,72,0.08)', color: 'var(--sem-outlier)' }}
                >
                  <div>{cameraError}</div>
                  <button
                    type="button"
                    onClick={() => {
                      setSource('sample');
                      setSampleId(mode === 'action' ? 'pose' : 'mot');
                    }}
                    className="cursor-pointer rounded-full px-2.5 py-1 text-[11px] font-semibold text-white"
                    style={{ background: 'var(--accent-primary)' }}
                  >
                    切换到内置样例视频
                  </button>
                </div>
              )}

              <CanvasViewport
                darkSlot={darkSlot}
                onDarkSlotChange={setDarkSlot}
                width={stageSize.w}
                height={stageSize.h}
                enableAutoCanvasProbe={false}
                showRulers={false}
                minHeight={300}
                captionLeft={STAGE_CAPTIONS[mode][inspectStage]}
                captionRight={`${sourceLabel}${running ? ` · ${fps.toFixed(1)} FPS` : ''}`}
              >
                {/* 视频元素仅作解码源，画面统一由舞台画布渲染 */}
                <video ref={videoRef} playsInline muted className="hidden" onError={e => {
                  if (e.currentTarget.error && e.currentTarget.hasAttribute('src')) reportVideoFailure();
                }} />
                <canvas
                  ref={stageCanvasRef}
                  aria-label={STAGE_CAPTIONS[mode][inspectStage]}
                  onClick={handleStageClick}
                  className="max-h-[460px] max-w-full cursor-pointer rounded-lg shadow-md"
                />
              </CanvasViewport>

              {/* 底部实时分镜数据流 */}
              <ProcessFlowStrip
                compact
                title={
                  mode === 'action'
                    ? '实时动作识别流水线 · 每帧推理完成即刷新'
                    : '实时 DeepSORT 流水线 · 每帧推理完成即刷新'
                }
                currentStep={inspectStage}
                onStepSelect={handleStageSelect}
                nodes={
                  mode === 'action'
                    ? [
                        {
                          id: 'input',
                          title: '① 摄像头/视频输入',
                          inputLabel: sourceLabel,
                          outputLabel: `${stageSize.w}×${stageSize.h}`,
                          shapeBadge: running ? `${fps.toFixed(1)} FPS` : '已暂停',
                        },
                        {
                          id: 'pose',
                          title: '② MediaPipe 33 点推理',
                          inputLabel: 'PoseLandmarker-Lite',
                          outputLabel: !actionResult
                            ? '等待推理'
                            : actionResult.hasPose === false
                              ? '未检出人体'
                              : '33 点归一化关键点',
                          shapeBadge: `${inferMs.toFixed(0)} ms`,
                          latencyLabel: backend ?? undefined,
                        },
                        {
                          id: 'kalman',
                          title: '③ 在线卡尔曼去抖',
                          inputLabel: kalmanEnabled ? `Q=${processNoiseQ.toExponential(0)} R=${measurementNoiseR.toExponential(0)}` : '已关闭（透传原始点）',
                          outputLabel: `抖动降幅 ${jitterPct.toFixed(1)}%`,
                          shapeBadge: '4 状态 × 33 点',
                          retentionPercent: Math.max(0, Math.min(100, jitterPct)),
                        },
                        {
                          id: 'vote',
                          title: '④ 几何特征与滑窗投票',
                          inputLabel: '肘角/膝角/躯干尺度归一化',
                          outputLabel: actionResult && actionResult.hasPose !== false
                            ? `肘 ${Math.round(actionResult.angles.leftElbowDeg)}°/${Math.round(actionResult.angles.rightElbowDeg)}°`
                            : '--',
                          shapeBadge: '24 帧滑窗',
                        },
                        {
                          id: 'label',
                          title: '⑤ 动作标签与计数',
                          inputLabel: '12 帧加权投票',
                          outputLabel: !actionResult
                            ? '--'
                            : actionResult.hasPose === false
                              ? actionResult.labelCn
                              : `${actionResult.labelCn} (${Math.round(actionResult.confidence * 100)}%)`,
                          shapeBadge: actionResult ? `深蹲 ${actionResult.counters.squat}` : '--',
                        },
                      ]
                    : [
                        {
                          id: 'input',
                          title: '① 摄像头/视频输入',
                          inputLabel: sourceLabel,
                          outputLabel: `${stageSize.w}×${stageSize.h}`,
                          shapeBadge: running ? `${fps.toFixed(1)} FPS` : '已暂停',
                        },
                        {
                          id: 'detect',
                          title: '② EfficientDet-Lite0 检测',
                          inputLabel: `conf ≥ ${scoreThreshold.toFixed(2)} · ${
                            classFilter === 'all' ? '全部 80 类' : classFilter === 'person' ? '仅行人' : '桌面常见物'
                          }`,
                          outputLabel: `检出 ${motResult?.detections.length ?? 0} 个框`,
                          shapeBadge: `${inferMs.toFixed(0)} ms`,
                          latencyLabel: backend ?? undefined,
                        },
                        {
                          id: 'predict',
                          title: '③ 卡尔曼 Predict + 外观直方图',
                          inputLabel: `${motResult?.predictedTracks.length ?? 0} 条存活轨迹`,
                          outputLabel: '64 维 RGB 直方图',
                          shapeBadge: 'EMA 0.8/0.2',
                        },
                        {
                          id: 'associate',
                          title: '④ 联合代价与匈牙利匹配',
                          inputLabel: `λ=${iouWeight.toFixed(2)} · τ=${gateThreshold.toFixed(2)}`,
                          outputLabel: `匹配 ${motResult?.stats.matchedCount ?? 0} · 拒配 ${motResult?.association.gatedPairs.length ?? 0}`,
                          shapeBadge: 'Kuhn-Munkres',
                        },
                        {
                          id: 'track',
                          title: '⑤ Track ID 状态机与尾迹',
                          inputLabel: `max_age=${maxAge} · 尾迹 ${trailLen}`,
                          outputLabel: `确认 ${motResult?.stats.confirmedCount ?? 0} · 保活 ${motResult?.stats.lostCount ?? 0}`,
                          shapeBadge: `累计 ${motResult?.stats.totalCreated ?? 0} ID`,
                        },
                      ]
                }
              />
            </div>
          </div>

          {/* ===== 右侧检视区：常驻控制 + 3 Tab 分流 ===== */}
          <aside className="flex min-w-0 flex-col gap-3 p-4">
            {/* 常驻控制区 */}
            <div className="spectral-panel shrink-0 space-y-2.5 p-3 text-xs">
              <div className="flex items-center gap-1.5 font-bold" style={{ color: 'var(--text-secondary)' }}>
                {mode === 'action' ? (
                  <>
                    <Activity className="h-3.5 w-3.5" /> 姿态去抖与动作识别参数
                  </>
                ) : (
                  <>
                    <Target className="h-3.5 w-3.5" /> 检测与 DeepSORT 关联参数
                  </>
                )}
              </div>

              {mode === 'action' ? (
                <>
                  <div className="flex flex-wrap gap-2">
                    <label className="flex cursor-pointer items-center gap-1">
                      <input
                        type="checkbox"
                        checked={kalmanEnabled}
                        onChange={(e) => setKalmanEnabled(e.target.checked)}
                      />
                      开启在线卡尔曼去抖
                    </label>
                    <label className="flex cursor-pointer items-center gap-1">
                      <input
                        type="checkbox"
                        checked={showRawPoints}
                        onChange={(e) => setShowRawPoints(e.target.checked)}
                      />
                      叠加显示原始抖动红点
                    </label>
                    <label className="flex cursor-pointer items-center gap-1">
                      <input
                        type="checkbox"
                        checked={showAngles}
                        onChange={(e) => setShowAngles(e.target.checked)}
                      />
                      显示关节角度标注
                    </label>
                  </div>

                  <div>
                    <div className="mb-1 flex justify-between">
                      <span>过程噪声 Q（越小越平滑）</span>
                      <span className="mono font-bold" style={{ color: 'var(--accent-primary)' }}>
                        {processNoiseQ.toExponential(1)}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={-8}
                      max={-3}
                      step={0.5}
                      value={Math.log10(processNoiseQ)}
                      onChange={(e) => setProcessNoiseQ(Number((10 ** Number(e.target.value)).toPrecision(2)))}
                    />
                  </div>

                  <div>
                    <div className="mb-1 flex justify-between">
                      <span>观测噪声 R（越大越信预测）</span>
                      <span className="mono font-bold" style={{ color: 'var(--accent-primary)' }}>
                        {measurementNoiseR.toExponential(1)}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={-6}
                      max={-1}
                      step={0.5}
                      value={Math.log10(measurementNoiseR)}
                      onChange={(e) =>
                        setMeasurementNoiseR(Number((10 ** Number(e.target.value)).toPrecision(2)))
                      }
                    />
                  </div>

                  <div>
                    <div className="mb-1 flex justify-between">
                      <span>最小可见度阈值（低于则仅外推）</span>
                      <span className="mono font-bold">{minVisibility.toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min={0.1}
                      max={0.9}
                      step={0.05}
                      value={minVisibility}
                      onChange={(e) => setMinVisibility(Number(e.target.value))}
                    />
                  </div>

                  <div className="flex flex-wrap gap-1.5">
                    <button
                      type="button"
                      onClick={() => {
                        recognizer.resetCounters();
                        const zero = { squat: 0, handsUp: 0, wave: 0 };
                        // 暂停状态下同步刷新右侧数值与画布胶囊，无需等待下一帧
                        setActionResult((prev) => (prev ? { ...prev, counters: zero } : prev));
                        if (lastStageFrameRef.current?.mode === 'action') {
                          lastStageFrameRef.current = {
                            ...lastStageFrameRef.current,
                            result: { ...lastStageFrameRef.current.result, counters: zero },
                          };
                          paintStageFrame();
                        }
                      }}
                      className="flex cursor-pointer items-center gap-1 rounded-lg border px-2 py-1 text-[11px] font-semibold"
                      style={{
                        borderColor: 'var(--border-subtle)',
                        color: 'var(--text-secondary)',
                      }}
                    >
                      <RefreshCw className="h-3 w-3" /> 重置动作计数器
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setSource('sample');
                        setSampleId('pose');
                      }}
                      className="cursor-pointer rounded-lg border px-2 py-1 text-[11px] font-semibold"
                      style={{
                        borderColor: 'var(--border-subtle)',
                        color: 'var(--text-secondary)',
                      }}
                    >
                      加载 pose.mp4 测姿态
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setKalmanEnabled(true);
                        setShowRawPoints(true);
                        setProcessNoiseQ(1e-7);
                        setMeasurementNoiseR(1e-3);
                      }}
                      className="cursor-pointer rounded-lg border px-2 py-1 text-[11px] font-semibold"
                      style={{
                        borderColor: 'var(--border-subtle)',
                        color: 'var(--text-secondary)',
                      }}
                    >
                      开启高强度去抖对比
                    </button>
                  </div>
                </>
              ) : (
                <>
                  <div className="flex flex-wrap items-center gap-1">
                    <span>类别过滤</span>
                    {(
                      [
                        ['all', '全部 80 类'],
                        ['person', '仅行人 (person)'],
                        ['desk', '桌面常见物'],
                      ] as const
                    ).map(([f, label]) => (
                      <button
                        key={f}
                        type="button"
                        onClick={() => setClassFilter(f)}
                        className="cursor-pointer rounded-full border px-2 py-0.5 text-[10.5px] font-bold"
                        style={
                          classFilter === f
                            ? {
                                background: 'var(--accent-primary)',
                                color: '#fff',
                                borderColor: 'transparent',
                              }
                            : { background: '#fff', borderColor: 'var(--border-subtle)' }
                        }
                      >
                        {label}
                      </button>
                    ))}
                  </div>

                  <div>
                    <div className="mb-1 flex justify-between">
                      <span>检测置信度阈值</span>
                      <span className="mono font-bold" style={{ color: 'var(--accent-primary)' }}>
                        {scoreThreshold.toFixed(2)}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0.2}
                      max={0.8}
                      step={0.05}
                      value={scoreThreshold}
                      onChange={(e) => setScoreThreshold(Number(e.target.value))}
                    />
                  </div>

                  <div>
                    <div className="mb-1 flex justify-between">
                      <span>IoU 权重 λ（外观权重 1-λ）</span>
                      <span className="mono font-bold" style={{ color: 'var(--accent-primary)' }}>
                        {iouWeight.toFixed(2)}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0.1}
                      max={0.95}
                      step={0.05}
                      value={iouWeight}
                      onChange={(e) => setIouWeight(Number(e.target.value))}
                    />
                  </div>

                  <div>
                    <div className="mb-1 flex justify-between">
                      <span>门控阈值 τ_gate（越小越严格）</span>
                      <span className="mono font-bold" style={{ color: 'var(--accent-primary)' }}>
                        {gateThreshold.toFixed(2)}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0.1}
                      max={1}
                      step={0.02}
                      value={gateThreshold}
                      onChange={(e) => setGateThreshold(Number(e.target.value))}
                    />
                  </div>

                  <div>
                    <div className="mb-1 flex justify-between">
                      <span>丢失保活 max_age（帧）</span>
                      <span className="mono font-bold">{maxAge}</span>
                    </div>
                    <input
                      type="range"
                      min={1}
                      max={40}
                      step={1}
                      value={maxAge}
                      onChange={(e) => setMaxAge(Number(e.target.value))}
                    />
                  </div>

                  <div>
                    <div className="mb-1 flex justify-between">
                      <span>尾迹长度（帧）</span>
                      <span className="mono font-bold">{trailLen}</span>
                    </div>
                    <input
                      type="range"
                      min={10}
                      max={80}
                      step={5}
                      value={trailLen}
                      onChange={(e) => setTrailLen(Number(e.target.value))}
                    />
                  </div>

                  <label className="flex cursor-pointer items-center gap-1">
                    <input
                      type="checkbox"
                      checked={showPredicted}
                      onChange={(e) => setShowPredicted(e.target.checked)}
                    />
                    显示卡尔曼预测虚线框
                  </label>

                  <div className="flex flex-wrap gap-1.5">
                    <button
                      type="button"
                      onClick={() => {
                        tracker.reset();
                        // 暂停状态下同步清空右侧面板与画布残留框，无需等待下一帧
                        setMotResult(null);
                        setFocusedTrackId(null);
                        if (lastStageFrameRef.current?.mode === 'mot') {
                          lastStageFrameRef.current = {
                            ...lastStageFrameRef.current,
                            detections: [],
                            result: {
                              tracks: [],
                              confirmedTracks: [],
                              lostTracks: [],
                              predictedTracks: [],
                              detections: [],
                              association: {
                                costMatrix: [],
                                iouMatrix: [],
                                appMatrix: [],
                                matches: [],
                                unmatchedTracks: [],
                                unmatchedDetections: [],
                                gatedPairs: [],
                                lambda: iouWeight,
                              },
                              stats: { totalCreated: 0, confirmedCount: 0, lostCount: 0, matchedCount: 0 },
                            },
                          };
                          paintStageFrame();
                        }
                      }}
                      className="flex cursor-pointer items-center gap-1 rounded-lg border px-2 py-1 text-[11px] font-semibold"
                      style={{
                        borderColor: 'var(--border-subtle)',
                        color: 'var(--text-secondary)',
                      }}
                    >
                      <RefreshCw className="h-3 w-3" /> 重置跟踪器
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setSource('sample');
                        setSampleId('mot');
                        setClassFilter('person');
                      }}
                      className="cursor-pointer rounded-lg border px-2 py-1 text-[11px] font-semibold"
                      style={{
                        borderColor: 'var(--border-subtle)',
                        color: 'var(--text-secondary)',
                      }}
                    >
                      加载 vtest_mot.mp4 实时追行人
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setGateThreshold(0.18);
                        setIouWeight(0.8);
                      }}
                      className="cursor-pointer rounded-lg border px-2 py-1 text-[11px] font-semibold"
                      style={{
                        borderColor: 'var(--border-subtle)',
                        color: 'var(--text-secondary)',
                      }}
                    >
                      严格门控看断链
                    </button>
                  </div>
                </>
              )}
            </div>

            {/* 胶囊分段 Tab 栏 */}
            <div
              className="flex shrink-0 items-center gap-1 rounded-full border p-0.5"
              role="tablist"
              aria-label="检视面板切换"
              style={{
                background: 'var(--bg-surface-alt)',
                borderColor: 'var(--border-subtle)',
              }}
            >
              {(
                [
                  ['live', '实时演算'],
                  ['formula', '公式与原理'],
                  ['guide', '现场演示指南'],
                ] as const
              ).map(([tab, label]) => {
                const on = activeTab === tab;
                return (
                  <button
                    key={tab}
                    type="button"
                    role="tab"
                    aria-selected={on}
                    onClick={() => setActiveTab(tab)}
                    className="flex-1 cursor-pointer rounded-full px-3 py-1 text-xs font-semibold transition-all"
                    style={
                      on
                        ? {
                            background: 'var(--bg-surface-solid)',
                            color: 'var(--accent-primary)',
                            boxShadow: '0 2px 8px rgba(15, 23, 42, 0.08)',
                          }
                        : { color: 'var(--text-secondary)' }
                    }
                  >
                    {label}
                  </button>
                );
              })}
            </div>

            {/* 标签内容随页面展开 */}
            <div className="space-y-3">
              {activeTab === 'live' && mode === 'action' && (
                <div className="flex flex-col gap-3">
                  {/* 动作计数卡片 */}
                  {inspectStage === 4 && <div className="spectral-panel space-y-2 p-3 text-xs">
                    <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                      动作计数器（滞后判定，防抖动误计）
                    </div>
                    <div className="grid grid-cols-3 gap-2">
                      {[
                        ['深蹲', actionResult?.counters.squat ?? 0],
                        ['举双手', actionResult?.counters.handsUp ?? 0],
                        ['挥手', actionResult?.counters.wave ?? 0],
                      ].map(([label, count]) => (
                        <div
                          key={label as string}
                          className="rounded-lg border bg-white px-2 py-2 text-center"
                          style={{ borderColor: 'var(--border-subtle)' }}
                        >
                          <div className="text-[11px]" style={{ color: 'var(--text-muted)' }}>
                            {label}
                          </div>
                          <div
                            className="mono text-lg font-bold"
                            style={{ color: 'var(--accent-primary)' }}
                          >
                            {count}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>}

                  {/* 7 类动作实时置信度（与 12 帧平滑判定一致） */}
                  <div className="spectral-panel space-y-2 p-3 text-xs">
                    <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                      {ACTION_CLASSES.length} 类动作实时置信度（高亮当前胜出动作）
                    </div>
                    {ACTION_CLASSES.map((k) => {
                      const v = actionResult?.smoothedScores[k] ?? actionResult?.scores[k] ?? 0;
                      const win = actionResult?.smoothedAction === k;
                      return (
                        <div key={k} className="space-y-0.5">
                          <div className="flex justify-between text-[11px]">
                            <span
                              className={win ? 'font-bold' : ''}
                              style={{
                                color: win ? 'var(--accent-primary)' : 'var(--text-secondary)',
                              }}
                            >
                              {k === 'standing' ? '站立或未识别到动作' : ACTION_LABEL_CN[k]}
                            </span>
                            <span className="mono font-bold">{(v * 100).toFixed(1)}%</span>
                          </div>
                          <div
                            className="h-2 overflow-hidden rounded-full"
                            style={{ background: 'var(--border-subtle)' }}
                          >
                            <div
                              className="h-full rounded-full"
                              style={{
                                width: `${Math.min(100, v * 100)}%`,
                                background: win ? 'var(--accent-primary)' : 'var(--border-strong)',
                              }}
                            />
                          </div>
                        </div>
                      );
                    })}
                    {actionResult && (
                      <div
                        className="rounded-lg px-2 py-1.5 text-[11px] leading-relaxed"
                        style={{
                          background: 'rgba(6,182,212,0.08)',
                          color: 'var(--text-secondary)',
                        }}
                      >
                        判定依据：{actionResult.reason}
                      </div>
                    )}
                  </div>

                  {/* 实时指标卡 */}
                  <div className={`spectral-panel space-y-1.5 p-3 text-xs ${inspectStage === 2 || inspectStage === 3 ? 'order-first' : ''}`}>
                    <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                      实时几何指标
                    </div>
                    <div className="grid grid-cols-2 gap-1.5">
                      {[
                        ['左肘角', actionResult?.hasPose === false ? undefined : actionResult?.angles.leftElbowDeg],
                        ['右肘角', actionResult?.hasPose === false ? undefined : actionResult?.angles.rightElbowDeg],
                        [
                          '左膝角',
                          actionResult?.hasPose === false || actionResult?.legValid?.left === false
                            ? undefined
                            : actionResult?.angles.leftKneeDeg,
                        ],
                        [
                          '右膝角',
                          actionResult?.hasPose === false || actionResult?.legValid?.right === false
                            ? undefined
                            : actionResult?.angles.rightKneeDeg,
                        ],
                      ].map(([label, val]) => (
                        <div
                          key={label as string}
                          className="flex justify-between rounded-lg border bg-white px-2 py-1"
                          style={{ borderColor: 'var(--border-subtle)' }}
                        >
                          <span style={{ color: 'var(--text-muted)' }}>{label}</span>
                          <span className="mono font-bold">
                            {typeof val === 'number' ? `${Math.round(val)}°` : '--'}
                          </span>
                        </div>
                      ))}
                    </div>
                    <div
                      className="rounded-lg px-2 py-1.5 text-[11px] leading-relaxed"
                      style={{ background: 'var(--accent-primary-soft)', color: 'var(--text-secondary)' }}
                    >
                      卡尔曼抖动降幅 <b className="mono">{jitterPct.toFixed(1)}%</b>
                      （原始抖动 RMS {rawJitterRms.toFixed(4)}，近 30 帧二阶差分口径）
                    </div>
                  </div>
                </div>
              )}

              {activeTab === 'live' && mode === 'mot' && (
                <>
                  {/* 实时联合代价矩阵 */}
                  <div className="spectral-panel space-y-2 p-3 text-xs">
                    <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                      实时联合代价矩阵（行 = 已跟踪轨迹，列 = 当前帧检测框）
                    </div>
                    {motResult && motResult.association.costMatrix.length > 0 ? (
                      <>
                        <MatrixHeatmap
                          matrix={motResult.association.costMatrix}
                          rowLabels={matrixRowLabels}
                          colLabels={matrixColLabels}
                          highlightDiagonal={false}
                          mode="distance"
                          threshold={gateThreshold}
                          valueDigits={2}
                        />
                        <div
                          className="rounded-lg px-2 py-1.5 text-[11px] leading-relaxed"
                          style={{
                            background: 'rgba(6,182,212,0.08)',
                            color: 'var(--text-secondary)',
                          }}
                        >
                          绿 = 代价低于门控可参与匹配，红 = 超门控被拒。本帧匹配{' '}
                          <b className="mono">{motResult.stats.matchedCount}</b> 对，拒配{' '}
                          <b className="mono">{motResult.association.gatedPairs.length}</b> 对。
                        </div>
                      </>
                    ) : (
                      <div className="py-3 text-center" style={{ color: 'var(--text-muted)' }}>
                        {source === 'upload' && uploadKind === 'image'
                          ? '静态图只有单帧检测，跨帧关联需使用视频或摄像头。'
                          : '等待检测框与轨迹数据…'}
                      </div>
                    )}
                  </div>

                  {/* 活跃 / 保活轨迹列表 */}
                  <div className="spectral-panel space-y-1.5 p-3 text-xs">
                    <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                      活跃 / 保活轨迹（点击聚焦画布目标框）
                    </div>
                    <div className="max-h-[220px] space-y-1 overflow-y-auto">
                      {(motResult?.tracks ?? []).map((t) => (
                        <button
                          key={t.trackId}
                          type="button"
                          onClick={() =>
                            setFocusedTrackId((prev) => (prev === t.trackId ? null : t.trackId))
                          }
                          className="flex w-full cursor-pointer items-center gap-2 rounded-lg border bg-white px-2 py-1 text-left"
                          style={{
                            borderColor:
                              focusedTrackId === t.trackId
                                ? 'var(--accent-primary)'
                                : 'var(--border-subtle)',
                          }}
                        >
                          <span
                            className="inline-block h-2.5 w-2.5 shrink-0 rounded-full"
                            style={{ background: trackColor(t.trackId) }}
                          />
                          <span className="mono font-bold">ID #{t.trackId}</span>
                          <span style={{ color: 'var(--text-secondary)' }}>
                            {classLabel(t.className)}
                          </span>
                          <span
                            className="rounded-full px-1.5 py-0.5 text-[10px] font-bold"
                            style={
                              t.state === 'confirmed'
                                ? { background: 'rgba(5,150,105,0.1)', color: 'var(--sem-inlier)' }
                                : t.state === 'lost'
                                  ? { background: 'rgba(225,29,72,0.1)', color: 'var(--sem-outlier)' }
                                  : { background: 'rgba(245,158,11,0.12)', color: 'var(--sem-anchor)' }
                            }
                          >
                            {t.state === 'confirmed'
                              ? 'confirmed'
                              : t.state === 'lost'
                                ? `保活 ${t.missedFrames}/${maxAge}`
                                : 'tentative'}
                          </span>
                          <span className="mono ml-auto" style={{ color: 'var(--text-muted)' }}>
                            {t.age} 帧
                          </span>
                        </button>
                      ))}
                      {(motResult?.tracks.length ?? 0) === 0 && (
                        <div className="py-3 text-center" style={{ color: 'var(--text-muted)' }}>
                          当前画面暂无轨迹
                        </div>
                      )}
                    </div>
                  </div>
                </>
              )}

              {activeTab === 'formula' && mode === 'action' && (
                <>
                  <FormulaCodeCard
                    title="向量夹角公式（肘角 / 膝角）"
                    description="对肩-肘-腕、髋-膝-踝三点取夹角，角度与人体离镜头远近无关，可直接用于动作门限判定。"
                    formula="\theta = \arccos\left(\frac{\vec{u}\cdot\vec{v}}{\Vert\vec{u}\Vert\Vert\vec{v}\Vert}\right)"
                    pseudoCode={[
                      'u = 肩 - 肘; v = 腕 - 肘',
                      'cosθ = (u·v) / (‖u‖·‖v‖)',
                      'θ = arccos(cosθ) → 角度制',
                      '若 θ ≥ 145° 且双腕展开 > 2.2×肩宽 → 双臂平举',
                    ]}
                    highlightLines={[1, 2]}
                    liveSubstitution={{
                      label: '当前帧实时角度代入',
                      expression: actionResult && actionResult.hasPose !== false
                        ? `左肘 ${Math.round(actionResult.angles.leftElbowDeg)}° / 右肘 ${Math.round(actionResult.angles.rightElbowDeg)}° · 左膝 ${actionResult.legValid?.left === false ? '--' : `${Math.round(actionResult.angles.leftKneeDeg)}°`} / 右膝 ${actionResult.legValid?.right === false ? '--' : `${Math.round(actionResult.angles.rightKneeDeg)}°`}`
                        : '当前帧未检测到有效人体姿态',
                      result: `当前判定：${actionResult?.labelCn ?? '--'}`,
                      verdict: actionResult && actionResult.hasPose !== false ? `置信度 ${Math.round(actionResult.confidence * 100)}%` : undefined,
                      verdictTone: 'neutral',
                    }}
                  />
                  <FormulaCodeCard
                    title="在线卡尔曼去抖（4 状态常速度模型）"
                    description="每个关节点独立维护 [x, y, vx, vy] 状态，Joseph 稳定形式更新协方差；低可见度帧仅执行 Predict 外推。"
                    formula="\hat{x}_{k|k-1} = F \hat{x}_{k-1|k-1},\quad P_{k|k-1} = F P_{k-1|k-1} F^{\top} + Q"
                    pseudoCode={[
                      'Predict: x⁻ = F·x, P⁻ = F·P·Fᵀ + Q',
                      '若 visibility < 最小可见度: 仅外推并标记 extrapolated',
                      'Update: K = P⁻Hᵀ(H P⁻ Hᵀ + R)⁻¹',
                      'Joseph: P = (I-KH)P⁻(I-KH)ᵀ + KRKᵀ',
                    ]}
                    highlightLines={[0, 3]}
                    liveSubstitution={{
                      label: '当前去抖配置与效果',
                      expression: `Q=${processNoiseQ.toExponential(1)} · R=${measurementNoiseR.toExponential(1)} · 最小可见度=${minVisibility.toFixed(2)}`,
                      result: `抖动降幅 ${jitterPct.toFixed(1)}%（原始 RMS ${rawJitterRms.toFixed(4)}）`,
                      verdict: kalmanEnabled ? '去抖已开启' : '去抖已关闭（透传原始点）',
                      verdictTone: kalmanEnabled ? 'success' : 'neutral',
                    }}
                  />
                </>
              )}

              {activeTab === 'formula' && mode === 'mot' && (
                <>
                  <FormulaCodeCard
                    title="DeepSORT 联合代价公式"
                    description="IoU 距离与外观余弦距离加权融合，超过门控阈值 τ_gate 的配对直接禁止参与指派。"
                    formula="C_{ij} = \lambda\left(1 - IoU_{ij}\right) + (1-\lambda) d_{cos}\left(f_i, g_j\right)"
                    pseudoCode={[
                      '对每条存活轨迹执行卡尔曼 Predict 得到预测框',
                      '对每个检测框提取 64 维 RGB 归一化外观直方图',
                      '计算联合代价并剔除 cost > τ_gate 的配对',
                      'Kuhn-Munkres 求最小代价二分图指派',
                    ]}
                    highlightLines={[2, 3]}
                    liveSubstitution={{
                      label: '当前帧匹配统计实时代入',
                      expression: `λ=${iouWeight.toFixed(2)} · τ_gate=${gateThreshold.toFixed(2)} · 轨迹 ${motResult?.predictedTracks.length ?? 0} × 检测 ${motResult?.detections.length ?? 0}`,
                      result: `匹配 ${motResult?.stats.matchedCount ?? 0} 对 · 拒配 ${motResult?.association.gatedPairs.length ?? 0} 对`,
                      verdict: `累计创建 ${motResult?.stats.totalCreated ?? 0} 个 Track ID`,
                      verdictTone: 'neutral',
                    }}
                  />
                  <FormulaCodeCard
                    title="外观特征 EMA 更新与丢失保活"
                    description="匹配成功后外观直方图按 0.8/0.2 指数滑动平均并重新 L2 归一化；未匹配轨迹进入 lost 保活期，超过 max_age 才淘汰。"
                    formula="f \leftarrow \frac{0.8 f_{old} + 0.2 f_{new}}{\left\Vert 0.8 f_{old} + 0.2 f_{new} \right\Vert_2}"
                    pseudoCode={[
                      '匹配成功: hits++，missedFrames = 0，hits ≥ min_hits 转 confirmed',
                      '未匹配: missedFrames++，置为 lost 并以预测框外推',
                      'missedFrames > max_age 或 tentative 即丢帧 → 淘汰',
                      '未匹配检测: 诞生新 tentative 轨迹并分配递增 ID',
                    ]}
                    highlightLines={[1, 2]}
                    liveSubstitution={{
                      label: '当前轨迹状态机实时代入',
                      expression: `max_age=${maxAge} · min_hits=${DEFAULT_ONLINE_MOT_OPTIONS.minHits} · 尾迹 ${trailLen} 帧`,
                      result: `confirmed ${motResult?.stats.confirmedCount ?? 0} · lost ${motResult?.stats.lostCount ?? 0}`,
                      verdict: '可短暂遮挡目标观察保活重连',
                      verdictTone: 'neutral',
                    }}
                  />
                </>
              )}

              {activeTab === 'guide' && (
                <div className="spectral-panel space-y-2.5 p-3 text-xs leading-relaxed">
                  {focusedMode !== 'mot' && (
                    <>
                      <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                        现场演示推荐动作{!focusedMode && '（模式 1）'}
                      </div>
                      <ul className="list-disc space-y-1 pl-4" style={{ color: 'var(--text-secondary)' }}>
                        <li>
                          <b>举双手</b>：坐姿或站姿均可；双腕明显高于鼻尖并高出同侧肩部，保持 4 帧后放下即自动 +1 计数。
                        </li>
                        <li>
                          <b>挥手打招呼</b>：坐着也可以挥手。单手抬到肩膀或脸旁，让手腕和手指留在画面内，左右来回摆动手掌。
                        </li>
                        <li>
                          <b>双臂平举 (T-Pose)</b>：坐姿或站姿均可；双肘伸直 ≥145°、双腕与肩同高、展开超过 2.2×肩宽。
                        </li>
                        <li>
                          <b>拉弓射箭</b>：可切换到 archery.mp4，观察后半段的动作标签。视频中检测到两人时优先分析画面中央的人。侧身遮挡时，结合多帧肘部高度与手腕相对面部的位置判定。
                        </li>
                        <li>
                          <b>深蹲</b>：髋-膝-踝均完整入镜（支持侧/斜视屈膝 &lt;128° 或正面深蹲髋部明显下沉），起立后自动 +1 计数。
                        </li>
                        <li>
                          <b>开合跳</b>：全身（含双肩与双髋）入镜，1.2 秒内双臂大幅上下往复摆动并伴随身体同步起伏。
                        </li>
                        <li>
                          建议勾选「叠加显示原始抖动红点」并切换「开启高强度去抖对比」，直观对比卡尔曼平滑效果。
                        </li>
                      </ul>
                    </>
                  )}

                  {focusedMode !== 'action' && (
                    <>
                      <div
                        className={focusedMode ? 'font-bold' : 'border-t pt-2 font-bold'}
                        style={{ borderColor: 'var(--border-subtle)', color: 'var(--text-secondary)' }}
                      >
                        目标跟踪演示技巧{!focusedMode && '（模式 2）'}
                      </div>
                      <ul className="list-disc space-y-1 pl-4" style={{ color: 'var(--text-secondary)' }}>
                        <li>拿手机或水杯<b>慢速移动</b>，观察 Track ID 保持稳定与彩色尾迹。</li>
                        <li>
                          用手<b>短暂遮挡约 1 秒</b>，目标会转为红色虚线保活框并按速度外推，重现后保持原 ID。
                        </li>
                        <li>
                          点击「严格门控看断链」把 τ_gate 压低到 0.18，观察代价矩阵大量变红、轨迹频繁断链。
                        </li>
                        <li>点击画布上的目标框或右侧列表项，可聚焦高亮单个 Track ID。</li>
                      </ul>
                    </>
                  )}

                  <div
                    className="rounded-lg px-2 py-1.5 text-[11px]"
                    style={{ background: 'rgba(245,158,11,0.1)', color: 'var(--text-secondary)' }}
                  >
                    <Video className="mr-1 inline h-3 w-3" />
                    无摄像头或非 HTTPS 环境时，直接使用「内置样例视频」即可完整演示全部实时推理能力。
                  </div>
                </div>
              )}
            </div>
          </aside>
        </div>
      </section>
    </div>
  );
};

export default VideoLiveSystemLab;
