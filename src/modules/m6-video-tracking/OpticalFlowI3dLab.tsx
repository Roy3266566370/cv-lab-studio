import { useLabJson, useLabResource } from '../../components/workbench/useLabResource';
import React, { useEffect, useMemo, useRef, useState } from 'react';
import { AlgorithmWorkbench } from '../../components/workbench/AlgorithmWorkbench';
import { AlgorithmFlowchartPanel } from '../../components/workbench/AlgorithmFlowchartPanel';
import { CanvasViewport } from '../../components/workbench/CanvasViewport';
import { FormulaCodeCard, type LiveSubstitutionBlock } from '../../components/workbench/FormulaCodeCard';
import { MetricChart } from '../../components/charts/MetricChart';
import { ProcessFlowStrip } from '../../components/workbench/ProcessFlowStrip';
import { ScenarioPresetBar } from '../../components/workbench/ScenarioPresetBar';
import {
  buildDirectionWheelRgba,
  computeLucasKanadeFlow,
  hsvToRgb,
  inspectLkPoint,
  interpolateFlowToHsvRgba,
  rgbaToGray,
  type LkFlowVector,
} from '../../core/algorithms/opticalFlow';
import { loadImageAsImageData, resolveAssetUrl } from '../../core/assetLoader';
import { imageDataToThumbDataUrl } from '../../core/thumbUtils';
import type { AlgorithmLabProps, PipelineStep } from '../../core/types';
import { I3D_FLOWCHART, LK_FLOWCHART } from './flowcharts';

interface FlowPairMeta {
  id: string;
  frameA: number;
  frameB: number;
  width: number;
  height: number;
  urlA: string;
  urlB: string;
}

interface FlowAsset {
  note: string;
  source: { video: string; width: number; height: number; fps: number; frames: number };
  pairs: FlowPairMeta[];
  denseVideoUrl: string | null;
  keyframes: Array<{ frame: number; url: string; width: number; height: number }>;
  algorithm: string;
}

interface I3dVideoItem {
  id: string;
  label: string;
  videoUrl: string;
  width: number;
  height: number;
  fps: number;
  frames: number;
  thumbs: Array<{ index: number; frame: number; url: string }>;
  top5: Array<{ label: string; probability: number }>;
  top5Sum: number;
  isOodCase: boolean;
  note: string;
}

interface I3dAsset {
  model: string;
  sampling: string;
  videos: I3dVideoItem[];
}

type LabMode = 'flow' | 'i3d';

const FLOW_STEPS: PipelineStep[] = [
  {
    id: 'flow-it',
    title: '相邻帧时间差分 I_t',
    summary: '画布渲染两帧差分热力图：红色 = 该像素变亮，青色 = 该像素变暗，可切换 3 组 vtest 真实相邻帧对',
    formulaTitle: '时间差分与光流约束方程',
    formulaLatex: 'I_t(x,y) = I_2(x,y) - I_1(x,y) ,  I_x u + I_y v + I_t = 0',
    takeaway: '行人移动处出现成对的红色/青色条纹，条纹间距就是位移量',
  },
  {
    id: 'flow-tensor',
    title: '空间梯度与结构张量 M',
    summary: '点击画布任意网格点，右侧展开 2×2 结构张量 M、最小特征值 λ_min 与是否发生孔径问题的实时判定',
    formulaTitle: '2×2 结构张量与最小特征值',
    formulaLatex:
      'M = [ s_{xx} , s_{xy} ; s_{xy} , s_{yy} ] ,  λ_{min} = \\tfrac{1}{2} ( (s_{xx}+s_{yy}) - √((s_{xx}-s_{yy})² + 4 s_{xy}²) )',
    takeaway: '平坦区两个特征值都接近 0；只有一条边缘时 λ_min≈0 → 孔径问题，无法唯一确定光流',
  },
  {
    id: 'flow-lk',
    title: 'Lucas-Kanade 稀疏光流矢量',
    summary: '前端纯 TS 实时求解并在画布上绘制彩色运动矢量箭头，调窗口半径 / 特征值阈值 / 网格步长实时联动',
    formulaTitle: 'Lucas-Kanade 最小二乘解',
    formulaLatex: '[ u ; v ] = M^{-1} [ -s_{xt} ; -s_{yt} ]',
    pseudoCode: [
      'for (x, y) in grid:',
      '  M, b = accumulate(Ix, Iy, It, window)',
      '  if lambdaMin(M) < minEigThresh: mark invalid   // 平坦区 / 孔径问题',
      '  else: (u, v) = solve(M, b)  // 彩色箭头',
    ],
    highlightLines: [2, 3],
    takeaway: '窗口越大运动场越连贯但边界被抹平；阈值越高有效矢量越少',
  },
  {
    id: 'flow-dense',
    title: 'Farnebäck 稠密光流色轮',
    summary:
      '同时展示前端 HSV 稠密插值场与上机 7 真实 Farnebäck 稠密光流视频，画布右上角给出标准 HSV 方向色轮图例',
    formulaTitle: 'HSV 方向着色编码',
    formulaLatex: 'H = \\tfrac{atan2(v,u)}{2π} ,  S = 0.92 ,  V = \\tfrac{‖(u,v)‖}{max ‖(u,v)‖}',
    takeaway: '色轮颜色代表运动方向，明暗代表速率；与官方 Farnebäck 视频对照可验证前端求解的正确性',
  },
];

const I3D_STEPS: PipelineStep[] = [
  {
    id: 'i3d-inflate',
    title: '2D → 3D 卷积核膨胀 (Inflation)',
    summary: '把 3×3 空间核沿时间轴复制 T 份并按 1/T 归一化，得到 3×3×3 时空卷积核',
    formulaTitle: 'I3D 核膨胀（Bootstrapping 3D from 2D）',
    formulaLatex: 'W_{3D}(t, y, x) = \\tfrac{1}{T} · W_{2D}(y, x)',
    takeaway: '拖动时间切片数 T：核在时间维上被复制并整体缩放，使 2D 预训练权重可直接用于 3D 卷积',
  },
  {
    id: 'i3d-sample',
    title: '时空片段采样与视频播放',
    summary: '切换 archery / basketball / pose 三个真实视频播放，下方分镜条展示 5 张均匀抽样的时序帧',
    formulaTitle: '64 帧时间窗口采样与概率平均',
    formulaLatex: 'x ∈ ℝ^{3 × 64 × 224 × 224} ,  \\bar{p} = \\tfrac{1}{3} Σ_{i=1}^{3} \\mathrm{softmax}(f_{\\theta}(x_i))',
    takeaway: 'I3D 的输入是「RGB × 64 帧」的时空立方体，5 张抽样帧直观呈现时间维度的输入切片',
  },
  {
    id: 'i3d-top5',
    title: 'Top-5 动作概率与 OOD 失败剖析',
    summary: '用横向柱状图展示真实 Top-5 概率分布；选中 pose.mp4 时剖析 Kinetics-400 词表外动作的分布外误判',
    formulaTitle: 'Softmax 概率与 Top-5 概率合计',
    formulaLatex: 'P(y=k | x) = \\tfrac{e^{z_k}}{Σ_j e^{z_j}} ,  \\mathrm{Top5Sum} = Σ_{k=1}^{5} P_{(k)}',
    takeaway: '对比词表内外样本的 Top-5 分布，仅凭概率合计无法确定是否为词表外输入',
  },
];

const KERNEL_2D = [
  [1, 2, 1],
  [2, 4, 2],
  [1, 2, 1],
];

/** 把 RGBA 缓冲区包装成 ImageData（兼容无 ImageData 构造函数的测试环境） */
function rgbaToImageData(rgba: Uint8ClampedArray, width: number, height: number): ImageData | null {
  try {
    return new ImageData(rgba, width, height);
  } catch {
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;
    const img = ctx.createImageData(width, height);
    img.data.set(rgba.subarray(0, width * height * 4));
    return img;
  }
}

/** 把 RGBA 缓冲区绘制到离屏画布，便于 drawImage 叠加 */
function rgbaToCanvas(rgba: Uint8ClampedArray, width: number, height: number): HTMLCanvasElement | null {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;
  const img = rgbaToImageData(rgba, width, height);
  if (!img) return null;
  ctx.putImageData(img, 0, 0);
  return canvas;
}

export const OpticalFlowI3dLab: React.FC<AlgorithmLabProps> = ({ initialView, focusMode }) => {
  const focusedMode = focusMode === 'flow' || focusMode === 'i3d' ? focusMode : undefined;
  const [selectedMode, setMode] = useState<LabMode>(initialView === 'i3d' ? 'i3d' : 'flow');
  const mode = focusedMode ?? selectedMode;
  const [step, setStep] = useState(0);
  const [flowAsset, setFlowAsset] = useState<FlowAsset | null>(null);
  const [i3dAsset, setI3dAsset] = useState<I3dAsset | null>(null);
  const [pairImages, setPairImages] = useState<Array<{ a: ImageData; b: ImageData }> | null>(null);
  const [pairIdx, setPairIdx] = useState(0);

  const [winRadius, setWinRadius] = useState(4);
  const [gridStep, setGridStep] = useState(10);
  const [minEigThresh, setMinEigThresh] = useState(60);
  const [probe, setProbe] = useState<{ x: number; y: number } | null>(null);

  const [videoId, setVideoId] = useState('archery');
  const [sliceCount, setSliceCount] = useState(3);
  const [activeSlice, setActiveSlice] = useState(1);

  const [speed, setSpeed] = useState(1);
  const [darkSlot, setDarkSlot] = useState(true);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const needFlow = focusedMode !== 'i3d';
  const needI3d = focusedMode !== 'flow';
  const assetNotice = useLabJson<FlowAsset>(needFlow ? 'data/m6-video/optical_flow.json' : undefined, setFlowAsset);
  const pairNotice = useLabResource('光流帧对', needFlow && flowAsset ? () => Promise.all(
    flowAsset.pairs.map(async (pair) => ({
      a: await loadImageAsImageData(pair.urlA, 384),
      b: await loadImageAsImageData(pair.urlB, 384),
    })),
  ) : null, setPairImages, [needFlow, flowAsset]);

  const videoNotice = useLabJson<I3dAsset>(needI3d ? 'data/m6-video/i3d_actions.json' : undefined, setI3dAsset);

  const grays = useMemo(() => {
    if (!pairImages) return null;
    return pairImages.map((p) => ({
      prev: rgbaToGray(p.a.data, p.a.width, p.a.height),
      next: rgbaToGray(p.b.data, p.b.width, p.b.height),
      width: p.a.width,
      height: p.a.height,
    }));
  }, [pairImages]);

  const flow = useMemo(() => {
    const g = grays?.[pairIdx];
    if (!g) return null;
    return computeLucasKanadeFlow(g.prev, g.next, g.width, g.height, {
      winRadius,
      gridStep,
      minEigThresh,
      maxFlow: 40,
    });
  }, [grays, pairIdx, winRadius, gridStep, minEigThresh]);

  const probeInfo = useMemo(() => {
    const g = grays?.[pairIdx];
    if (!g || !probe) return null;
    return inspectLkPoint(g.prev, g.next, g.width, g.height, probe.x, probe.y, winRadius, minEigThresh, 40);
  }, [grays, pairIdx, probe, winRadius, minEigThresh]);

  const denseField = useMemo(() => {
    const g = grays?.[pairIdx];
    if (!g || !flow) return null;
    return interpolateFlowToHsvRgba(flow.vectors, g.width, g.height, gridStep, 6);
  }, [grays, pairIdx, flow, gridStep]);

  const wheelCanvas = useMemo(() => rgbaToCanvas(buildDirectionWheelRgba(64), 64, 64), []);

  const pose = i3dAsset?.videos.find(item => item.id === 'pose');
  const posePrediction = pose?.top5[0];
  const poseObservation = pose && posePrediction
    ? `pose.mp4 · Top-1 ${posePrediction.label}（${(posePrediction.probability * 100).toFixed(1)}%），Top-5 合计 ${(pose.top5Sum * 100).toFixed(1)}%`
    : '暂无 pose.mp4 预测数据';
  const video = useMemo(() => {
    if (!i3dAsset) return null;
    return i3dAsset.videos.find((v) => v.id === videoId) ?? i3dAsset.videos[0] ?? null;
  }, [i3dAsset, videoId]);

  const flowThumb = useMemo(() => {
    const img = pairImages?.[pairIdx]?.a;
    return img ? imageDataToThumbDataUrl(img, 120) : '';
  }, [pairImages, pairIdx]);

  // ------------------------------------------------------------------
  // 光流画布绘制
  // ------------------------------------------------------------------
  useEffect(() => {
    if (mode !== 'flow') return;
    const canvas = canvasRef.current;
    const g = grays?.[pairIdx];
    const img = pairImages?.[pairIdx];
    if (!canvas || !g || !img || !flow) return;
    canvas.width = g.width;
    canvas.height = g.height;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;
    ctx.clearRect(0, 0, g.width, g.height);

    if (step === 0) {
      const itImg = rgbaToImageData(flow.itRgba, g.width, g.height);
      if (itImg) ctx.putImageData(itImg, 0, 0);
      return;
    }

    if (step === 3 && denseField) {
      const denseImg = rgbaToImageData(denseField, g.width, g.height);
      if (denseImg) ctx.putImageData(denseImg, 0, 0);
      if (wheelCanvas) {
        ctx.drawImage(wheelCanvas, g.width - 72, 8, 64, 64);
        ctx.fillStyle = 'rgba(15, 23, 42, 0.82)';
        ctx.fillRect(g.width - 72, 74, 64, 14);
        ctx.fillStyle = '#F8FAFC';
        ctx.font = 'bold 9px monospace';
        ctx.fillText('方向色轮', g.width - 64, 84);
      }
      return;
    }

    // 步骤 1 / 2：底图 + 网格点 + 矢量
    ctx.putImageData(img.a, 0, 0);

    if (step === 1) {
      for (const vec of flow.vectors) {
        ctx.beginPath();
        ctx.arc(vec.x, vec.y, vec.valid ? 2.2 : 1.6, 0, Math.PI * 2);
        ctx.fillStyle = vec.valid ? 'rgba(34, 211, 238, 0.9)' : 'rgba(148, 163, 184, 0.75)';
        ctx.fill();
      }
      if (probe) {
        ctx.save();
        ctx.strokeStyle = '#FFFFFF';
        ctx.lineWidth = 1.6;
        ctx.strokeRect(
          probe.x - winRadius,
          probe.y - winRadius,
          winRadius * 2 + 1,
          winRadius * 2 + 1,
        );
        ctx.fillStyle = '#F59E0B';
        ctx.beginPath();
        ctx.arc(probe.x, probe.y, 3.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }
      return;
    }

    // 步骤 2：LK 稀疏矢量箭头
    const ARROW_SCALE = 3;
    for (const vec of flow.vectors) {
      if (!vec.valid) {
        ctx.beginPath();
        ctx.arc(vec.x, vec.y, 1.6, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(148, 163, 184, 0.8)';
        ctx.fill();
        continue;
      }
      const hue = (((vec.angleDeg + 360) % 360) / 360) % 1;
      const [r, gg, b] = hsvToRgb(hue, 0.92, Math.min(1, Math.max(0.35, vec.speed / 6)));
      const ex = vec.x + vec.u * ARROW_SCALE;
      const ey = vec.y + vec.v * ARROW_SCALE;
      const ang = Math.atan2(ey - vec.y, ex - vec.x);
      ctx.strokeStyle = `rgb(${r}, ${gg}, ${b})`;
      ctx.fillStyle = `rgb(${r}, ${gg}, ${b})`;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(vec.x, vec.y);
      ctx.lineTo(ex, ey);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(ex, ey);
      ctx.lineTo(ex - Math.cos(ang - 0.5) * 5, ey - Math.sin(ang - 0.5) * 5);
      ctx.lineTo(ex - Math.cos(ang + 0.5) * 5, ey - Math.sin(ang + 0.5) * 5);
      ctx.closePath();
      ctx.fill();
    }
  }, [mode, step, grays, pairIdx, pairImages, flow, denseField, probe, winRadius, wheelCanvas]);

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const g = grays?.[pairIdx];
    if (!g || !flow) return;
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const ix = ((e.clientX - rect.left) / rect.width) * g.width;
    const iy = ((e.clientY - rect.top) / rect.height) * g.height;

    // 吸附到最近的网格点，保证结构张量与矢量一一对应
    let best: LkFlowVector | null = null;
    let bestDist = Number.POSITIVE_INFINITY;
    for (const vec of flow.vectors) {
      const d = Math.hypot(vec.x - ix, vec.y - iy);
      if (d < bestDist) {
        bestDist = d;
        best = vec;
      }
    }
    if (best) setProbe({ x: best.x, y: best.y });
  };

  const liveSubstitution = useMemo<LiveSubstitutionBlock | undefined>(() => {
    if (mode !== 'flow' || !probeInfo) return undefined;
    const statusText: Record<string, string> = {
      ok: '可解：λ_min 高于阈值，光流唯一确定',
      clamped: '可解但速率超限被截断',
      flat: '低纹理平坦区：两个特征值都接近 0',
      aperture: '孔径问题：仅一个方向有梯度，光流不唯一',
      border: '窗口越界，无法累加结构张量',
      singular: '结构张量退化（det≈0）',
    };
    return {
      label: `网格点 (${probeInfo.x}, ${probeInfo.y}) · ${(probeInfo.winRadius * 2 + 1)}×${probeInfo.winRadius * 2 + 1} 窗口实时代入`,
      expression: `M = [[${probeInfo.sxx.toFixed(0)}, ${probeInfo.sxy.toFixed(0)}], [${probeInfo.sxy.toFixed(0)}, ${probeInfo.syy.toFixed(0)}]] · det = ${probeInfo.det.toFixed(0)}`,
      result: `λ_min = ${probeInfo.lambdaMin.toFixed(1)} · λ_max = ${probeInfo.lambdaMax.toFixed(1)} → (u, v) = (${probeInfo.u.toFixed(2)}, ${probeInfo.v.toFixed(2)})`,
      verdict: statusText[probeInfo.status] ?? probeInfo.status,
      verdictTone:
        probeInfo.status === 'ok' || probeInfo.status === 'clamped'
          ? 'success'
          : probeInfo.status === 'border' || probeInfo.status === 'singular'
            ? 'neutral'
            : 'danger',
    };
  }, [mode, probeInfo]);

  const flowNodes = useMemo(
    () => [
      {
        id: 'it',
        title: '时间差分 I_t',
        inputLabel: `帧 ${flowAsset?.pairs[pairIdx]?.frameA ?? 0}→${flowAsset?.pairs[pairIdx]?.frameB ?? 0}`,
        outputLabel: '红=变亮 · 青=变暗',
        metricLabel: 'I2 - I1',
        thumbnailUrl: flowThumb || undefined,
      },
      {
        id: 'tensor',
        title: '结构张量 M',
        inputLabel: `r=${winRadius}`,
        outputLabel: probeInfo ? `λ_min=${probeInfo.lambdaMin.toFixed(0)}` : '点击网格点',
        metricLabel: '孔径判定',
        thumbnailUrl: flowThumb || undefined,
      },
      {
        id: 'lk',
        title: 'LK 稀疏矢量',
        inputLabel: `step=${gridStep}`,
        outputLabel: `有效 ${flow?.stats.validCount ?? 0}/${flow?.stats.totalCount ?? 0}`,
        metricLabel: `均值 ${(flow?.stats.meanSpeed ?? 0).toFixed(2)} px`,
        thumbnailUrl: flowThumb || undefined,
        retentionPercent: flow
          ? (flow.stats.validCount / Math.max(1, flow.stats.totalCount)) * 100
          : undefined,
      },
      {
        id: 'dense',
        title: '稠密色轮',
        inputLabel: 'HSV 插值场',
        outputLabel: '对照 Farnebäck 视频',
        metricLabel: '方向色轮',
        thumbnailUrl: flowThumb || undefined,
      },
    ],
    [flowAsset, pairIdx, winRadius, gridStep, probeInfo, flow, flowThumb],
  );

  const i3dNodes = useMemo(
    () => [
      {
        id: 'inflate',
        title: '核膨胀',
        inputLabel: `3×3 → 3×3×${sliceCount}`,
        outputLabel: `1/T 归一化 (T=${sliceCount})`,
        metricLabel: 'Inflation',
        thumbnailUrl: video?.thumbs[0] ? resolveAssetUrl(video.thumbs[0].url) : undefined,
      },
      {
        id: 'sample',
        title: '时空采样',
        inputLabel: `${video?.frames ?? 0} 帧`,
        outputLabel: '3 × 64 帧窗口',
        metricLabel: `${video?.fps ?? 0} fps`,
        thumbnailUrl: video?.thumbs[2] ? resolveAssetUrl(video.thumbs[2].url) : undefined,
      },
      {
        id: 'top5',
        title: 'Top-5 概率',
        inputLabel: video?.label ?? '',
        outputLabel: video ? `${(video.top5[0]?.probability * 100).toFixed(1)}% ${video.top5[0]?.label}` : '',
        metricLabel: video?.isOodCase ? 'OOD 误判' : '分布内',
        thumbnailUrl: video?.thumbs[4] ? resolveAssetUrl(video.thumbs[4].url) : undefined,
      },
    ],
    [video, sliceCount],
  );

  const top5Option = useMemo(() => {
    if (!video) return {};
    return {
      grid: { left: 132, right: 44, top: 16, bottom: 26 },
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        valueFormatter: (v: number) => `${(v * 100).toFixed(2)}%`,
      },
      xAxis: {
        type: 'value',
        max: 1,
        axisLabel: { formatter: (v: number) => `${Math.round(v * 100)}%`, fontSize: 10 },
      },
      yAxis: {
        type: 'category',
        inverse: true,
        data: video.top5.map((t) => t.label),
        axisLabel: { fontSize: 10, width: 120, overflow: 'truncate' },
      },
      series: [
        {
          type: 'bar',
          data: video.top5.map((t) => t.probability),
          barWidth: 16,
          itemStyle: {
            color: video.isOodCase ? '#E11D48' : '#4F46E5',
            borderRadius: [0, 4, 4, 0],
          },
          label: {
            show: true,
            position: 'right',
            formatter: (p: { value: number }) => `${(p.value * 100).toFixed(1)}%`,
            fontSize: 10,
          },
        },
      ],
    };
  }, [video]);

  const activeStep = mode === 'flow' ? FLOW_STEPS[step] ?? FLOW_STEPS[0] : I3D_STEPS[step] ?? I3D_STEPS[0];

  const handleModeChange = (next: LabMode) => {
    setMode(next);
    setStep(0);
  };

  return (
    <AlgorithmWorkbench
      resourceNotice={<>{pairNotice}{assetNotice}{videoNotice}</>}
      title={
        focusedMode === 'flow'
          ? 'Lucas–Kanade 稀疏光流与稠密光流场'
          : focusedMode === 'i3d'
            ? 'I3D 膨胀 3D 卷积视频动作识别'
            : '光流场与 3D 动作识别：Optical Flow + I3D'
      }
      subtitle={
        focusedMode === 'flow'
          ? '实时求解 Lucas–Kanade 稀疏光流，对照 HSV 方向色轮与上机 7 的 Farnebäck 稠密光流。'
          : focusedMode === 'i3d'
            ? '观察 2D 卷积核如何扩展到时间维，浏览视频采样窗口与预导出的 Top-5 预测。'
            : '前端纯 TS 实时 Lucas-Kanade 稀疏光流结构张量白盒求解 + HSV 方向色轮，并对照上机 7 真实 Farnebäck 稠密光流与 I3D 三视频预测'
      }
      engine="L1+L3"
      steps={mode === 'flow' ? FLOW_STEPS : I3D_STEPS}
      currentStep={step}
      onStepChange={setStep}
      flowchartSlot={
        <AlgorithmFlowchartPanel
          spec={mode === 'flow' ? LK_FLOWCHART : I3D_FLOWCHART}
          currentStep={step}
          onStepChange={setStep}
          liveMetrics={
            mode === 'flow'
              ? {
                  acc: `win=${2 * winRadius + 1}`,
                  eig: `τ=${minEigThresh}`,
                  solve: flow ? `${flow.stats.validCount} 有效` : undefined,
                }
              : {
                  samp: video?.label,
                  inf: `T=${sliceCount}`,
                  top5: video?.top5[0]?.label,
                }
          }
        />
      }
      speed={speed}
      onSpeedChange={setSpeed}
      enableMacroTour
      onReset={() => {
        if (mode === 'i3d') {
          setVideoId('archery');
          setSliceCount(3);
          setActiveSlice(1);
          return;
        }
        setWinRadius(4);
        setGridStep(10);
        setMinEigThresh(60);
        setProbe(null);
        setPairIdx(0);
      }}
      toolbarExtra={!focusedMode && (
        <div className="flex items-center gap-1 rounded-full border p-0.5" style={{ background: 'var(--bg-surface-alt)', borderColor: 'var(--border-subtle)' }}>
          {(
            [
              ['flow', '光流场解剖 (LK + Farnebäck)'],
              ['i3d', 'I3D 3D 视频动作识别'],
            ] as const
          ).map(([m, label]) => (
            <button
              key={m}
              type="button"
              aria-pressed={mode === m}
              onClick={() => handleModeChange(m)}
              className="cursor-pointer rounded-full px-2.5 py-1 text-[11px] font-semibold transition-all"
              style={
                mode === m
                  ? { background: 'var(--bg-surface-solid)', color: 'var(--accent-primary)', boxShadow: '0 2px 8px rgba(15, 23, 42, 0.08)' }
                  : { color: 'var(--text-secondary)' }
              }
            >
              {label}
            </button>
          ))}
        </div>
      )}
      stageSlot={
        mode === 'flow' ? (
          <CanvasViewport
            width={grays?.[pairIdx]?.width ?? 384}
            height={grays?.[pairIdx]?.height ?? 216}
            darkSlot={darkSlot}
            onDarkSlotChange={setDarkSlot}
            captionLeft={
              step === 0
                ? '红色 = 该像素变亮，青色 = 该像素变暗；条纹的间距就是两帧之间的位移'
                : step === 1
                  ? '点击任意网格点查看其 2×2 结构张量与孔径问题判定（白色方框 = 累加窗口）'
                  : step === 2
                    ? '彩色箭头 = LK 稀疏光流（颜色=方向，长度=速率×3），灰点 = 被阈值剔除'
                    : '画布 = 前端 HSV 稠密插值场，右上角 = 方向色轮；下方为官方 Farnebäck 稠密光流视频'
            }
            captionRight={
              flow
                ? `有效 ${flow.stats.validCount}/${flow.stats.totalCount} · 均值 ${flow.stats.meanSpeed.toFixed(2)} px`
                : undefined
            }
          >
            <div className="flex w-full flex-col items-center gap-2">
              <canvas
                ref={canvasRef}
                onClick={handleCanvasClick}
                className="block max-h-[300px] w-auto max-w-full cursor-crosshair rounded-lg shadow-md"
              />
              {step === 3 && flowAsset?.denseVideoUrl && (
                <div className="w-full space-y-1">
                  <div className="mono text-center text-[11px]" style={{ color: 'var(--text-muted)' }}>
                    上机 7 官方 Farnebäck 稠密光流视频（768×576 · 10 fps）
                  </div>
                  <video
                    src={resolveAssetUrl(flowAsset.denseVideoUrl)}
                    controls
                    muted
                    loop
                    playsInline
                    className="mx-auto block max-h-[240px] w-auto max-w-full rounded-lg shadow-md"
                  />
                </div>
              )}
            </div>
          </CanvasViewport>
        ) : step === 0 ? (
          <div className="spectral-panel space-y-3 p-4">
            <div className="text-xs font-bold" style={{ color: 'var(--text-primary)' }}>
              2D 空间核沿时间轴复制为 3D 时空核（点击任一时间切片高亮）
            </div>
            <div className="flex flex-wrap items-end justify-center gap-3">
              {Array.from({ length: sliceCount }, (_, t) => (
                <button
                  key={t}
                  type="button"
                  onClick={() => setActiveSlice(t)}
                  className="cursor-pointer rounded-lg border p-2 transition-all"
                  style={{
                    borderColor: t === activeSlice ? 'var(--accent-primary)' : 'var(--border-subtle)',
                    background: t === activeSlice ? 'var(--accent-primary-soft)' : 'var(--bg-surface)',
                  }}
                >
                  <svg width={96} height={96} viewBox="0 0 96 96" aria-label={`时间切片 t=${t}`}>
                    {KERNEL_2D.map((row, r) =>
                      row.map((v, c) => (
                        <g key={`${r}-${c}`}>
                          <rect
                            x={c * 32 + 2}
                            y={r * 32 + 2}
                            width={28}
                            height={28}
                            rx={4}
                            fill={`rgba(79, 70, 229, ${0.12 + (v / 4) * 0.5})`}
                            stroke="rgba(79, 70, 229, 0.45)"
                          />
                          <text
                            x={c * 32 + 16}
                            y={r * 32 + 20}
                            textAnchor="middle"
                            fontSize="11"
                            fontFamily="monospace"
                            fill="#1E293B"
                          >
                            {(v / sliceCount).toFixed(2)}
                          </text>
                        </g>
                      )),
                    )}
                  </svg>
                  <div className="mono mt-1 text-center text-[10.5px]" style={{ color: 'var(--text-muted)' }}>
                    t = {t}
                  </div>
                </button>
              ))}
              <div className="mono pb-6 text-xs" style={{ color: 'var(--accent-secondary)' }}>
                →
                <div className="mt-1 text-[10.5px]" style={{ color: 'var(--text-muted)' }}>
                  时间轴 T = {sliceCount}
                </div>
              </div>
            </div>
            <div className="mono text-center text-[11px]" style={{ color: 'var(--text-secondary)' }}>
              当前切片 t={activeSlice}：W_3D({activeSlice}, y, x) = W_2D(y, x) / {sliceCount} ={' '}
              {KERNEL_2D.map((row) => row.map((v) => (v / sliceCount).toFixed(2)).join(' ')).join(' | ')}
            </div>
          </div>
        ) : (
          <div className="spectral-panel space-y-3 p-4">
            {video && (
              <>
                <video
                  key={video.id}
                  src={resolveAssetUrl(video.videoUrl)}
                  controls
                  muted
                  loop
                  playsInline
                  className="mx-auto block max-h-[260px] w-auto max-w-full rounded-lg shadow-md"
                />
                <div className="text-center text-xs font-semibold" style={{ color: 'var(--text-secondary)' }}>
                  {video.label} · {video.width}×{video.height} · {video.frames} 帧 · {video.fps} fps
                </div>
                <div className="grid grid-cols-5 gap-1.5">
                  {video.thumbs.map((t) => (
                    <div key={t.index} className="space-y-0.5">
                      <img
                        src={resolveAssetUrl(t.url)}
                        alt={`${video.label} 第 ${t.frame} 帧`}
                        className="w-full rounded border object-cover"
                        style={{ borderColor: 'var(--border-subtle)' }}
                      />
                      <div className="mono text-center text-[10px]" style={{ color: 'var(--text-muted)' }}>
                        帧 {t.frame}
                      </div>
                    </div>
                  ))}
                </div>
                {step === 2 && <MetricChart option={top5Option} height={220} />}
              </>
            )}
          </div>
        )
      }
      controlsSlot={
        mode === 'flow' ? (
          <>
            <div className="spectral-panel space-y-3 p-3.5 text-xs">
              <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                相邻帧对与 LK 求解参数
              </div>

              <div className="flex items-center justify-between gap-2">
                <span>真实相邻帧对</span>
                <div className="flex gap-1">
                  {(flowAsset?.pairs ?? []).map((p, i) => (
                    <button
                      key={p.id}
                      type="button"
                      onClick={() => {
                        setPairIdx(i);
                        setProbe(null);
                      }}
                      className="mono cursor-pointer rounded-full border px-2 py-0.5 text-[10.5px] font-bold"
                      style={
                        pairIdx === i
                          ? { background: 'var(--accent-primary)', color: '#fff', borderColor: 'transparent' }
                          : { background: '#fff', borderColor: 'var(--border-subtle)' }
                      }
                    >
                      {p.frameA}→{p.frameB}
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <div className="mb-1 flex justify-between">
                  <span>窗口半径 r（窗口边长 2r+1）</span>
                  <span className="mono font-bold" style={{ color: 'var(--accent-primary)' }}>
                    {winRadius}
                  </span>
                </div>
                <input
                  type="range"
                  min={1}
                  max={12}
                  step={1}
                  value={winRadius}
                  onChange={(e) => setWinRadius(Number(e.target.value))}
                  aria-label="窗口半径"
                />
              </div>

              <div>
                <div className="mb-1 flex justify-between">
                  <span>最小特征值阈值 λ_min</span>
                  <span className="mono font-bold" style={{ color: 'var(--sem-outlier)' }}>
                    {minEigThresh}
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={400}
                  step={10}
                  value={minEigThresh}
                  onChange={(e) => setMinEigThresh(Number(e.target.value))}
                  aria-label="最小特征值阈值"
                />
              </div>

              <div>
                <div className="mb-1 flex justify-between">
                  <span>网格采样步长</span>
                  <span className="mono font-bold" style={{ color: 'var(--accent-secondary)' }}>
                    {gridStep} px
                  </span>
                </div>
                <input
                  type="range"
                  min={4}
                  max={24}
                  step={2}
                  value={gridStep}
                  onChange={(e) => setGridStep(Number(e.target.value))}
                  aria-label="网格采样步长"
                />
              </div>
            </div>

            <ScenarioPresetBar
              presets={[
                {
                  id: 'small-window',
                  label: '小窗口锐利运动 (r=3)',
                  badge: '细节敏锐',
                  observation:
                    '窗口半径降到 3：运动边界更锐利，但平坦区与噪声点更容易被判定为不可解，矢量更稀疏',
                  onApply: () => {
                    setMode('flow');
                    setStep(2);
                    setWinRadius(3);
                    setGridStep(8);
                    setMinEigThresh(60);
                  },
                },
                {
                  id: 'large-window',
                  label: '大窗口平滑抗噪 (r=9)',
                  badge: '运动场连贯',
                  observation:
                    '窗口半径升到 9：运动场更连贯、抗噪更强，但行人轮廓处的光流被抹平，边界略平滑',
                  onApply: () => {
                    setMode('flow');
                    setStep(2);
                    setWinRadius(9);
                    setGridStep(12);
                    setMinEigThresh(60);
                  },
                },
                ...(focusedMode ? [] : [{
                  id: 'i3d-ood',
                  label: 'I3D 域外 OOD 误判剖析',
                  badge: 'pose.mp4',
                  observation: poseObservation,
                  onApply: () => {
                    setMode('i3d');
                    setVideoId('pose');
                    setStep(2);
                  },
                }]),
              ]}
            />
          </>
        ) : (
          <>
            <div className="spectral-panel space-y-3 p-3.5 text-xs">
              <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                I3D 输入视频与核膨胀参数
              </div>

              <div className="flex items-center justify-between gap-2">
                <span>测试视频</span>
                <div className="flex flex-wrap gap-1">
                  {(i3dAsset?.videos ?? []).map((v) => (
                    <button
                      key={v.id}
                      type="button"
                      onClick={() => setVideoId(v.id)}
                      className="mono cursor-pointer rounded-full border px-2 py-0.5 text-[10.5px] font-bold"
                      style={
                        videoId === v.id
                          ? { background: 'var(--accent-primary)', color: '#fff', borderColor: 'transparent' }
                          : { background: '#fff', borderColor: 'var(--border-subtle)' }
                      }
                    >
                      {v.id}
                    </button>
                  ))}
                </div>
              </div>

              {step === 0 && (
                <div>
                  <div className="mb-1 flex justify-between">
                    <span>时间切片数 T（3×3×T 时空核）</span>
                    <span className="mono font-bold" style={{ color: 'var(--accent-primary)' }}>
                      {sliceCount}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={1}
                    max={5}
                    step={1}
                    value={sliceCount}
                    onChange={(e) => {
                      const next = Number(e.target.value);
                      setSliceCount(next);
                      setActiveSlice(Math.min(activeSlice, next - 1));
                    }}
                    aria-label="时间切片数"
                  />
                </div>
              )}

              <div
                className="mono rounded-md px-2 py-1.5 text-[11px]"
                style={{ background: 'var(--bg-surface-alt)', color: 'var(--text-muted)' }}
              >
                {i3dAsset?.model} · {i3dAsset?.sampling}
              </div>
            </div>

            <ScenarioPresetBar
              presets={[
                {
                  id: 'i3d-ood-2',
                  label: 'I3D 域外 OOD 误判剖析',
                  badge: 'pose.mp4',
                  observation: poseObservation,
                  onApply: () => {
                    setMode('i3d');
                    setVideoId('pose');
                    setStep(2);
                  },
                },
                {
                  id: 'i3d-inflate',
                  label: '核膨胀 T=5',
                  badge: '3×3×5',
                  observation:
                    '时间切片数升到 5：2D 核沿时间轴复制 5 份并整体除以 5，时间感受野随之扩大',
                  onApply: () => {
                    setMode('i3d');
                    setStep(0);
                    setSliceCount(5);
                    setActiveSlice(2);
                  },
                },
                ...(focusedMode ? [] : [{
                  id: 'back-to-lk',
                  label: '回到 LK 稀疏光流',
                  badge: 'r=4',
                  observation: '已切回光流模式并载入默认 LK 参数（r=4、阈值 60、步长 10）',
                  onApply: () => {
                    setMode('flow');
                    setStep(2);
                    setWinRadius(4);
                    setGridStep(10);
                    setMinEigThresh(60);
                  },
                }]),
              ]}
            />
          </>
        )
      }
      analysisSlot={
        mode === 'flow' ? (
          <>
            <div className="spectral-panel space-y-2 p-3.5 text-xs">
              <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                LK 求解统计
              </div>
              <div className="grid grid-cols-3 gap-1.5 text-center">
                <div className="rounded border px-1 py-1" style={{ borderColor: 'var(--border-subtle)' }}>
                  <div className="text-[9px]" style={{ color: 'var(--text-muted)' }}>
                    有效矢量
                  </div>
                  <div className="mono font-bold">
                    {flow?.stats.validCount ?? 0}/{flow?.stats.totalCount ?? 0}
                  </div>
                </div>
                <div className="rounded border px-1 py-1" style={{ borderColor: 'var(--border-subtle)' }}>
                  <div className="text-[9px]" style={{ color: 'var(--text-muted)' }}>
                    平坦区剔除
                  </div>
                  <div className="mono font-bold">{flow?.stats.rejectedFlat ?? 0}</div>
                </div>
                <div className="rounded border px-1 py-1" style={{ borderColor: 'var(--border-subtle)' }}>
                  <div className="text-[9px]" style={{ color: 'var(--text-muted)' }}>
                    孔径问题剔除
                  </div>
                  <div className="mono font-bold">{flow?.stats.rejectedAperture ?? 0}</div>
                </div>
              </div>
              <div className="mono rounded bg-white/70 p-2 leading-relaxed">
                平均速率 {flow?.stats.meanSpeed.toFixed(3) ?? '—'} px · 最大速率{' '}
                {flow?.stats.maxSpeed.toFixed(3) ?? '—'} px · 截断 {flow?.stats.clampedCount ?? 0} 点
              </div>
            </div>

            {probeInfo && (
              <div className="spectral-panel space-y-2 p-3.5 text-xs">
                <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                  网格点 ({probeInfo.x}, {probeInfo.y}) 结构张量解剖
                </div>
                <div className="mono rounded bg-white/70 p-2 leading-relaxed">
                  s_xx = {probeInfo.sxx.toFixed(1)} · s_yy = {probeInfo.syy.toFixed(1)} · s_xy ={' '}
                  {probeInfo.sxy.toFixed(1)}
                  <br />
                  s_xt = {probeInfo.sxt.toFixed(1)} · s_yt = {probeInfo.syt.toFixed(1)} · det ={' '}
                  {probeInfo.det.toFixed(1)}
                  <br />
                  λ_min = {probeInfo.lambdaMin.toFixed(2)} · λ_max = {probeInfo.lambdaMax.toFixed(2)}
                  <br />
                  (u, v) = ({probeInfo.u.toFixed(3)}, {probeInfo.v.toFixed(3)}) · 速率{' '}
                  {probeInfo.speed.toFixed(3)} px · 方向 {probeInfo.angleDeg.toFixed(1)}°
                </div>
                <div
                  className="rounded-lg p-2 font-semibold"
                  style={
                    probeInfo.valid
                      ? { background: 'rgba(5,150,105,0.10)', color: 'var(--sem-inlier)' }
                      : { background: 'rgba(225,29,72,0.08)', color: 'var(--sem-outlier)' }
                  }
                >
                  判定：{probeInfo.status === 'ok' ? '可解（λ_min ≥ 阈值）' : probeInfo.status === 'flat' ? '低纹理平坦区 → 剔除' : probeInfo.status === 'aperture' ? '孔径问题 → 剔除' : '窗口越界 / 退化'}
                </div>
              </div>
            )}
          </>
        ) : (
          <div className="spectral-panel space-y-2 p-3.5 text-xs">
            <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
              Top-5 概率明细
            </div>
            {video && (
              <>
                <div className="space-y-1">
                  {video.top5.map((t, i) => (
                    <div key={t.label} className="flex items-center justify-between gap-2">
                      <span className="truncate" style={{ color: 'var(--text-secondary)' }}>
                        {i + 1}. {t.label}
                      </span>
                      <span className="mono font-bold" style={{ color: i === 0 ? 'var(--accent-primary)' : 'var(--text-muted)' }}>
                        {(t.probability * 100).toFixed(2)}%
                      </span>
                    </div>
                  ))}
                </div>
                <div
                  className="rounded-lg p-2 leading-relaxed"
                  style={
                    video.isOodCase
                      ? { background: 'rgba(225,29,72,0.08)', color: 'var(--sem-outlier)' }
                      : { background: 'rgba(5,150,105,0.10)', color: 'var(--sem-inlier)' }
                  }
                >
                  Top-5 概率合计 {(video.top5Sum * 100).toFixed(1)}% ·{' '}
                  {video.isOodCase ? '分布外（OOD）输入' : '分布内输入'}
                </div>
                <div className="leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                  {video.note}
                </div>
              </>
            )}
          </div>
        )
      }
      formulaSlot={
        <FormulaCodeCard
          title={activeStep.formulaTitle ?? activeStep.title}
          description={activeStep.summary}
          formula={activeStep.formulaLatex ?? ''}
          pseudoCode={activeStep.pseudoCode}
          highlightLines={activeStep.highlightLines}
          liveSubstitution={liveSubstitution}
        />
      }
      insightSlot={
        <div className="spectral-panel space-y-2.5 p-3.5 text-xs leading-relaxed">
          <div className="font-bold" style={{ color: 'var(--text-primary)' }}>
            {mode === 'flow' ? '光流求解要点' : 'I3D 时空卷积要点'}
          </div>
          {mode === 'flow' ? (
            <>
              <div style={{ color: 'var(--text-secondary)' }}>
                光流约束方程 I_x·u + I_y·v + I_t = 0 只有一个方程、两个未知数，必须加窗口最小二乘约束（LK）
                或全局平滑约束（稠密光流）才能求解。
              </div>
              <div style={{ color: 'var(--text-secondary)' }}>
                结构张量的最小特征值 λ_min 决定可解性：平坦区两个特征值都接近 0；只有一条边缘时
                λ_min≈0（孔径问题），光流沿边缘方向不唯一。
              </div>
              <div style={{ color: 'var(--text-secondary)' }}>
                HSV 色轮把「方向 → 色相、速率 → 明度」编码成颜色，可与官方 Farnebäck 视频直接对照。
              </div>
            </>
          ) : (
            <>
              <div style={{ color: 'var(--text-secondary)' }}>
                I3D 把 Inception-V1 的 2D 卷积核沿时间轴复制并按 1/T 归一化，从而复用 ImageNet 预训练权重，
                同时让网络具备时间感受野。
              </div>
              <div style={{ color: 'var(--text-secondary)' }}>
                输入为 RGB × 64 帧的时空立方体，本实验对前 10 秒均匀取 3 个窗口并对 softmax 概率取平均。
              </div>
              <div style={{ color: 'var(--text-secondary)' }}>
                pose.mp4 的动作不在 Kinetics-400 的 400 类词表内，模型只能在词表内找最相近类别，
                {poseObservation}。
              </div>
            </>
          )}
        </div>
      }
      stageFooterSlot={
        <ProcessFlowStrip
          title={
            mode === 'flow'
              ? '光流分镜胶片带：差分 → 结构张量 → LK 矢量 → 稠密色轮'
              : 'I3D 分镜胶片带：核膨胀 → 时空采样 → Top-5 概率'
          }
          compact
          nodes={mode === 'flow' ? flowNodes : i3dNodes}
          currentStep={step}
          onStepSelect={setStep}
        />
      }
    />
  );
};

export default OpticalFlowI3dLab;
