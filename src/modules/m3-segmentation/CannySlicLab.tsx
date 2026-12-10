import React, { useEffect, useMemo, useRef, useState } from 'react';
import { AlgorithmWorkbench } from '../../components/workbench/AlgorithmWorkbench';
import { AlgorithmFlowchartPanel } from '../../components/workbench/AlgorithmFlowchartPanel';
import { CANNY_FLOWCHART, SLIC_FLOWCHART } from './flowcharts';
import { CanvasViewport } from '../../components/workbench/CanvasViewport';
import { CompareStage, type StageViewMode } from '../../components/workbench/CompareStage';
import { FormulaCodeCard, type LiveSubstitutionBlock } from '../../components/workbench/FormulaCodeCard';
import { PixelLoupe } from '../../components/workbench/PixelLoupe';
import { ProcessFlowStrip } from '../../components/workbench/ProcessFlowStrip';
import { SamplePicker } from '../../components/workbench/SamplePicker';
import { ScenarioPresetBar } from '../../components/workbench/ScenarioPresetBar';
import { SubStepScrubber } from '../../components/workbench/SubStepScrubber';
import {
  buildGaussianKernel1D,
  getCannyNmsNeighborPositions,
  inspectCannyPixel,
  renderCannyStepRgba,
  runCanny5Steps,
} from '../../core/algorithms/canny';
import { runSlicInWorker } from '../../core/workers/cvWorkerClient';
import { runSlicSuperpixels, type Point2D } from '../../core/algorithms/clustering';
import { rgbaToThumbDataUrl } from '../../core/thumbUtils';
import {
  createSyntheticCalibrationImageData,
  loadImageAsImageData,
} from '../../core/assetLoader';
import type { AlgorithmLabProps, PipelineStep, SampleImageItem } from '../../core/types';

const SAMPLES: SampleImageItem[] = [
  { id: 'lena', label: 'Lena 标准图', url: 'data/samples/lena.png' },
  { id: 'cat', label: '猫咪轮廓', url: 'data/samples/cat.png' },
  { id: 'rice', label: '米粒分割图', url: 'data/samples/rice.png' },
  { id: 'eiffel1', label: '埃菲尔铁塔', url: 'data/samples/Eiffel_1.jpg' },
];

const CANNY_STEPS: PipelineStep[] = [
  {
    id: 'c-gray',
    title: '灰度化输入',
    summary: '消除色度干扰，提取亮度标量场 I(x, y)',
    formulaTitle: 'Step 1 · 亮度标量场构建',
    formulaLatex: 'I(x, y) = 0.299R + 0.587G + 0.114B',
  },
  {
    id: 'c-gauss',
    title: '高斯平滑调 σ',
    summary: '抑制高频传感器噪点；σ 越大抗噪越强，但边缘定位精度略有平滑偏移',
    formulaTitle: 'Step 2 · 可分离二维高斯核卷积',
    formulaLatex: 'I_σ = G_σ(x) * [ G_σ(y) * I(x, y) ]',
  },
  {
    id: 'c-grad',
    title: '梯度幅值与方向色图',
    summary: '将梯度方向量化为 0°(青)、45°(绿)、90°(紫)、135°(橙) 四个主方向扇区',
    formulaTitle: 'Step 3 · 梯度模长与法向角量化',
    formulaLatex: 'M = √(G_x² + G_y²) ,  θ = atan2(G_y, G_x) ∈ {0°, 45°, 90°, 135°}',
  },
  {
    id: 'c-nms',
    title: 'NMS 脊线细化',
    summary: '仅保留沿梯度正负方向局部极大值像素，将宽厚边缘压缩为 1 像素单脊线',
    formulaTitle: 'Step 4 · 沿梯度方向非极大值抑制',
    formulaLatex: 'NMS(x,y) = M(x,y)  if  M(x,y) ≥ max(M(p⁺), M(p⁻))  else  0',
  },
  {
    id: 'c-hyst',
    title: '双阈值三色滞后连接',
    summary: '绿=强边缘(≥High) · 橙=连通强边缘而保留的弱边缘 · 红=孤立被抑制的弱边缘噪声',
    formulaTitle: 'Step 5 · 双阈值 BFS 连通域滞后追踪',
    formulaLatex: 'Keep weak(p)  iff  ∃ path(p ↝ q) in 8-neighborhood with M(q) ≥ T_high',
    pseudoCode: [
      'strongQueue = pixels.filter(p => nms[p] >= highThreshold)',
      'while strongQueue.notEmpty():',
      '  curr = strongQueue.pop()',
      '  for nb in neighbors8(curr):',
      '    if lowThreshold <= nms[nb] < highThreshold: promoteToEdge(nb)',
    ],
    highlightLines: [0, 4],
  },
];

const SLIC_STEPS: PipelineStep[] = [
  {
    id: 's-grid',
    title: '均匀网格种子初始化',
    summary: '按步长 S = √(N/K) 均匀撒点，并在 3×3 邻域微调至最小梯度处避开噪点边缘',
    formulaTitle: 'SLIC 网格步长初始化',
    formulaLatex: 'S = √( (W · H) / K )',
  },
  {
    id: 's-iter',
    title: '2S×2S 局部聚类迭代',
    summary: '限制每个种子仅在 2S×2S 局部窗口搜索，复杂度从 O(N·K) 降至线性 O(N)',
    formulaTitle: 'SLIC 色彩+空间紧密度联合距离',
    formulaLatex: 'D = √( d_color² + (M / S)² · d_xy² )',
    pseudoCode: [
      'for iter in 1..maxIter:',
      '  for center_k in centers:',
      '    for pixel in window2Sx2S(center_k):',
      '      d = dcSq + (M / S)^2 * dsSq',
      '      if d < bestDist[pixel]: assign(pixel, k)',
      '  recomputeClusterMeans(centers)',
    ],
    highlightLines: [2, 3, 4],
  },
  {
    id: 's-update',
    title: '质心重算与位移收敛',
    summary: '按像素归属重算超像素几何质心，观察各质心相对初始网格的位移随迭代趋稳',
    formulaTitle: '簇内坐标均值与质心位移',
    formulaLatex: 'c_k = (1 / |C_k|) · Σ_{p∈C_k} p ,  Δ_k = ‖c_k − g_k‖₂',
  },
  {
    id: 's-final',
    title: '超像素轮廓贴合',
    summary: '调节紧密度 M 权衡「边界贴合物体轮廓」与「超像素网格规整度」',
    formulaTitle: '紧密度因子 M 的几何意义',
    formulaLatex: 'M ↑ ⇒ 空间权重增大（网格更方正）；M ↓ ⇒ 颜色权重主导（紧贴复杂边缘）',
  },
];

interface SlicFrame {
  rgba: Uint8ClampedArray | null;
  labels?: Int32Array;
  centers: Array<Point2D & { r?: number; g?: number; b?: number }>;
  count: number;
  ms: number;
}

const EMPTY_SLIC_FRAME: SlicFrame = { rgba: null, centers: [], count: 0, ms: 0 };

function measureSlicDisplacement(labels: Int32Array, seeds: Point2D[], width: number) {
  const sums = seeds.map(() => ({ x: 0, y: 0, count: 0 }));
  for (let i = 0; i < labels.length; i++) {
    const sum = sums[labels[i]];
    if (!sum) continue;
    sum.x += i % width;
    sum.y += Math.floor(i / width);
    sum.count++;
  }

  const vectors = seeds.map((seed, index) => {
    const sum = sums[index];
    const center = sum.count ? { x: sum.x / sum.count, y: sum.y / sum.count } : seed;
    return { seed, center, distance: Math.hypot(center.x - seed.x, center.y - seed.y) };
  });
  let sumDistance = 0;
  let farthest = 0;
  for (let i = 0; i < vectors.length; i++) {
    sumDistance += vectors[i].distance;
    if (vectors[i].distance > vectors[farthest].distance) farthest = i;
  }
  return { vectors, average: sumDistance / Math.max(1, vectors.length), farthest };
}

// 简化 sRGB → CIELAB 转换，供 SLIC 5D 距离分解实时演算
function rgbToLab(r: number, g: number, b: number): [number, number, number] {
  const toLinear = (c: number) => {
    const v = c / 255;
    return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
  };
  const rl = toLinear(r);
  const gl = toLinear(g);
  const bl = toLinear(b);
  let x = (rl * 0.4124 + gl * 0.3576 + bl * 0.1805) / 0.95047;
  let y = rl * 0.2126 + gl * 0.7152 + bl * 0.0722;
  let z = (rl * 0.0193 + gl * 0.1192 + bl * 0.9505) / 1.08883;
  const f = (t: number) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  x = f(x);
  y = f(y);
  z = f(z);
  return [116 * y - 16, 500 * (x - y), 200 * (y - z)];
}

// 滞后连接逐圈扩散渲染：hop 内点亮强边缘种子与连通弱边缘，孤立弱边灰化熄灭
function renderHysteresisDiffusion(
  res: ReturnType<typeof runCanny5Steps>,
  hop: number,
  dark: boolean,
): Uint8ClampedArray {
  const n = res.width * res.height;
  const out = new Uint8ClampedArray(n * 4);
  const bg = dark ? [15, 21, 38] : [243, 246, 252];
  for (let i = 0; i < n; i++) {
    const cls = res.edgeClass[i];
    const o = i * 4;
    let c: number[] = bg;
    if (cls === 2) {
      c = dark ? [16, 235, 160] : [5, 150, 105];
    } else if (cls === 1) {
      c =
        res.edgeHop[i] <= hop
          ? dark
            ? [251, 191, 36]
            : [217, 119, 6]
          : dark
            ? [58, 64, 88]
            : [210, 218, 230];
    } else if (cls === 3) {
      c = dark ? [86, 40, 58] : [224, 200, 210];
    }
    out[o] = c[0];
    out[o + 1] = c[1];
    out[o + 2] = c[2];
    out[o + 3] = 255;
  }
  return out;
}

export const CannySlicLab: React.FC<AlgorithmLabProps> = ({ initialView, focusMode }) => {
  const focusedMode = focusMode === 'slic' || focusMode === 'canny' ? focusMode : undefined;
  const [selectedAlgo, setSubAlgo] = useState<'canny' | 'slic'>(initialView === 'slic' ? 'slic' : 'canny');
  const subAlgo = focusedMode ?? selectedAlgo;
  const [step, setStep] = useState(focusedMode ? 0 : subAlgo === 'slic' ? 1 : 4);
  const [selectedSample, setSelectedSample] = useState('lena');
  const [srcImg, setSrcImg] = useState<ImageData>(() =>
    createSyntheticCalibrationImageData(340, 250),
  );

  // Canny 参数
  const [sigma, setSigma] = useState(1.2);
  const [lowThresh, setLowThresh] = useState(26);
  const [highThresh, setHighThresh] = useState(68);
  const [showTriColor, setShowTriColor] = useState(true);

  // SLIC 参数
  const [slicK, setSlicK] = useState(80);
  const [compactness, setCompactness] = useState(22);
  const [slicIter, setSlicIter] = useState(6);
  const [showCenters, setShowCenters] = useState(true);
  const [slicFrame, setSlicFrame] = useState<{ source: ImageData; key: string; frame: SlicFrame } | null>(null);
  const slicKey = `${slicK}/${compactness}/${slicIter}`;
  const slicState = slicFrame?.source === srcImg && slicFrame.key === slicKey ? slicFrame.frame : EMPTY_SLIC_FRAME;
  const slicSpacing = Math.max(4, Math.round(Math.sqrt(srcImg.width * srcImg.height / slicK)));
  const slicSeeds = useMemo(() => {
    const seeds: Point2D[] = [];
    if (subAlgo !== 'slic') return seeds;
    for (let y = Math.floor(slicSpacing / 2); y < srcImg.height; y += slicSpacing) {
      for (let x = Math.floor(slicSpacing / 2); x < srcImg.width; x += slicSpacing) seeds.push({ x, y });
    }
    return seeds;
  }, [subAlgo, slicSpacing, srcImg.width, srcImg.height]);
  const slicDisplacement = useMemo(
    () => subAlgo === 'slic' && step === 2 && slicState.labels
      ? measureSlicDisplacement(slicState.labels, slicSeeds, srcImg.width)
      : null,
    [subAlgo, step, slicState.labels, slicSeeds, srcImg.width],
  );
  const displacementBands = useMemo(() => {
    const bands = [
      { label: '≤1 px', max: 1, color: 'var(--sem-inlier)', count: 0 },
      { label: '1–3 px', max: 3, color: 'var(--accent-secondary)', count: 0 },
      { label: '3–6 px', max: 6, color: 'var(--accent-primary)', count: 0 },
      { label: '>6 px', max: Infinity, color: 'var(--sem-anchor)', count: 0 },
    ];
    for (const { distance } of slicDisplacement?.vectors ?? []) {
      const band = bands.find(({ max }) => distance <= max);
      if (band) band.count++;
    }
    return bands;
  }, [slicDisplacement]);

  const [isPlaying, setIsPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [darkSlot, setDarkSlot] = useState(true);
  // 舞台前后对比模式与叠层透明度
  const [stageMode, setStageMode] = useState<StageViewMode>('single');
  const [overlayAlpha, setOverlayAlpha] = useState(0.5);
  const [probePos, setProbePos] = useState({ x: 170, y: 125 });
  // 滞后连接扩散动画的当前跳数（null 表示全展开 = maxHopTotal）
  const [hystHop, setHystHop] = useState<number | null>(null);
  const [hystPlaying, setHystPlaying] = useState(false);
  // SLIC 点击的超像素取样点（用于 5D 距离分解）
  const [slicProbe, setSlicProbe] = useState<{ x: number; y: number } | null>(null);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    let cancelled = false;
    const item = SAMPLES.find((s) => s.id === selectedSample);
    if (item) {
      loadImageAsImageData(item.url, 340).then((img) => {
        if (!cancelled) setSrcImg(img);
      });
    }
    return () => {
      cancelled = true;
    };
  }, [selectedSample]);

  const cannyResult = useMemo(
    () =>
      runCanny5Steps(srcImg.data, srcImg.width, srcImg.height, {
        sigma,
        lowThreshold: lowThresh,
        highThreshold: highThresh,
      }),
    [srcImg, sigma, lowThresh, highThresh],
  );

  const probe = useMemo(
    () => inspectCannyPixel(cannyResult, srcImg.data, probePos.x, probePos.y),
    [cannyResult, srcImg, probePos],
  );

  const gaussianKernel = useMemo(() => buildGaussianKernel1D(sigma), [sigma]);

  const strongestEdgeProbe = useMemo(() => {
    let bestIdx = 0;
    let best = -1;
    for (let i = 0; i < cannyResult.nms.length; i++) {
      if (cannyResult.nms[i] > best) {
        best = cannyResult.nms[i];
        bestIdx = i;
      }
    }
    return {
      x: bestIdx % cannyResult.width,
      y: Math.floor(bestIdx / cannyResult.width),
    };
  }, [cannyResult]);

  useEffect(() => {
    setProbePos(strongestEdgeProbe);
  }, [strongestEdgeProbe]);

  const nmsPositiveCount = useMemo(() => {
    let count = 0;
    for (const v of cannyResult.nms) if (v > 0) count++;
    return count;
  }, [cannyResult]);

  // 滞后连接的最大扩散跳数（BFS 距强边缘种子）
  const maxHopTotal = useMemo(() => {
    let m = 0;
    for (let i = 0; i < cannyResult.edgeClass.length; i++) {
      if (cannyResult.edgeClass[i] === 1 && cannyResult.edgeHop[i] > m) m = cannyResult.edgeHop[i];
    }
    return m;
  }, [cannyResult]);
  const effectiveHystHop = hystHop ?? maxHopTotal;

  // 当前 hop 下已扩散点亮的连通弱边数量
  const litWeakCount = useMemo(() => {
    let cnt = 0;
    for (let i = 0; i < cannyResult.edgeClass.length; i++) {
      if (cannyResult.edgeClass[i] === 1 && cannyResult.edgeHop[i] <= effectiveHystHop) cnt++;
    }
    return cnt;
  }, [cannyResult, effectiveHystHop]);

  // SLIC 点击超像素的 5D 距离分解（色彩 d_c、空间 d_s、紧致度 m、合成 D）
  const slicDecomp = useMemo(() => {
    if (subAlgo !== 'slic' || !slicProbe || !slicState.rgba) return null;
    const { width: w, height: h } = srcImg;
    const px = Math.max(0, Math.min(w - 1, slicProbe.x));
    const py = Math.max(0, Math.min(h - 1, slicProbe.y));
    const pIdx = (py * w + px) * 4;
    const pr = srcImg.data[pIdx];
    const pg = srcImg.data[pIdx + 1];
    const pb = srcImg.data[pIdx + 2];
    const assigned = slicState.centers[slicState.labels?.[pIdx / 4] ?? -1];
    const cr = assigned?.r ?? slicState.rgba[pIdx];
    const cg = assigned?.g ?? slicState.rgba[pIdx + 1];
    const cb = assigned?.b ?? slicState.rgba[pIdx + 2];
    // 轮廓模式的 Worker 仅返回中心点，保留最近中心近似。
    let nearest = slicState.centers[0] ?? { x: px, y: py };
    let nd = Infinity;
    for (const c of slicState.centers) {
      const d = (c.x - px) * (c.x - px) + (c.y - py) * (c.y - py);
      if (d < nd) {
        nd = d;
        nearest = c;
      }
    }
    const [l1, a1, b1] = rgbToLab(pr, pg, pb);
    const [l2, a2, b2] = rgbToLab(cr, cg, cb);
    const dc = Math.hypot(l1 - l2, a1 - a2, b1 - b2);
    const center = assigned ?? nearest;
    const ds = Math.hypot(px - center.x, py - center.y);
    const S = slicSpacing;
    const m = compactness;
    const D = Math.sqrt(dc * dc + Math.pow(ds / S, 2) * m * m);
    return {
      px,
      py,
      pixel: [pr, pg, pb] as [number, number, number],
      cluster: [cr, cg, cb] as [number, number, number],
      center,
      dc,
      ds,
      S,
      m,
      D,
    };
  }, [subAlgo, slicProbe, slicState, srcImg, compactness, slicSpacing]);

  const cannyFlowNodes = useMemo(
    () => [
      {
        id: 'gray',
        title: '灰度化',
        inputLabel: `RGB ${srcImg.width}×${srcImg.height}×3`,
        outputLabel: `I ${srcImg.width}×${srcImg.height}×1`,
        metricLabel: '去色',
      },
      {
        id: 'gauss',
        title: '高斯平滑',
        inputLabel: 'gray',
        outputLabel: `Iσ ${srcImg.width}×${srcImg.height}`,
        metricLabel: `σ=${sigma.toFixed(1)}`,
        detailLabel: `1D核 ${gaussianKernel.length} taps`,
      },
      {
        id: 'grad',
        title: 'Sobel 梯度场',
        inputLabel: 'Iσ',
        outputLabel: 'M + θ',
        metricLabel: '4方向',
      },
      {
        id: 'nms',
        title: 'NMS 脊线细化',
        inputLabel: 'M/θ',
        outputLabel: `候选脊线 ${nmsPositiveCount}`,
        metricLabel: '局部极大',
        shapeBadge: `全梯度 → ${nmsPositiveCount} 脊线`,
      },
      {
        id: 'hyst',
        title: '双阈值滞后连接',
        inputLabel: `Tlow=${lowThresh}/Thigh=${highThresh}`,
        outputLabel: `强${cannyResult.counts.strong} 弱${cannyResult.counts.weakKept}`,
        metricLabel: `抑制${cannyResult.counts.weakSuppressed}`,
        shapeBadge: `${nmsPositiveCount} → ${cannyResult.counts.strong + cannyResult.counts.weakKept}`,
        retentionPercent:
          nmsPositiveCount > 0
            ? ((cannyResult.counts.strong + cannyResult.counts.weakKept) / nmsPositiveCount) * 100
            : undefined,
        detailLabel: `保留率 ${
          nmsPositiveCount > 0
            ? (((cannyResult.counts.strong + cannyResult.counts.weakKept) / nmsPositiveCount) * 100).toFixed(1)
            : '0'
        }%`,
      },
    ],
    [srcImg, sigma, gaussianKernel, nmsPositiveCount, lowThresh, highThresh, cannyResult],
  );

  // 分配与位移视图需要像素标签，复用同一轮真实 SLIC 结果；最终轮廓沿用 Worker。
  const slicInspect = subAlgo === 'slic' && (step === 1 || step === 2);
  const slicFinal = subAlgo === 'slic' && step === 3;
  useEffect(() => {
    if (!slicInspect && !slicFinal) return;
    let cancelled = false;
    const options = { K: slicK, compactness, iterations: slicIter };
    const apply = (frame: SlicFrame) => {
      if (!cancelled) setSlicFrame({ source: srcImg, key: slicKey, frame });
    };
    const timer = slicInspect ? window.setTimeout(() => {
      const start = performance.now();
      const result = runSlicSuperpixels(srcImg.data, srcImg.width, srcImg.height, options);
      apply({ rgba: result.segmentedRgba, labels: result.labels, centers: result.centers,
        count: result.superpixelCount, ms: performance.now() - start });
    }, 45) : undefined;
    if (slicFinal) {
      runSlicInWorker({ rgba: srcImg.data, width: srcImg.width, height: srcImg.height, ...options })
        .then((result) => apply({ rgba: result.segmentedRgba, centers: result.centers,
          count: result.superpixelCount, ms: result.elapsedMs }));
    }
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [slicInspect, slicFinal, srcImg, slicK, compactness, slicIter, slicKey]);

  // 播放动画：Canny 自动步进 1→5，SLIC 自动推进迭代次数 1→10
  useEffect(() => {
    if (!isPlaying) return;
    const interval = Math.max(180, Math.round(520 / speed));
    const id = window.setInterval(() => {
      if (subAlgo === 'canny') {
        setStep((prev) => (prev + 1) % CANNY_STEPS.length);
      } else {
        setStep((previous) => previous === 0 ? 1 : previous);
        setSlicIter((prev) => (prev >= 10 ? 1 : prev + 1));
      }
    }, interval);
    return () => window.clearInterval(id);
  }, [isPlaying, subAlgo, speed]);

  // 绘制画布
  useEffect(() => {
    const c = canvasRef.current;
    if (!c) return;
    const w = srcImg.width;
    const h = srcImg.height;
    c.width = w;
    c.height = h;
    const ctx = c.getContext('2d');
    if (!ctx) return;

    if (subAlgo === 'canny') {
      const buf =
        step === 4 && showTriColor
          ? renderHysteresisDiffusion(cannyResult, effectiveHystHop, darkSlot)
          : renderCannyStepRgba(cannyResult, step, showTriColor);
      ctx.putImageData(new ImageData(new Uint8ClampedArray(buf), w, h), 0, 0);

      const px = probe.x;
      const py = probe.y;
      ctx.save();
      ctx.strokeStyle = '#22D3EE';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(px + 0.5, Math.max(0, py - 8));
      ctx.lineTo(px + 0.5, Math.min(h - 1, py + 8));
      ctx.moveTo(Math.max(0, px - 8), py + 0.5);
      ctx.lineTo(Math.min(w - 1, px + 8), py + 0.5);
      ctx.stroke();
      ctx.strokeStyle = 'rgba(34, 211, 238, 0.9)';
      ctx.strokeRect(px - 4.5, py - 4.5, 9, 9);

      // 滞后扩散：探针为弱保留边缘时绘制指向父像素的连接方向
      if (step === 4 && probe.edgeClass === 1 && probe.edgeParentXY) {
        ctx.save();
        ctx.strokeStyle = 'rgba(251, 191, 36, 0.95)';
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(px + 0.5, py + 0.5);
        ctx.lineTo(probe.edgeParentXY[0] + 0.5, probe.edgeParentXY[1] + 0.5);
        ctx.stroke();
        ctx.restore();
      }

      if (step === 3) {
        const positions = getCannyNmsNeighborPositions(w, h, px, py, probe.dirBucket);
        ctx.fillStyle = '#F59E0B';
        for (const [nx, ny] of positions) {
          ctx.beginPath();
          ctx.arc(nx + 0.5, ny + 0.5, 3.1, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      ctx.restore();
    } else {
      ctx.putImageData(srcImg, 0, 0);
      if (step === 0) {
        ctx.strokeStyle = 'rgba(6, 182, 212, 0.72)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        for (let x = slicSpacing; x < w; x += slicSpacing) {
          ctx.moveTo(x, 0);
          ctx.lineTo(x, h);
        }
        for (let y = slicSpacing; y < h; y += slicSpacing) {
          ctx.moveTo(0, y);
          ctx.lineTo(w, y);
        }
        ctx.stroke();
        ctx.fillStyle = '#F59E0B';
        for (const seed of slicSeeds) {
          ctx.beginPath();
          ctx.arc(seed.x, seed.y, 2, 0, Math.PI * 2);
          ctx.fill();
        }
      } else if (step === 1 && slicState.labels && slicState.centers.length > 0) {
        const probeX = Math.max(0, Math.min(w - 1, slicProbe?.x ?? Math.floor(w / 2)));
        const probeY = Math.max(0, Math.min(h - 1, slicProbe?.y ?? Math.floor(h / 2)));
        const label = slicState.labels[probeY * w + probeX];
        const center = slicState.centers[label] ?? slicDecomp?.center ?? slicState.centers[0];
        const focusLabel = label >= 0 ? label : Math.max(0, slicState.centers.indexOf(center));
        const pixels = new Uint8ClampedArray(srcImg.data);
        for (let i = 0; i < slicState.labels.length; i++) {
          const offset = i * 4;
          const active = slicState.labels[i] === focusLabel;
          pixels[offset] = pixels[offset] * (active ? 0.53 : 0.58);
          pixels[offset + 1] = pixels[offset + 1] * (active ? 0.53 : 0.58) + (active ? 86 : 0);
          pixels[offset + 2] = pixels[offset + 2] * (active ? 0.53 : 0.58) + (active ? 100 : 0);
        }
        ctx.putImageData(new ImageData(pixels, w, h), 0, 0);
        ctx.strokeStyle = '#FBBF24';
        ctx.lineWidth = 1.5;
        ctx.strokeRect(center.x - slicSpacing, center.y - slicSpacing, slicSpacing * 2, slicSpacing * 2);
        ctx.fillStyle = '#FBBF24';
        ctx.beginPath();
        ctx.arc(center.x, center.y, 3, 0, Math.PI * 2);
        ctx.fill();
      } else if (step === 2 && slicState.rgba && slicDisplacement) {
        ctx.putImageData(new ImageData(new Uint8ClampedArray(slicState.rgba), w, h), 0, 0);
        ctx.fillStyle = darkSlot ? 'rgba(15,23,42,0.67)' : 'rgba(255,255,255,0.72)';
        ctx.fillRect(0, 0, w, h);
        for (const { seed, center, distance } of slicDisplacement.vectors) {
          ctx.strokeStyle = darkSlot ? '#CBD5E1' : '#64748B';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.arc(seed.x, seed.y, 2.4, 0, Math.PI * 2);
          ctx.stroke();
          ctx.strokeStyle = darkSlot ? '#22D3EE' : '#0891B2';
          ctx.beginPath();
          ctx.moveTo(seed.x, seed.y);
          ctx.lineTo(center.x, center.y);
          if (distance > 6) {
            const angle = Math.atan2(center.y - seed.y, center.x - seed.x);
            ctx.lineTo(center.x - 4 * Math.cos(angle - 0.45), center.y - 4 * Math.sin(angle - 0.45));
            ctx.moveTo(center.x, center.y);
            ctx.lineTo(center.x - 4 * Math.cos(angle + 0.45), center.y - 4 * Math.sin(angle + 0.45));
          }
          ctx.stroke();
          ctx.fillStyle = darkSlot ? '#22D3EE' : '#0891B2';
          ctx.beginPath();
          ctx.arc(center.x, center.y, 2, 0, Math.PI * 2);
          ctx.fill();
        }
      } else if (step === 3 && slicState.rgba) {
        ctx.putImageData(new ImageData(new Uint8ClampedArray(slicState.rgba), w, h), 0, 0);
      }

      if (step === 3 && showCenters) {
        ctx.fillStyle = '#F59E0B';
        for (const pt of slicState.centers) {
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, 2.2, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      // 点击超像素：黄色取样环 + 指向所属簇心的青色连线（5D 距离分解可视化）
      if ((step === 1 || step === 3) && slicProbe && slicState.rgba) {
        ctx.save();
        ctx.strokeStyle = '#FDE047';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(slicProbe.x + 0.5, slicProbe.y + 0.5, 6, 0, Math.PI * 2);
        ctx.stroke();
        if (slicDecomp) {
          ctx.setLineDash([3, 2]);
          ctx.strokeStyle = '#22D3EE';
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.moveTo(slicProbe.x + 0.5, slicProbe.y + 0.5);
          ctx.lineTo(slicDecomp.center.x + 0.5, slicDecomp.center.y + 0.5);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.fillStyle = '#22D3EE';
          ctx.beginPath();
          ctx.arc(slicDecomp.center.x + 0.5, slicDecomp.center.y + 0.5, 3, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();
      }
    }
  }, [
    subAlgo,
    step,
    srcImg,
    cannyResult,
    showTriColor,
    slicSpacing,
    slicSeeds,
    slicDisplacement,
    slicState,
    showCenters,
    probe,
    darkSlot,
    effectiveHystHop,
    slicProbe,
    slicDecomp,
  ]);

  const handleCanvasProbe = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const c = canvasRef.current;
    if (!c) return;
    const rect = c.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const x = Math.max(0, Math.min(c.width - 1, Math.floor(((e.clientX - rect.left) / rect.width) * c.width)));
    const y = Math.max(0, Math.min(c.height - 1, Math.floor(((e.clientY - rect.top) / rect.height) * c.height)));
    if (subAlgo === 'canny') {
      setProbePos((prev) => (prev.x === x && prev.y === y ? prev : { x, y }));
    } else if (step === 1 || step === 3) {
      setSlicProbe((prev) => (prev && prev.x === x && prev.y === y ? prev : { x, y }));
    }
  };

  // Canny 前后步骤 ImageData 生成器（safeStep 之后调用）
  const cannyStepImageData = (s: number): ImageData => {
    const w = srcImg.width;
    const h = srcImg.height;
    const buf =
      s === 4 && showTriColor
        ? renderHysteresisDiffusion(cannyResult, maxHopTotal, darkSlot)
        : renderCannyStepRgba(cannyResult, s, showTriColor);
    return new ImageData(new Uint8ClampedArray(buf), w, h);
  };

  // Canny 5 步真实缩略图
  const cannyThumbs = useMemo(() => {
    const w = srcImg.width;
    const h = srcImg.height;
    const make = (s: number) =>
      rgbaToThumbDataUrl(renderCannyStepRgba(cannyResult, s, true), w, h, 96);
    return [make(0), make(1), make(2), make(3), make(4)];
  }, [cannyResult, srcImg]);

  const activeSteps = subAlgo === 'canny' ? CANNY_STEPS : SLIC_STEPS;
  const safeStep = Math.min(step, activeSteps.length - 1);
  const activeStepObj = activeSteps[safeStep];
  const showHysteresisCaption = !focusedMode || safeStep === 4;
  const handleStepChange = (index: number) => {
    setStep(index);
    if (subAlgo === 'canny' && index !== 4) {
      setHystHop(null);
      setHystPlaying(false);
    }
  };

  // 左右对比：上一步 vs 本步（仅 Canny 且非首步）
  const cannyBeforeImage = useMemo(
    () => (subAlgo === 'canny' && safeStep > 0 ? cannyStepImageData(safeStep - 1) : null),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [subAlgo, safeStep, cannyResult, showTriColor, darkSlot, maxHopTotal],
  );
  const cannyAfterImage = useMemo(
    () => (subAlgo === 'canny' ? cannyStepImageData(safeStep) : null),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [subAlgo, safeStep, cannyResult, showTriColor, darkSlot, maxHopTotal],
  );

  // NMS 步骤 5×5 放大镜叠加：标出 p⁺ / p⁻ 被比较邻居
  const nmsNeighborKeys = useMemo(() => {
    const set = new Set<string>();
    for (const [nx, ny] of getCannyNmsNeighborPositions(
      srcImg.width,
      srcImg.height,
      probe.x,
      probe.y,
      probe.dirBucket,
    )) {
      set.add(`${nx},${ny}`);
    }
    return set;
  }, [srcImg, probe.x, probe.y, probe.dirBucket]);

  // 放大镜叠加：读梯度幅值 M（NMS 后非极大值位置已被置 0，读 nms 会看不到比较过程）
  const loupeOverlay = (_dx: number, _dy: number, x: number, y: number) => {
    const inBounds = x >= 0 && y >= 0 && x < srcImg.width && y < srcImg.height;
    if (!inBounds) return { text: '·' };
    const isCenter = x === probe.x && y === probe.y;
    const isNeighbor = nmsNeighborKeys.has(`${x},${y}`);
    const magVal = Math.round(cannyResult.gradMag[y * srcImg.width + x]);
    return {
      text: String(magVal),
      highlight: isCenter,
      borderColor: isCenter
        ? 'rgba(79, 70, 229, 0.85)'
        : isNeighbor
          ? 'rgba(245, 158, 11, 0.9)'
          : undefined,
    };
  };

  // 过程具象化：各关键步骤真实数值实时代入块
  let liveSubBlock: LiveSubstitutionBlock | undefined;
  if (subAlgo === 'canny' && safeStep === 4) {
    liveSubBlock = {
      label: `滞后扩散 hop = ${effectiveHystHop}/${maxHopTotal}`,
      expression: `Keep weak(p)  ⟺  ∃ 8-邻域路径至 M(q)≥T_high 且 edgeHop(p) ≤ ${effectiveHystHop}`,
      result: `已点亮连通弱边 ${litWeakCount}/${cannyResult.counts.weakKept} · 强种子 ${cannyResult.counts.strong} · 孤立抑制 ${cannyResult.counts.weakSuppressed}`,
      verdict:
        probe.edgeClass === 1
          ? `探针弱边 hop=${probe.edgeHop}：${probe.edgeHop <= effectiveHystHop ? '已连通点亮' : '尚未扩散到·暂灰'}`
          : probe.edgeClass === 2
            ? '探针为强边缘种子 (hop 0，最先点亮)'
            : probe.edgeClass === 3
              ? '探针孤立弱边：无路径连强边，最终灰化熄灭'
              : '探针非边缘背景',
      verdictTone: probe.edgeClass === 2 ? 'success' : probe.edgeClass === 1 ? 'neutral' : 'danger',
    };
  } else if (subAlgo === 'slic' && safeStep === 2) {
    if (slicDisplacement) {
      liveSubBlock = {
        label: `第 ${slicIter} 轮 · 质心重算`,
        expression: `Δ̄ = Σₖ ‖cₖ − gₖ‖₂ ÷ ${slicDisplacement.vectors.length}`,
        result: `${slicDisplacement.average.toFixed(2)} px · 最大位移 #${slicDisplacement.farthest + 1}`,
      };
    }
  } else if (subAlgo === 'slic' && slicDecomp && (safeStep === 1 || safeStep === 3)) {
    liveSubBlock = {
      label: `超像素 5D 距离分解 · 像素 (${slicDecomp.px}, ${slicDecomp.py})`,
      expression: `d_c=‖Lab(p)−Lab(μ)‖=${slicDecomp.dc.toFixed(1)} , d_s=‖p−c‖=${slicDecomp.ds.toFixed(1)}`,
      result: `D = √(d_c² + (d_s/${slicDecomp.S})²·${slicDecomp.m}²) = ${slicDecomp.D.toFixed(2)}`,
      verdict: `所属簇心 (${slicDecomp.center.x.toFixed(0)}, ${slicDecomp.center.y.toFixed(0)}) · 步长 S=${slicDecomp.S} · M=${slicDecomp.m}`,
      verdictTone: 'neutral',
    };
  } else if (subAlgo === 'canny') {
    liveSubBlock = {
      label: `像素 (${probe.x}, ${probe.y}) 全链路实时读数`,
      expression: `Gray=${probe.gray} → Iσ=${probe.smoothed} → M=${probe.magnitude.toFixed(1)} → NMS=${probe.nms.toFixed(1)}`,
      result: `T_low=${lowThresh} , T_high=${highThresh} → edgeClass=${probe.edgeClass}`,
      verdict:
        probe.nms >= highThresh
          ? '强边缘（≥ T_high）'
          : probe.nms >= lowThresh
            ? '弱边缘候选（T_low ≤ NMS < T_high）'
            : '非边缘（< T_low 或未过 NMS）',
      verdictTone:
        probe.nms >= highThresh ? 'success' : probe.nms >= lowThresh ? 'neutral' : 'danger',
    };
  } else if (subAlgo === 'slic' && safeStep === 0) {
    liveSubBlock = {
      label: 'SLIC 均匀网格初始化',
      expression: `S = round(√(${srcImg.width} × ${srcImg.height} ÷ ${slicK}))，最小步长为 4`,
      result: `S=${slicSpacing} px · ${slicSeeds.length} 个初始网格点`,
    };
  } else if (subAlgo === 'slic') {
    liveSubBlock = {
      label: 'SLIC 联合距离（点击超像素查看逐点分解）',
      expression: 'D = √( d_color² + (M / S)² · d_xy² )',
      result: `K=${slicSeeds.length} · 步长 S=${slicSpacing} · M=${compactness}`,
      verdict: '点击任意超像素展开 Lab 色彩 / 空间距离分解',
      verdictTone: 'neutral',
    };
  }

  return (
    <AlgorithmWorkbench
      title={
        focusedMode === 'slic'
          ? 'SLIC 超像素贴合迭代'
          : focusedMode === 'canny'
            ? 'Canny 5 步边缘检测解剖'
            : 'Canny 5 步边缘解剖 & SLIC 超像素迭代'
      }
      subtitle={
        focusedMode === 'slic'
          ? '调节紧密度与超像素数量，逐轮观察像素分配、质心更新与轮廓贴合。'
          : focusedMode === 'canny'
            ? '从灰度与高斯平滑开始，沿梯度方向细化边缘，再用双阈值追踪连通的弱边缘。'
            : '对比边界梯度细化滞后追踪（Canny）与局部颜色-空间紧凑聚类超像素分割（SLIC）'
      }
      engine="L1"
      steps={activeSteps}
      currentStep={safeStep}
      onStepChange={handleStepChange}
      flowchartSlot={
        <AlgorithmFlowchartPanel
          spec={subAlgo === 'canny' ? CANNY_FLOWCHART : SLIC_FLOWCHART}
          currentStep={safeStep}
          onStepChange={handleStepChange}
          liveMetrics={subAlgo === 'canny'
            ? { gauss: `σ=${sigma.toFixed(1)}`, cls: `${lowThresh}/${highThresh}` }
            : { seed: `K=${slicK}`, dist: `M=${compactness}`, iter: `${slicIter}轮` }}
        />
      }
      isPlaying={isPlaying}
      onTogglePlay={() => setIsPlaying((p) => !p)}
      speed={speed}
      onSpeedChange={setSpeed}
      enableMacroTour
      onReset={() => {
        setIsPlaying(false);
        setSigma(1.2);
        setLowThresh(26);
        setHighThresh(68);
        setSlicK(80);
        setCompactness(22);
        setSlicIter(6);
        setStageMode('single');
      }}
      toolbarExtra={
        <div className="flex flex-wrap items-center gap-2">
          {!focusedMode && (
            <div
              className="flex rounded-full border p-0.5 text-xs font-semibold"
              style={{ background: 'var(--bg-surface-alt)', borderColor: 'var(--border-subtle)' }}
            >
              <button
                type="button"
                aria-pressed={subAlgo === 'canny'}
                onClick={() => {
                  setSubAlgo('canny');
                  setStep(4);
                }}
                className="cursor-pointer rounded-full px-3 py-1 transition-all"
                style={
                  subAlgo === 'canny'
                    ? { background: 'var(--accent-primary)', color: '#fff' }
                    : { color: 'var(--text-secondary)' }
                }
              >
                Canny 5 步解剖
              </button>
              <button
                type="button"
                aria-pressed={subAlgo === 'slic'}
                onClick={() => {
                  setSubAlgo('slic');
                  setStep(1);
                }}
                className="cursor-pointer rounded-full px-3 py-1 transition-all"
                style={
                  subAlgo === 'slic'
                    ? { background: 'var(--accent-primary)', color: '#fff' }
                    : { color: 'var(--text-secondary)' }
                }
              >
                SLIC 超像素迭代
              </button>
            </div>
          )}

          <SamplePicker
            samples={SAMPLES}
            selectedId={selectedSample}
            onSelect={(item) => setSelectedSample(item.id)}
            onUploadDataUrl={(url) => {
              setSelectedSample('custom');
              loadImageAsImageData(url, 340).then(setSrcImg);
            }}
          />
        </div>
      }
      stageSlot={
        <CompareStage
          beforeImageData={subAlgo === 'canny' ? cannyBeforeImage : null}
          afterImageData={subAlgo === 'canny' ? cannyAfterImage : null}
          beforeLabel={`上一步 · ${CANNY_STEPS[Math.max(0, safeStep - 1)]?.title ?? ''}`}
          afterLabel={`本步 · ${activeStepObj.title}`}
          mode={subAlgo === 'canny' ? stageMode : 'single'}
          onModeChange={setStageMode}
          overlayAlpha={overlayAlpha}
          onOverlayAlphaChange={setOverlayAlpha}
          singleSlot={
            <CanvasViewport
              width={srcImg.width}
              height={srcImg.height}
              darkSlot={darkSlot}
              onDarkSlotChange={setDarkSlot}
              captionLeft={
                subAlgo === 'canny'
                  ? showHysteresisCaption
                    ? '三色滞后视图：荧光绿=强边缘 · 琥珀橙=连通保留的弱边缘 · 玫红=孤立被抑制的弱边缘'
                    : undefined
                  : [
                      '原图上的青色网格间隔为 S，琥珀点标出初始网格种子',
                      '青色区域为当前簇的像素归属，琥珀框为该种子的 2S×2S 搜索窗口',
                      '浅灰空心圆为网格起点，青色实心点为当前质心，连线表示位移',
                      '青色线条为超像素边界，琥珀点为迭代后的质心',
                    ][safeStep]
              }
              captionRight={
                subAlgo === 'canny'
                  ? showHysteresisCaption
                    ? `强:${cannyResult.counts.strong} · 弱保留:${cannyResult.counts.weakKept} · 抑制:${cannyResult.counts.weakSuppressed}`
                    : `${srcImg.width} × ${srcImg.height}`
                  : safeStep === 0
                    ? `${slicSeeds.length} 个网格种子 · S=${slicSpacing}`
                    : slicState.rgba
                      ? `${slicState.count} 超像素 · Iter ${slicIter} · ${slicState.ms.toFixed(1)} ms`
                      : '正在计算超像素…'
              }
            >
              <div className="flex flex-wrap items-start justify-center gap-3">
                <canvas
                  ref={canvasRef}
                  aria-label={subAlgo === 'slic' ? activeStepObj.title : undefined}
                  onMouseMove={subAlgo === 'canny' ? handleCanvasProbe : undefined}
                  onClick={handleCanvasProbe}
                  className="max-h-[340px] max-w-full cursor-crosshair rounded-lg shadow-md"
                />
                {/* 独立侧槽像素放大镜：显示梯度幅值 M 与 p⁺/p⁻ 比较邻居，不遮挡主图与右下角探针 */}
                {subAlgo === 'canny' && (safeStep === 2 || safeStep === 3) && (
                  <div className="hidden sm:block">
                    <PixelLoupe
                      imageData={cannyAfterImage ?? srcImg}
                      centerX={probe.x}
                      centerY={probe.y}
                      gridSize={5}
                      cellOverlay={loupeOverlay}
                      vectorAngleRad={(probe.angleDeg * Math.PI) / 180}
                      size={136}
                    />
                  </div>
                )}
              </div>
            </CanvasViewport>
          }
        />
      }
      controlsSlot={
        <>
          {subAlgo === 'canny' ? (
            <div className="spectral-panel space-y-3 p-3.5 text-xs">
              <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                Canny 高斯尺度与双阈值参数
              </div>

              <div>
                <div className="mb-1 flex justify-between">
                  <span>高斯平滑标准差 σ</span>
                  <span className="mono font-bold" style={{ color: 'var(--accent-primary)' }}>
                    {sigma.toFixed(1)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0.5}
                  max={3.5}
                  step={0.1}
                  value={sigma}
                  onChange={(e) => setSigma(Number(e.target.value))}
                />
              </div>

              <div>
                <div className="mb-1 flex justify-between">
                  <span>低阈值 T_low（弱边缘下界）</span>
                  <span className="mono font-bold" style={{ color: 'var(--sem-anchor)' }}>
                    {lowThresh}
                  </span>
                </div>
                <input
                  type="range"
                  min={8}
                  max={120}
                  value={lowThresh}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    setLowThresh(v);
                    if (v >= highThresh) setHighThresh(v + 10);
                  }}
                />
              </div>

              <div>
                <div className="mb-1 flex justify-between">
                  <span>高阈值 T_high（强边缘种子下界）</span>
                  <span className="mono font-bold" style={{ color: 'var(--sem-inlier)' }}>
                    {highThresh}
                  </span>
                </div>
                <input
                  type="range"
                  min={20}
                  max={180}
                  value={highThresh}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    setHighThresh(Math.max(v, lowThresh + 4));
                  }}
                />
              </div>

              <label className="flex cursor-pointer items-center gap-2 pt-1">
                <input
                  type="checkbox"
                  checked={showTriColor}
                  onChange={(e) => setShowTriColor(e.target.checked)}
                />
                <span>开启「强 / 弱保留 / 孤立抑制」三色解剖着色</span>
              </label>
            </div>
          ) : (
            <div className="spectral-panel space-y-3 p-3.5 text-xs">
              <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                SLIC 超像素参数控制
              </div>

              <div>
                <div className="mb-1 flex justify-between">
                  <span>目标超像素数 K</span>
                  <span className="mono font-bold" style={{ color: 'var(--accent-primary)' }}>
                    K = {slicK} (实际 {slicSeeds.length})
                  </span>
                </div>
                <input
                  type="range"
                  min={16}
                  max={220}
                  step={8}
                  value={slicK}
                  onChange={(e) => setSlicK(Number(e.target.value))}
                />
              </div>

              <div>
                <div className="mb-1 flex justify-between">
                  <span>紧密度权重 M（空间规整 vs 贴边）</span>
                  <span className="mono font-bold" style={{ color: 'var(--accent-secondary)' }}>
                    M = {compactness}
                  </span>
                </div>
                <input
                  type="range"
                  min={5}
                  max={60}
                  step={1}
                  value={compactness}
                  onChange={(e) => setCompactness(Number(e.target.value))}
                />
              </div>

              <div>
                <div className="mb-1 flex justify-between">
                  <span>聚类迭代轮数 Iteration</span>
                  <span className="mono font-bold">第 {slicIter} 轮</span>
                </div>
                <input
                  type="range"
                  min={1}
                  max={10}
                  step={1}
                  value={slicIter}
                  onChange={(e) => setSlicIter(Number(e.target.value))}
                />
              </div>

              {safeStep === 2 && (
                <div className="space-y-2 rounded-lg border p-2.5" style={{ borderColor: 'var(--border-subtle)' }}>
                  <div className="font-bold" style={{ color: 'var(--text-primary)' }}>质心位移分布</div>
                  {slicDisplacement && slicDisplacement.vectors.length > 0 ? (
                    <>
                      <div className="mono flex flex-wrap justify-between gap-x-2">
                        <span>{slicDisplacement.vectors.length} 个种子</span>
                        <span>平均位移 Δ̄ = {slicDisplacement.average.toFixed(2)} px</span>
                      </div>
                      <div className="mono">
                        最大位移 #{slicDisplacement.farthest + 1} · {slicDisplacement.vectors[slicDisplacement.farthest].distance.toFixed(2)} px
                      </div>
                      <div className="flex h-2 overflow-hidden rounded-full" aria-label="位移分布">
                        {displacementBands.map(({ label, color, count }) => (
                          <div key={label} title={`${label} · ${count} 个`}
                            style={{ background: color, width: `${count * 100 / slicDisplacement.vectors.length}%` }} />
                        ))}
                      </div>
                      <div className="mono grid grid-cols-2 gap-1 sm:grid-cols-4">
                        {displacementBands.map(({ label, color, count }) => (
                          <span key={label}><span className="mr-1 inline-block h-2 w-2 rounded-sm" style={{ background: color }} />{label} · {count}</span>
                        ))}
                      </div>
                    </>
                  ) : <div style={{ color: 'var(--text-muted)' }}>正在计算第 {slicIter} 轮的质心…</div>}
                </div>
              )}
              {safeStep === 3 && (
                <label className="flex cursor-pointer items-center gap-2 pt-1">
                  <input type="checkbox" checked={showCenters} onChange={(e) => setShowCenters(e.target.checked)} />
                  <span>叠加绘制超像素种子中心点</span>
                </label>
              )}
            </div>
          )}

          {subAlgo === 'canny' && safeStep === 4 && maxHopTotal > 0 && (
            <div className="spectral-panel p-3.5 text-xs">
              <SubStepScrubber
                title="滞后连接逐圈扩散推演（BFS 跳数）"
                unitLabel="跳"
                current={effectiveHystHop}
                total={maxHopTotal + 1}
                onChange={(i) => setHystHop(i)}
                isPlaying={hystPlaying}
                onTogglePlay={() => setHystPlaying((p) => !p)}
                onReset={() => {
                  setHystPlaying(false);
                  setHystHop(0);
                }}
                autoPlayIntervalMs={450}
                stepSummary={`hop=${effectiveHystHop}/${maxHopTotal} · 荧光绿=强种子(hop 0) · 琥珀=已扩散连通弱边 · 灰=未连通或孤立抑制`}
              />
            </div>
          )}

          {/* 一键实验预设：Canny / SLIC 各三档 */}
          {subAlgo === 'canny' ? (
            <ScenarioPresetBar
              presets={[
                {
                  id: 'canny-standard',
                  label: '标准均衡',
                  badge: 'σ1.2 · 26/68',
                  observation:
                    '已载入均衡参数（σ=1.2，26/68）：边缘完整、噪点受控，适合作为基线观察',
                  onApply: () => {
                    setSigma(1.2);
                    setLowThresh(26);
                    setHighThresh(68);
                  },
                },
                {
                  id: 'canny-noisy',
                  label: '低阈值噪点爆发',
                  badge: 'σ0.8 · 10/25',
                  observation:
                    '已切至低阈值模式（σ=0.8，10/25）：观察到背景孤立弱边缘显著增加，噪点开始连通成伪轮廓',
                  onApply: () => {
                    setSigma(0.8);
                    setLowThresh(10);
                    setHighThresh(25);
                  },
                },
                {
                  id: 'canny-blur',
                  label: '强模糊边缘偏移',
                  badge: 'σ2.6 · 30/75',
                  observation:
                    '已切至强模糊模式（σ=2.6，30/75）：观察到边缘变粗并轻微内移，细节被过度抹平',
                  onApply: () => {
                    setSigma(2.6);
                    setLowThresh(30);
                    setHighThresh(75);
                  },
                },
              ]}
            />
          ) : (
            <ScenarioPresetBar
              presets={[
                {
                  id: 'slic-tight',
                  label: '紧凑轮廓贴合',
                  badge: 'K100 · M10',
                  observation: '已载入紧凑贴合参数：超像素边界更紧贴物体轮廓，形状更不规则',
                  onApply: () => {
                    setSlicK(100);
                    setCompactness(10);
                  },
                },
                {
                  id: 'slic-balanced',
                  label: '均衡超像素',
                  badge: 'K80 · M22',
                  observation: '已载入均衡参数：边界贴合与网格规整达到平衡，适合一般分割观察',
                  onApply: () => {
                    setSlicK(80);
                    setCompactness(22);
                  },
                },
                {
                  id: 'slic-grid',
                  label: '规整网格偏好',
                  badge: 'K60 · M40',
                  observation: '已切至规整网格偏好：超像素趋于正方形，物体轮廓贴合度下降',
                  onApply: () => {
                    setSlicK(60);
                    setCompactness(40);
                  },
                },
              ]}
            />
          )}
        </>
      }
      analysisSlot={
          subAlgo === 'canny' ? (
            <div className="spectral-panel space-y-3 p-3.5 text-xs">
              <div className="flex items-center justify-between gap-2">
                <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                  像素级过程追踪 · XY({probe.x}, {probe.y})
                </div>
                <div className="flex gap-1">
                  <button
                    type="button"
                    onClick={() => setProbePos(strongestEdgeProbe)}
                    className="mono cursor-pointer rounded-full border px-2 py-0.5 text-[10px] font-bold"
                    style={{ borderColor: 'var(--border-subtle)', color: 'var(--accent-primary)' }}
                  >
                    最强边缘
                  </button>
                  {[1, 3].map((cls) => (
                    <button
                      key={cls}
                      type="button"
                      onClick={() => {
                        const idx = cannyResult.edgeClass.findIndex((v) => v === cls);
                        if (idx >= 0) setProbePos({ x: idx % cannyResult.width, y: Math.floor(idx / cannyResult.width) });
                      }}
                      className="mono cursor-pointer rounded-full border px-2 py-0.5 text-[10px] font-bold"
                      style={{ borderColor: 'var(--border-subtle)', color: cls === 1 ? 'var(--sem-anchor)' : 'var(--sem-outlier)' }}
                    >
                      {cls === 1 ? '弱保留' : '孤立弱边'}
                    </button>
                  ))}
                </div>
              </div>

              <div className="grid grid-cols-4 gap-1.5 text-center">
                {[
                  ['Gray', probe.gray],
                  ['Iσ', probe.smoothed],
                  ['M', probe.magnitude.toFixed(1)],
                  ['NMS', probe.nms.toFixed(1)],
                ].map(([label, value]) => (
                  <div key={label} className="rounded-lg border px-1.5 py-1" style={{ borderColor: 'var(--border-subtle)' }}>
                    <div className="text-[9.5px]" style={{ color: 'var(--text-muted)' }}>{label}</div>
                    <div className="mono text-[11px] font-bold">{value}</div>
                  </div>
                ))}
              </div>

              {safeStep === 0 && (
                <div className="rounded-lg p-2 leading-relaxed" style={{ background: 'var(--bg-surface-alt)' }}>
                  <div className="mono font-semibold" style={{ color: 'var(--accent-primary)' }}>
                    I = 0.299×{probe.r} + 0.587×{probe.g} + 0.114×{probe.b}
                  </div>
                  <div className="mono">
                    = {(0.299 * probe.r + 0.587 * probe.g + 0.114 * probe.b).toFixed(1)} → 四舍五入 {probe.gray}
                  </div>
                </div>
              )}

              {safeStep === 1 && (
                <div className="space-y-1.5">
                  <div className="flex justify-between">
                    <span>可分离高斯核</span>
                    <span className="mono font-bold">{gaussianKernel.length} taps · 峰值 {Math.max(...gaussianKernel).toFixed(3)}</span>
                  </div>
                  <div className="flex h-2 overflow-hidden rounded-full" style={{ background: 'var(--border-subtle)' }}>
                    {Array.from(gaussianKernel).map((wgt, i) => (
                      <div key={i} style={{ width: `${wgt * 100}%`, background: i === (gaussianKernel.length - 1) / 2 ? 'var(--accent-primary)' : 'var(--accent-secondary)' }} />
                    ))}
                  </div>
                  <div style={{ color: 'var(--text-muted)' }}>
                    当前像素平滑后 Iσ({probe.x},{probe.y}) = {probe.smoothed}，先水平卷积再垂直卷积。
                  </div>
                </div>
              )}

              {safeStep === 2 && (
                <div className="space-y-1.5">
                  <div className="mono grid grid-cols-2 gap-1.5">
                    <div className="rounded border p-1.5" style={{ borderColor: 'var(--border-subtle)' }}>Gx = {probe.gx.toFixed(0)}</div>
                    <div className="rounded border p-1.5" style={{ borderColor: 'var(--border-subtle)' }}>Gy = {probe.gy.toFixed(0)}</div>
                  </div>
                  <div className="mono rounded-lg p-2" style={{ background: 'var(--bg-surface-alt)' }}>
                    M = √({probe.gx.toFixed(0)}² + {probe.gy.toFixed(0)}²)×0.35 = {probe.magnitude.toFixed(1)}
                    <br />θ = {probe.angleDeg.toFixed(1)}° → 量化方向 {probe.dirLabel}
                  </div>
                </div>
              )}

              {safeStep === 3 && (
                <div className="space-y-1.5">
                  {probe.nmsNeighbors.map((nb, i) => (
                    <div key={`${nb.x}-${nb.y}`} className="mono flex justify-between rounded border px-2 py-1" style={{ borderColor: 'var(--border-subtle)' }}>
                      <span>邻点{i + 1} ({nb.x},{nb.y})</span>
                      <span>M={nb.magnitude.toFixed(1)}</span>
                    </div>
                  ))}
                  <div
                    className="rounded-lg p-2 font-semibold"
                    style={{
                      background: probe.isLocalMax ? 'rgba(5,150,105,0.10)' : 'rgba(225,29,72,0.08)',
                      color: probe.isLocalMax ? 'var(--sem-inlier)' : 'var(--sem-outlier)',
                    }}
                  >
                    中心 M={probe.magnitude.toFixed(1)}：{probe.isLocalMax ? '沿梯度方向为局部最大 → 保留为脊线' : '不是局部最大/边界像素 → NMS 抑制为 0'}
                  </div>
                </div>
              )}

              {safeStep === 4 && (
                <div className="space-y-1.5">
                  <div className="mono rounded-lg p-2" style={{ background: 'var(--bg-surface-alt)' }}>
                    NMS={probe.nms.toFixed(1)} · Tlow={lowThresh} · Thigh={highThresh}
                  </div>
                  {probe.edgeClass === 2 && (
                    <div className="rounded-lg p-2 font-semibold" style={{ background: 'rgba(5,150,105,0.10)', color: 'var(--sem-inlier)' }}>
                      NMS ≥ Thigh → 强边缘种子，BFS 从这里有脉络地向外连接弱边缘
                    </div>
                  )}
                  {probe.edgeClass === 1 && (
                    <div className="rounded-lg p-2 font-semibold" style={{ background: 'rgba(245,158,11,0.12)', color: 'var(--sem-anchor)' }}>
                      弱边缘被保留：由 ({probe.edgeParentXY?.[0] ?? '-'}, {probe.edgeParentXY?.[1] ?? '-'}) 激活，距强边缘约 {probe.edgeHop} 跳
                    </div>
                  )}
                  {probe.edgeClass === 3 && (
                    <div className="rounded-lg p-2 font-semibold" style={{ background: 'rgba(225,29,72,0.08)', color: 'var(--sem-outlier)' }}>
                      虽然 Tlow ≤ NMS &lt; Thigh，但 8 邻域无法连接到强边缘 → 孤立弱边缘被抑制
                    </div>
                  )}
                  {probe.edgeClass === 0 && (
                    <div className="rounded-lg p-2" style={{ background: 'var(--bg-surface-alt)', color: 'var(--text-muted)' }}>
                      低于阈值或未通过 NMS → 非边缘背景
                    </div>
                  )}
                </div>
              )}
            </div>
          ) : undefined
      }
      formulaSlot={
        <FormulaCodeCard
          title={activeStepObj.formulaTitle ?? activeStepObj.title}
          description={activeStepObj.summary}
          formula={activeStepObj.formulaLatex ?? ''}
          pseudoCode={activeStepObj.pseudoCode}
          highlightLines={activeStepObj.highlightLines}
          liveSubstitution={liveSubBlock}
        />
      }
      insightSlot={
        <div className="spectral-panel space-y-2.5 p-3.5 text-xs leading-relaxed">
          <div className="font-bold" style={{ color: 'var(--text-primary)' }}>
            {subAlgo === 'canny' ? 'Canny 双阈值滞后连接原理' : 'SLIC 紧密度权衡原理'}
          </div>
          {subAlgo === 'canny' ? (
            <>
              <div style={{ color: 'var(--text-secondary)' }}>
                高阈值 <span style={{ color: 'var(--sem-inlier)', fontWeight: 700 }}>T_high</span>
                提取可靠强边缘作为种子；低阈值 <span style={{ color: 'var(--sem-anchor)', fontWeight: 700 }}>T_low</span>
                放行的弱边缘，只有能沿 8 邻域连通到强种子时才被保留。
              </div>
              <div style={{ color: 'var(--text-secondary)' }}>
                孤立弱边缘（红）因无路径连接强边而被抑制，这就是「滞后」的噪声抑制来源。
              </div>
            </>
          ) : (
            <>
              <div style={{ color: 'var(--text-secondary)' }}>
                紧密度 <span style={{ color: 'var(--accent-secondary)', fontWeight: 700 }}>M</span>
                越大，空间距离权重越高，超像素越接近规整正方形；M 越小，颜色距离主导，超像素越贴合复杂边缘。
              </div>
              <div style={{ color: 'var(--text-secondary)' }}>
                目标超像素数 K 决定网格步长 S=√(N/K)，K 越大碎片越细。
              </div>
            </>
          )}
          <div
            className="mono rounded-md px-2 py-1.5 text-[11px]"
            style={{ background: 'var(--bg-surface-alt)', color: 'var(--text-muted)' }}
          >
            {subAlgo === 'canny'
              ? `强边 ${cannyResult.counts.strong} · 弱保留 ${cannyResult.counts.weakKept} · 抑制 ${cannyResult.counts.weakSuppressed}`
              : `${slicSeeds.length} 超像素 · 紧密度 M=${compactness} · ${slicState.ms.toFixed(1)} ms`}
          </div>
        </div>
      }
      stageFooterSlot={
        subAlgo === 'canny' ? (
          <ProcessFlowStrip
            title="Canny 5 步分镜胶片带（真实缩略图）"
            compact
            nodes={cannyFlowNodes.map((n, i) => ({ ...n, thumbnailUrl: cannyThumbs[i] }))}
            currentStep={safeStep}
            onStepSelect={focusedMode ? handleStepChange : setStep}
          />
        ) : (
          <ProcessFlowStrip
            title="SLIC 超像素数据流：网格种子 → 局部聚类 → 质心重算 → 轮廓贴合"
            compact
            nodes={[
              {
                id: 'init',
                title: '网格初始化',
                inputLabel: `RGB ${srcImg.width}×${srcImg.height}`,
                outputLabel: `${slicSeeds.length} 种子`,
                metricLabel: `S=${slicSpacing}`,
              },
              {
                id: 'assign',
                title: '2S×2S 局部聚类',
                inputLabel: `每种子窗口 2S²`,
                outputLabel: `像素归属 K`,
                metricLabel: `Iter ${slicIter}`,
              },
              {
                id: 'update',
                title: '质心重算',
                inputLabel: '簇内均值',
                outputLabel: slicDisplacement ? `Δ̄=${slicDisplacement.average.toFixed(2)} px` : `${slicSeeds.length} 个质心`,
              },
              {
                id: 'final',
                title: '超像素轮廓',
                inputLabel: 'labels 场',
                outputLabel: `边界叠加`,
                metricLabel: `${slicSeeds.length} 区域`,
              },
            ]}
            currentStep={safeStep}
            onStepSelect={setStep}
          />
        )
      }
    />
  );
};

export default CannySlicLab;
