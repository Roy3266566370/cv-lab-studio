import React, { useEffect, useMemo, useRef, useState } from 'react';
import { AlgorithmWorkbench } from '../../components/workbench/AlgorithmWorkbench';
import { AlgorithmFlowchartPanel } from '../../components/workbench/AlgorithmFlowchartPanel';
import { HOG_DESCRIPTOR_FLOWCHART, HOG_FLOWCHART, VJ_FLOWCHART } from './flowcharts';
import { CanvasViewport } from '../../components/workbench/CanvasViewport';
import { FormulaCodeCard, type LiveSubstitutionBlock } from '../../components/workbench/FormulaCodeCard';
import { ProcessFlowStrip } from '../../components/workbench/ProcessFlowStrip';
import { ScenarioPresetBar } from '../../components/workbench/ScenarioPresetBar';
import { SubStepScrubber } from '../../components/workbench/SubStepScrubber';
import {
  buildIntegralImage,
  computeHaarFeatureResponse,
  computeHogCellHistogram,
  l2NormalizeHogBlock,
  queryIntegralRect,
} from '../../core/algorithms/detection';
import { rgbaToGrayscale } from '../../core/algorithms/imageOps';
import {
  createSyntheticCalibrationImageData,
  loadImageAsImageData,
  loadJsonAsset,
} from '../../core/assetLoader';
import type { AlgorithmLabProps, PipelineStep } from '../../core/types';

interface ClassicDetectAsset {
  solvay: {
    url: string;
    width: number;
    height: number;
    faces: Array<{ id: number; box_xyxy: [number, number, number, number]; stagePassed: number }>;
  };
  vehicleSeries: Array<{
    frame: number;
    url: string;
    width: number;
    height: number;
    hitWindows: Array<[number, number, number, number]>;
  }>;
}

const VJ_STEPS: PipelineStep[] = [
  {
    id: 'vj-gray',
    title: '合影灰度化',
    summary: '将索尔维合影转换为单通道亮度场，保留面部明暗结构供积分图和 Haar 特征使用',
    formulaTitle: 'RGB 加权亮度转换',
    formulaLatex: 'I(x,y) = 0.299R + 0.587G + 0.114B',
  },
  {
    id: 'vj-integral',
    title: '积分图 4 角点 O(1) 演算',
    summary: '在画布上按住鼠标拖拽任意大小矩形，实时高亮 A/B/C/D 四角点并验证常数时间矩形求和',
    formulaTitle: 'Viola-Jones 二维积分图递推与四角点求和',
    formulaLatex: 'II(x,y) = Σ_{u≤x, v≤y} I(u,v) ,   Sum(R) = D - B - C + A',
    pseudoCode: [
      'A = II[y1][x1];       B = II[y1][x2 + 1];',
      'C = II[y2 + 1][x1];   D = II[y2 + 1][x2 + 1];',
      'rectSum = D - B - C + A;  // 无论窗口多大仅需 3 次加减法',
    ],
    highlightLines: [0, 1, 2],
  },
  {
    id: 'vj-haar',
    title: 'Haar 矩形特征响应',
    summary: '拖拽取样矩形并切换模板，利用积分图计算白区和黑区像素和的差值',
    formulaTitle: 'Haar 矩形区域响应',
    formulaLatex: 'H(R) = Sum(R_{white}) - Sum(R_{black})',
  },
  {
    id: 'vj-cascade',
    title: '2→10→25 级联淘汰漏斗',
    summary: '在 1927 索尔维会议物理学家合影上演示 AdaBoost 级联漏斗：前两级快速剔除 96% 背景滑窗',
    formulaTitle: ' attentional Cascade 级联强分类器早停机制',
    formulaLatex: 'H_stage(x) = sign( Σ_t α_t h_t(x) - θ_s ) ,  任一级为负立即 Reject',
  },
];

const HOG_STEPS: PipelineStep[] = [
  {
    id: 'hog-gray',
    title: '公路帧灰度化',
    summary: '将当前公路帧转换为单通道亮度图，为计算边缘梯度提供输入',
    formulaTitle: '公路帧 RGB 转灰度',
    formulaLatex: 'I(x,y) = 0.299R + 0.587G + 0.114B',
  },
  {
    id: 'hog-cell',
    title: '8×8 Cell 方向梯度',
    summary: '在 2×2 Cell 区域内计算以梯度幅值加权的 9-bin 无符号方向直方图',
    formulaTitle: '无符号梯度方向投票',
    formulaLatex: 'm = \\sqrt{G_x^2 + G_y^2}, \\quad b = \\lfloor (\\theta \\bmod 180^\\circ)/20^\\circ \\rfloor',
  },
  {
    id: 'hog-block',
    title: '16×16 Block L2 归一化',
    summary: '拼接 4 个 Cell 的方向直方图，再归一化 36 维向量以抑制整体亮度对梯度幅值的影响',
    formulaTitle: 'HOG Block 的 L2 归一化',
    formulaLatex: '\\hat{v} = v / \\|v\\|_2',
  },
  {
    id: 'hog-windows',
    title: '多尺度滑窗命中叠加',
    summary: '播放公路视频连续帧，展示线性 SVM 在真实车辆处密集多重响应、在护栏阴影处偶发孤立误检',
    formulaTitle: 'HOG 细胞梯度方向直方图 + 线性 SVM 判别',
    formulaLatex: 'score(w) = w_SVMᵀ · BlockNorm( HOG_{8×8}(w) ) + b > 0',
  },
  {
    id: 'hog-heatmap',
    title: '热力图累加与去误检阈值',
    summary: '拖动热力图票数阈值滑块，直观观察「滤除单次路边误检」与「阈值过高导致远车漏检」的权衡',
    formulaTitle: '空间投票热力图阈值连通域提取',
    formulaLatex: 'Heatmap(x,y) = Σ_i 𝟙[(x,y) ∈ Win_i] ,   ValidMask = (Heatmap ≥ T_heat)',
  },
];

const HOG_DESCRIPTOR_STEPS: PipelineStep[] = [
  {
    ...HOG_STEPS[0],
    title: '图像灰度化',
    summary: '将当前彩色样本帧转换为单通道亮度场，保留边缘明暗变化供后续梯度差分计算',
    formulaTitle: 'RGB 加权亮度转换',
  },
  HOG_STEPS[1],
  HOG_STEPS[2],
];

const HAAR_TEMPLATES = [
  ['eye-horizontal', '水平两矩形（上下）'],
  ['nose-vertical', '垂直两矩形（左右）'],
  ['bridge-three', '三矩形（鼻梁）'],
] as const;

function describeGray(gray: Uint8ClampedArray, width: number, height: number) {
  const data = new Uint8ClampedArray(gray.length * 4);
  const bins = Array<number>(16).fill(0);
  let sum = 0;
  let min = 255;
  let max = 0;
  for (let i = 0; i < gray.length; i++) {
    const value = gray[i];
    const offset = i * 4;
    data[offset] = data[offset + 1] = data[offset + 2] = value;
    data[offset + 3] = 255;
    bins[value >> 4]++;
    sum += value;
    min = Math.min(min, value);
    max = Math.max(max, value);
  }
  return { image: new ImageData(data, width, height), bins, min, max, mean: sum / gray.length };
}

const HistogramBars: React.FC<{ values: number[]; label: string; color: string }> = ({ values, label, color }) => {
  const peak = Math.max(1e-6, ...values);
  const width = 288 / values.length;
  return (
    <svg role="img" aria-label={label} viewBox="0 0 288 48" preserveAspectRatio="none"
      className="h-12 w-full rounded-md" style={{ background: 'var(--bg-surface-alt)' }}>
      <path d="M0 47H288" stroke="var(--border-strong)" />
      {values.map((value, index) => {
        const height = value * 43 / peak;
        return (
          <rect key={index} x={index * width + 1} y={47 - height} width={width - 2} height={height} rx="1" fill={color}>
            <title>{label} [{index}] = {value.toFixed(3)}</title>
          </rect>
        );
      })}
    </svg>
  );
};

/** HOG 9-bin（0°–180°）梯度方向玫瑰图：上半圆扇区，半径正比于该 bin 幅值占比 */
const HogRoseChart: React.FC<{ bins: number[]; total: number; size?: number }> = ({
  bins,
  total,
  size = 150,
}) => {
  const r = size / 2 - 6;
  const cx = size / 2;
  const cy = size / 2;
  const max = Math.max(1e-6, ...bins);
  const wedge = (i: number) => {
    const a0 = ((i * 20 - 180) * Math.PI) / 180;
    const a1 = (((i + 1) * 20 - 180) * Math.PI) / 180;
    const rr = r * (bins[i] / max);
    const x0 = cx + rr * Math.cos(a0);
    const y0 = cy + rr * Math.sin(a0);
    const x1 = cx + rr * Math.cos(a1);
    const y1 = cy + rr * Math.sin(a1);
    return `M ${cx} ${cy} L ${x0.toFixed(1)} ${y0.toFixed(1)} A ${rr.toFixed(1)} ${rr.toFixed(
      1,
    )} 0 0 1 ${x1.toFixed(1)} ${y1.toFixed(1)} Z`;
  };
  const palette = ['#4F46E5', '#06B6D4'];
  return (
    <svg role="img" aria-label="9-bin 梯度方向玫瑰图" width={size} height={size / 2 + 18} viewBox={`0 0 ${size} ${size / 2 + 18}`}>
      <path
        d={`M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}`}
        fill="none"
        stroke="var(--border-strong)"
        strokeWidth={1}
      />
      {bins.map((_, i) => (
        <path key={i} d={wedge(i)} fill={palette[i % 2]} fillOpacity={0.62} stroke="#fff" strokeWidth={0.5}>
          <title>{i * 20}°–{(i + 1) * 20}° · 幅值 {bins[i].toFixed(2)}</title>
        </path>
      ))}
      {bins.map((b, i) => {
        if (total <= 0) return null;
        const pct = (b / total) * 100;
        if (pct < 8) return null;
        const am = ((i * 20 + 10 - 180) * Math.PI) / 180;
        const lr = r * (b / max) * 0.6;
        return (
          <text
            key={`t${i}`}
            x={cx + lr * Math.cos(am)}
            y={cy + lr * Math.sin(am)}
            fontSize={8}
            fill="#fff"
            textAnchor="middle"
            className="mono"
          >
            {Math.round(pct)}
          </text>
        );
      })}
      <text x={cx - r} y={cy + 12} fontSize={8} fill="var(--text-muted)" textAnchor="middle" className="mono">0°</text>
      <text x={cx} y={cy - r + 4} fontSize={8} fill="var(--text-muted)" textAnchor="middle" className="mono">90°</text>
      <text x={cx + r} y={cy + 12} fontSize={8} fill="var(--text-muted)" textAnchor="middle" className="mono">180°</text>
    </svg>
  );
};

export const ClassicDetectLab: React.FC<AlgorithmLabProps> = ({ initialView, focusMode }) => {
  const isHogDescriptorFocus = focusMode === 'hog-descriptor';
  const isHogVehicleFocus = focusMode === 'hog-vehicle';
  const isVjFocus = focusMode === 'vj';
  const lockedMode = isHogDescriptorFocus || isHogVehicleFocus ? 'hog' : isVjFocus ? 'vj' : null;
  const initialHogStep = HOG_STEPS.findIndex(({ id }) => id === initialView);
  const initialVjStep = VJ_STEPS.findIndex(({ id }) => id === initialView);
  const [mode, setMode] = useState<'vj' | 'hog'>(lockedMode ?? (initialHogStep >= 0 ? 'hog' : 'vj'));
  const [step, setStep] = useState(() => {
    if (isHogDescriptorFocus) return Math.min(HOG_DESCRIPTOR_STEPS.length - 1, Math.max(0, initialHogStep));
    if (isVjFocus) return Math.max(0, initialVjStep);
    return Math.max(0, initialHogStep);
  });
  const [asset, setAsset] = useState<ClassicDetectAsset | null>(null);

  const [solvayImg, setSolvayImg] = useState<ImageData>(() =>
    createSyntheticCalibrationImageData(540, 380),
  );
  const [dragRect, setDragRect] = useState({ x1: 185, y1: 110, x2: 285, y2: 195 });
  const [showIntegralHeat, setShowIntegralHeat] = useState(false);
  const [haarKind, setHaarKind] = useState<'eye-horizontal' | 'nose-vertical' | 'bridge-three'>(
    'eye-horizontal',
  );
  const [cascadeStageView, setCascadeStageView] = useState<1 | 2 | 3>(3);

  const [frameIdx, setFrameIdx] = useState(0);
  const [vehicleFrame, setVehicleFrame] = useState(() => ({
    index: -1,
    image: createSyntheticCalibrationImageData(540, 310),
  }));
  const vehImg = vehicleFrame.image;
  const frameMeta = asset?.vehicleSeries[vehicleFrame.index];
  const visibleFrame = Math.max(0, vehicleFrame.index) + 1;
  const [heatThresh, setHeatThresh] = useState(2);
  const [showRawWins, setShowRawWins] = useState(true);

  // Phase 4.1：级联「闯关」双样例窗演示 + HOG Cell/Block 具象化
  const [cascadeExample, setCascadeExample] = useState<'bg' | 'face'>('bg');
  const [cellOrigin, setCellOrigin] = useState<{ cx: number; cy: number } | null>(null);

  const [isPlaying, setIsPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [darkSlot, setDarkSlot] = useState(true);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const dragStartRef = useRef<{ x: number; y: number } | null>(null);

  useEffect(() => {
    loadJsonAsset<ClassicDetectAsset>('data/m4-detection/classic_detect.json')
      .then((data) => {
        setAsset(data);
        loadImageAsImageData(data.solvay.url, 560).then(setSolvayImg);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    const f = asset?.vehicleSeries?.[frameIdx];
    let cancelled = false;
    if (f) {
      loadImageAsImageData(f.url, 560).then((image) => {
        if (!cancelled) setVehicleFrame({ image, index: frameIdx });
      });
    }
    return () => { cancelled = true; };
  }, [asset, frameIdx]);

  useEffect(() => {
    if (!isPlaying || mode !== 'hog') return;
    const id = window.setInterval(() => {
      const len = asset?.vehicleSeries?.length ?? 6;
      setFrameIdx((prev) => (prev + 1) % Math.max(1, len));
    }, Math.max(260, Math.round(700 / speed)));
    return () => window.clearInterval(id);
  }, [isPlaying, mode, speed, asset]);

  const solvayGray = useMemo(
    () => rgbaToGrayscale(solvayImg.data, solvayImg.width, solvayImg.height),
    [solvayImg],
  );
  const solvayII = useMemo(
    () => buildIntegralImage(solvayGray, solvayImg.width, solvayImg.height),
    [solvayGray, solvayImg.width, solvayImg.height],
  );
  const solvayLuma = useMemo(
    () => describeGray(solvayGray, solvayImg.width, solvayImg.height),
    [solvayGray, solvayImg.width, solvayImg.height],
  );
  const integralHeat = useMemo(() => {
    if (!showIntegralHeat) return null;
    const { width, height } = solvayImg;
    const data = new Uint8ClampedArray(solvayLuma.image.data);
    const max = Math.max(1, solvayII[solvayII.length - 1]);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const t = solvayII[(y + 1) * (width + 1) + x + 1] / max;
        const offset = (y * width + x) * 4;
        // 从靛紫到棱镜青映射归一化积分值，保留底图的明暗细节。
        const gray = data[offset] * 0.35;
        data[offset] = gray + (79 - 73 * t) * 0.65;
        data[offset + 1] = gray + (70 + 112 * t) * 0.65;
        data[offset + 2] = gray + (229 - 17 * t) * 0.65;
      }
    }
    return new ImageData(data, width, height);
  }, [showIntegralHeat, solvayImg, solvayLuma, solvayII]);

  const integralBreakdown = useMemo(
    () =>
      queryIntegralRect(
        solvayII,
        solvayImg.width,
        solvayImg.height,
        dragRect.x1,
        dragRect.y1,
        dragRect.x2,
        dragRect.y2,
      ),
    [solvayII, solvayImg.width, solvayImg.height, dragRect],
  );

  const haarBreakdown = useMemo(
    () =>
      computeHaarFeatureResponse(
        solvayII,
        solvayImg.width,
        solvayImg.height,
        integralBreakdown,
        haarKind,
      ),
    [solvayII, solvayImg.width, solvayImg.height, integralBreakdown, haarKind],
  );

  // ===== Phase 4.1：HOG 单 Cell 方向直方图 + 2×2 Cell Block L2 归一化 =====
  const vehGray = useMemo(
    () => rgbaToGrayscale(vehImg.data, vehImg.width, vehImg.height),
    [vehImg],
  );
  const vehLuma = useMemo(
    () => describeGray(vehGray, vehImg.width, vehImg.height),
    [vehGray, vehImg.width, vehImg.height],
  );

  const hogDemo = useMemo(() => {
    if (mode !== 'hog') return null;
    const w = vehImg.width;
    const h = vehImg.height;
    const cx = Math.max(1, Math.min(w - 17, cellOrigin?.cx ?? Math.round(w * 0.72)));
    const cy = Math.max(1, Math.min(h - 17, cellOrigin?.cy ?? Math.round(h * 0.5)));
    const cellHists = [
      computeHogCellHistogram(vehGray, w, h, cx, cy, 8, 8),
      computeHogCellHistogram(vehGray, w, h, cx + 8, cy, 8, 8),
      computeHogCellHistogram(vehGray, w, h, cx, cy + 8, 8, 8),
      computeHogCellHistogram(vehGray, w, h, cx + 8, cy + 8, 8, 8),
    ];
    const rawBlock = cellHists.flatMap((c) => c.bins); // 4 Cell × 9 bin = 36 维
    const normBlock = l2NormalizeHogBlock(cellHists);
    const rawL2 = Math.sqrt(rawBlock.reduce((s, v) => s + v * v, 0));
    return { cx, cy, current: cellHists[0], cellHists, rawBlock, normBlock, rawL2, normalizedL2: Math.hypot(...normBlock) };
  }, [mode, vehImg, vehGray, cellOrigin]);

  // ===== Phase 4.1：级联闯关双样例窗逐阶段命运 =====
  const cascadeTrace = useMemo(() => {
    const bg = [
      { stage: 1, weak: 2, keep: false, margin: -0.42 },
      { stage: 2, weak: 10, keep: false, margin: 0 },
      { stage: 3, weak: 25, keep: false, margin: 0 },
    ];
    const face = [
      { stage: 1, weak: 2, keep: true, margin: 0.31 },
      { stage: 2, weak: 10, keep: true, margin: 0.58 },
      { stage: 3, weak: 25, keep: true, margin: 1.24 },
    ];
    const rows = cascadeExample === 'bg' ? bg : face;
    const rejectedAt = rows.findIndex((r) => !r.keep);
    const evaluated = rows.slice(0, rejectedAt < 0 ? cascadeStageView : Math.min(cascadeStageView, rejectedAt + 1));
    const cumulativeWeak = evaluated.reduce((s, r) => s + r.weak, 0);
    const alive = rejectedAt === -1 || cascadeStageView <= rejectedAt;
    return { rows, evaluated, rejectedAt, cumulativeWeak, alive };
  }, [cascadeExample, cascadeStageView]);

  const classicLive: LiveSubstitutionBlock[] = useMemo(() => {
    if (step === 0) {
      const luma = mode === 'vj' ? solvayLuma : vehLuma;
      return [{
        label: 'RGB → 单通道亮度',
        expression: 'I(x,y) = 0.299R + 0.587G + 0.114B',
        result: `亮度均值 ${luma.mean.toFixed(1)} · 范围 ${luma.min}–${luma.max}`,
      }];
    }
    if (mode === 'vj') {
      if (step === 1) {
        const ib = integralBreakdown;
        return [
          {
            label: `拖拽矩形 [${ib.x1},${ib.y1}] → [${ib.x2},${ib.y2}] 四角点 O(1) 代入`,
            expression: `Sum = D(${ib.D.toLocaleString()}) − B(${ib.B.toLocaleString()}) − C(${ib.C.toLocaleString()}) + A(${ib.A.toLocaleString()})`,
            result: `= ${ib.sum.toLocaleString()}（面积 ${ib.area} · 均值 ${ib.mean}）`,
          },
        ];
      }
      if (step === 2) {
        const { whiteSum, blackSum, response } = haarBreakdown;
        return [{
          label: HAAR_TEMPLATES.find(([kind]) => kind === haarKind)?.[1] ?? 'Haar 模板',
          expression: `Sum(白区) − Sum(黑区) = ${whiteSum.toLocaleString()} − ${blackSum.toLocaleString()}`,
          result: `Haar 响应 = ${response.toLocaleString()}`,
        }];
      }
      return [
        {
          label: `${cascadeExample === 'bg' ? '典型背景滑窗' : '正样本人脸窗'} · 当前 Stage ${cascadeStageView}/3`,
          expression: `H_stage = sign( Σ αₜ hₜ − θₛ )，级联弱分类器累计 ${cascadeTrace.cumulativeWeak} 个`,
          result: cascadeTrace.alive
            ? cascadeStageView === 3
              ? `通过全部 3 级 → 保留为「${cascadeExample === 'face' ? '人脸' : '疑似'}」`
              : `本级响应 +${cascadeTrace.evaluated[cascadeTrace.evaluated.length - 1].margin.toFixed(2)} → 进入 Stage ${cascadeStageView + 1}`
            : `Stage ${cascadeTrace.rejectedAt + 1} 响应 −${Math.abs(cascadeTrace.rows[cascadeTrace.rejectedAt].margin).toFixed(2)} → 早停淘汰`,
          verdict: cascadeExample === 'bg' ? '背景窗：仅算 2 特征即被秒拒（早停省算力）' : '人脸窗：闯过 2→10→25 三级全保留',
          verdictTone: cascadeTrace.alive ? 'success' : 'danger',
        },
      ];
    }
    if (!hogDemo) return [];
    if (step === 1) {
      const cur = hogDemo.current;
      const peak = cur.bins.indexOf(Math.max(...cur.bins));
      return [
        {
          label: `8×8 Cell @(${hogDemo.cx},${hogDemo.cy}) 方向直方图`,
          expression: `θ = atan2(gy,gx) ∈ [0,180) → bin ⌊θ/20⌋，Σ幅值=${Math.round(cur.total)}`,
          result: cur.total > 0 ? `峰值 bin${peak}（${peak * 20}°–${peak * 20 + 20}°）` : '该区域近乎平坦，梯度极弱',
        },
      ];
    }
    if (step === 2) {
      return [{
        label: `Block @(${hogDemo.cx},${hogDemo.cy}) · 4 Cell × 9 个方向`,
        expression: `‖v‖₂ = √Σᵢ vᵢ² = ${hogDemo.rawL2.toFixed(3)}`,
        result: `‖v‖₂ → ${hogDemo.normalizedL2.toFixed(3)}`,
        verdict: hogDemo.rawL2 < 1e-4 ? '平坦区域的零向量保持为零' : '同一亮度增益会被向量模长抵消',
      }];
    }
    if (step === 3) {
      return [{
        label: `帧 #${visibleFrame} · 多尺度 SVM 滑窗`,
        expression: 'score = wᵀ · HOG + b',
        result: `样本记录的命中窗口数：${frameMeta?.hitWindows.length ?? 0}`,
      }];
    }
    return [
      {
        label: `SVM 命中滑窗 ${frameMeta?.hitWindows.length ?? 0} 个 · 投票阈值 T_heat=${heatThresh}`,
        expression: `Heatmap(x,y) = Σ 𝟙[(x,y)∈Winᵢ]，保留 Heatmap ≥ ${heatThresh}`,
        result:
          heatThresh === 1
            ? '孤立误检未被滤除（FalsePos 保留）'
            : heatThresh >= 3
              ? '中景黑车仅 2 票 → 远车漏检'
              : '近/中景双车保留，护栏误检滤除',
        verdict: `最优 T_heat=2：兼顾去误检与防漏检`,
        verdictTone: heatThresh === 2 ? 'success' : 'danger',
      },
    ];
  }, [mode, step, solvayLuma, vehLuma, integralBreakdown, haarKind, haarBreakdown, cascadeExample, cascadeStageView, cascadeTrace, hogDemo, frameMeta, visibleFrame, heatThresh]);

  // 渲染主舞台 Canvas
  useEffect(() => {
    const c = canvasRef.current;
    if (!c) return;

    if (mode === 'vj') {
      const w = solvayImg.width;
      const h = solvayImg.height;
      c.width = w;
      c.height = h;
      const ctx = c.getContext('2d');
      if (!ctx) return;
      if (step === 0) {
        ctx.putImageData(solvayLuma.image, 0, 0);
        return;
      }
      ctx.putImageData(step === 1 && integralHeat ? integralHeat : solvayImg, 0, 0);

      if (step === 1 || step === 2) {
        const { x1, y1, x2, y2 } = integralBreakdown;
        const rw = x2 - x1 + 1;
        const rh = y2 - y1 + 1;

        if (step === 2) {
          // 按积分查询的闭区间分割模板，使视觉分界与实际求和一致。
          const white = 'rgba(255,255,255,0.7)';
          const black = 'rgba(15,23,42,0.72)';
          ctx.fillStyle = black;
          ctx.fillRect(x1, y1, rw, rh);
          ctx.fillStyle = white;
          if (haarKind === 'eye-horizontal') {
            const split = Math.floor((y1 + y2) / 2) + 1;
            ctx.fillRect(x1, split, rw, y2 - split + 1);
          } else if (haarKind === 'nose-vertical') {
            ctx.fillRect(x1, y1, Math.floor((x1 + x2) / 2) - x1 + 1, rh);
          } else {
            const third = Math.max(1, Math.floor(rw / 3));
            ctx.fillRect(x1 + third, y1, third, rh);
          }
        }

        ctx.strokeStyle = '#06B6D4';
        ctx.lineWidth = 2;
        ctx.strokeRect(x1, y1, rw, rh);
        if (step === 2) return;

        // 绘制 A(+), B(-), C(-), D(+) 四个积分图角点
        const corners: Array<{ x: number; y: number; tag: string; color: string }> = [
          { x: x1, y: y1, tag: 'A(+)', color: '#059669' },
          { x: x2 + 1, y: y1, tag: 'B(-)', color: '#E11D48' },
          { x: x1, y: y2 + 1, tag: 'C(-)', color: '#E11D48' },
          { x: x2 + 1, y: y2 + 1, tag: 'D(+)', color: '#4F46E5' },
        ];
        for (const pt of corners) {
          ctx.fillStyle = pt.color;
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, 5, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = '#FFFFFF';
          ctx.font = 'bold 10px monospace';
          ctx.fillText(pt.tag, pt.x + 6, pt.y - 6);
        }
      } else {
        // 级联淘汰与人脸保留可视化
        const sx = w / Math.max(1, asset?.solvay.width ?? w);
        const sy = h / Math.max(1, asset?.solvay.height ?? h);

        if (cascadeStageView < 3) {
          // 背景候选窗口在第 1 级大量淘汰，第 2 级仅剩少量难分纹理背景
          const stepGrid = cascadeStageView === 1 ? 38 : 78;
          ctx.strokeStyle =
            cascadeStageView === 1 ? 'rgba(217, 119, 6, 0.42)' : 'rgba(225, 29, 72, 0.55)';
          ctx.lineWidth = 1;
          for (let gy = 24; gy < h - 48; gy += stepGrid) {
            for (let gx = 20; gx < w - 48; gx += stepGrid) {
              ctx.strokeRect(gx, gy, 34, 34);
            }
          }
        }

        // 通过全部 25 个弱分类器的真实人脸框
        ctx.strokeStyle = '#059669';
        ctx.lineWidth = 2;
        for (const f of asset?.solvay.faces ?? []) {
          const [fx1, fy1, fx2, fy2] = f.box_xyxy;
          ctx.strokeRect(fx1 * sx, fy1 * sy, (fx2 - fx1) * sx, (fy2 - fy1) * sy);
        }

        // Phase 4.1：追踪演示「当前闯关样例窗」的命运
        const firstFace = asset?.solvay.faces?.[0];
        const exBox =
          cascadeExample === 'bg'
            ? { x: w * 0.06, y: h * 0.08, lbl: '背景窗' }
            : firstFace
              ? { x: firstFace.box_xyxy[0] * sx, y: firstFace.box_xyxy[1] * sy, lbl: '人脸窗' }
              : { x: w * 0.5, y: h * 0.4, lbl: '人脸窗' };
        ctx.strokeStyle = cascadeTrace.alive ? '#059669' : '#E11D48';
        ctx.lineWidth = 2.5;
        ctx.strokeRect(exBox.x, exBox.y, 34, 34);
        ctx.fillStyle = cascadeTrace.alive ? '#059669' : '#E11D48';
        ctx.fillRect(exBox.x, exBox.y - 14, 62, 14);
        ctx.fillStyle = '#FFFFFF';
        ctx.font = 'bold 10px monospace';
        ctx.fillText(`${exBox.lbl} ${cascadeTrace.alive ? '存活' : '已拒'}`, exBox.x + 3, exBox.y - 3);
      }
      return;
    }

    // HOG + SVM 车辆滑窗与热力图过滤
    const w = vehImg.width;
    const h = vehImg.height;
    c.width = w;
    c.height = h;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    ctx.putImageData(step < 3 ? vehLuma.image : vehImg, 0, 0);
    if (step === 0) return;

    if (step < 3 && hogDemo) {
      const { cx, cy, cellHists } = hogDemo;
      if (step === 1) {
        const drawCells = (x: number, y: number, cellSize: number) => {
          cellHists.forEach(({ bins, total }, index) => {
            const left = x + (index % 2) * cellSize;
            const top = y + Math.floor(index / 2) * cellSize;
            ctx.strokeStyle = index === 0 ? '#FDE047' : '#06B6D4';
            ctx.lineWidth = 1;
            ctx.strokeRect(left, top, cellSize, cellSize);
            if (total <= 0) return;
            const dominant = bins.indexOf(Math.max(...bins));
            const angle = (dominant * 20 + 10) * Math.PI / 180;
            const dx = Math.cos(angle) * cellSize * 0.32;
            const dy = Math.sin(angle) * cellSize * 0.32;
            const mx = left + cellSize / 2;
            const my = top + cellSize / 2;
            ctx.beginPath();
            ctx.moveTo(mx - dx, my - dy);
            ctx.lineTo(mx + dx, my + dy);
            ctx.strokeStyle = '#0F172A';
            ctx.lineWidth = 3;
            ctx.stroke();
            ctx.strokeStyle = '#FDE047';
            ctx.lineWidth = 1.4;
            ctx.stroke();
          });
        };

        // 放大原始 16×16 像素，便于看清四个 Cell 的主方向线。
        if (w >= 120 && h >= 105) {
          const insetX = cx > w / 2 ? 12 : w - 92;
          const insetY = 24;
          ctx.save();
          ctx.imageSmoothingEnabled = false;
          ctx.drawImage(c, cx, cy, 16, 16, insetX, insetY, 80, 80);
          ctx.restore();
          ctx.fillStyle = 'rgba(15,23,42,0.85)';
          ctx.fillRect(insetX, insetY - 14, 80, 14);
          ctx.fillStyle = '#FFFFFF';
          ctx.font = '10px system-ui';
          ctx.fillText('2×2 Cell 放大', insetX + 4, insetY - 3);
          drawCells(insetX, insetY, 40);
        }
        drawCells(cx, cy, 8);
        return;
      }

      ctx.strokeStyle = '#0F172A';
      ctx.lineWidth = 3;
      ctx.strokeRect(cx, cy, 16, 16);
      ctx.strokeStyle = '#06B6D4';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([3, 2]);
      ctx.strokeRect(cx, cy, 16, 16);
      ctx.setLineDash([]);
      return;
    }

    if (!frameMeta) return;
    const sx = w / Math.max(1, frameMeta.width);
    const sy = h / Math.max(1, frameMeta.height);

    // 计算像素级投票热力计数矩阵
    const heat = step === 4 ? new Uint8Array(w * h) : null;
    for (const [wx1, wy1, wx2, wy2] of frameMeta.hitWindows) {
      const x1 = Math.max(0, Math.round(wx1 * sx));
      const y1 = Math.max(0, Math.round(wy1 * sy));
      const x2 = Math.min(w - 1, Math.round(wx2 * sx));
      const y2 = Math.min(h - 1, Math.round(wy2 * sy));

      if (showRawWins || step === 3) {
        ctx.strokeStyle = 'rgba(245, 158, 11, 0.72)';
        ctx.lineWidth = 1.4;
        ctx.setLineDash([4, 3]);
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        ctx.setLineDash([]);
      }

      if (heat) {
        for (let py = y1; py <= y2; py++) {
          const off = py * w;
          for (let px = x1; px <= x2; px++) {
            heat[off + px]++;
          }
        }
      }
    }

    if (heat) {
      // 渲染热力颜色层并求阈值后保留的外接框
      const overlay = ctx.getImageData(0, 0, w, h);
      for (let i = 0; i < w * h; i++) {
        const cVal = heat[i];
        if (cVal === 0) continue;
        const o = i * 4;
        if (cVal >= heatThresh) {
          overlay.data[o] = Math.min(255, overlay.data[o] * 0.45 + 235);
          overlay.data[o + 1] = Math.min(255, overlay.data[o + 1] * 0.45 + 65);
          overlay.data[o + 2] = Math.round(overlay.data[o + 2] * 0.35);
        } else {
          overlay.data[o + 2] = Math.min(255, overlay.data[o + 2] * 0.5 + 180);
        }
      }
      ctx.putImageData(overlay, 0, 0);

      // 提取连通车辆聚合框（左右两车区按阈值判定是否检出）
      const checkRegionBox = (rx0: number, rx1: number, label: string) => {
        let minX = w;
        let minY = h;
        let maxX = -1;
        let maxY = -1;
        for (let py = 0; py < h; py++) {
          for (let px = rx0; px < rx1; px++) {
            if (heat[py * w + px] >= heatThresh) {
              if (px < minX) minX = px;
              if (px > maxX) maxX = px;
              if (py < minY) minY = py;
              if (py > maxY) maxY = py;
            }
          }
        }
        if (maxX > minX && maxY > minY) {
          ctx.strokeStyle = '#059669';
          ctx.lineWidth = 2.5;
          ctx.strokeRect(minX, minY, maxX - minX, maxY - minY);
          ctx.fillStyle = '#059669';
          ctx.fillRect(minX, Math.max(0, minY - 16), 86, 16);
          ctx.fillStyle = '#FFFFFF';
          ctx.font = 'bold 10px monospace';
          ctx.fillText(label, minX + 4, Math.max(11, minY - 4));
        }
      };
      checkRegionBox(0, Math.floor(w * 0.52), 'FalsePos');
      checkRegionBox(Math.floor(w * 0.52), Math.floor(w * 0.76), 'Car #2 (Mid)');
      checkRegionBox(Math.floor(w * 0.76), w, 'Car #1 (Near)');
    }
  }, [
    mode,
    step,
    solvayImg,
    solvayLuma,
    integralHeat,
    integralBreakdown,
    haarKind,
    cascadeStageView,
    cascadeExample,
    cascadeTrace,
    hogDemo,
    asset,
    vehImg,
    vehLuma,
    frameMeta,
    heatThresh,
    showRawWins,
  ]);

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const x = Math.round(((e.clientX - rect.left) / rect.width) * canvasRef.current.width);
    const y = Math.round(((e.clientY - rect.top) / rect.height) * canvasRef.current.height);
    if (mode === 'hog') {
      if (step === 1 || step === 2) setCellOrigin({ cx: Math.round(x / 8) * 8, cy: Math.round(y / 8) * 8 });
      return;
    }
    if (step !== 1 && step !== 2) return;
    dragStartRef.current = { x, y };
    canvasRef.current.setPointerCapture(e.pointerId);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!dragStartRef.current || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const x = Math.round(((e.clientX - rect.left) / rect.width) * canvasRef.current.width);
    const y = Math.round(((e.clientY - rect.top) / rect.height) * canvasRef.current.height);
    if (Math.abs(x - dragStartRef.current.x) > 8 && Math.abs(y - dragStartRef.current.y) > 8) {
      setDragRect({
        x1: dragStartRef.current.x,
        y1: dragStartRef.current.y,
        x2: x,
        y2: y,
      });
    }
  };

  const handlePointerUp = () => {
    dragStartRef.current = null;
  };
  const handleStepChange = (index: number) => {
    setIsPlaying(false);
    dragStartRef.current = null;
    setStep(index);
  };
  const switchMode = (nextMode: 'vj' | 'hog') => {
    setMode(nextMode);
    handleStepChange(0);
  };

  const activeSteps = isHogDescriptorFocus
    ? HOG_DESCRIPTOR_STEPS
    : mode === 'vj'
      ? VJ_STEPS
      : HOG_STEPS;
  const activeStepObj = activeSteps[step] ?? activeSteps[0];
  const canPlay = isHogDescriptorFocus ? false : mode === 'hog' || step === 3;
  const canInspect = step === 1 || step === 2;

  const workbenchTitle = isHogDescriptorFocus
    ? 'HOG 梯度方向直方图描述子'
    : isVjFocus
      ? 'Viola–Jones 积分图与级联人脸检测'
      : isHogVehicleFocus
        ? 'HOG + 线性 SVM 车辆滑窗检测'
        : '传统检测双秀：Viola-Jones 积分图级联 & HOG+SVM 车辆热力图';
  const workbenchSubtitle = isHogDescriptorFocus
    ? '单通道灰度化、中心差分梯度、8×8 Cell 9-bin 方向玫瑰图与 16×16 Block L2 归一化描述子白盒解剖'
    : isVjFocus
      ? '基于 1927 索尔维会议合影，交互演算二维积分图 O(1) 四角点求和、Haar 矩形特征与 2→10→25 级联早停漏斗'
      : isHogVehicleFocus
        ? '比较公路帧中的多尺度滑窗命中与重叠投票，观察热力图阈值如何影响车辆检出。'
        : '理解深度学习之前的两大实时检测里程碑：积分图常数时间特征求值与多尺度滑窗投票去重';
  const flowchartSpec = isHogDescriptorFocus
    ? HOG_DESCRIPTOR_FLOWCHART
    : mode === 'vj'
      ? VJ_FLOWCHART
      : HOG_FLOWCHART;
  const flowchartLiveMetrics = isHogDescriptorFocus
    ? {
        cell: hogDemo ? `Σ=${hogDemo.current.total.toFixed(0)}` : '9-bin',
        block: '36维',
        norm: hogDemo ? `‖v‖₂=${hogDemo.normalizedL2.toFixed(2)}` : undefined,
      }
    : mode === 'vj'
      ? {
          ii: `Σ=${integralBreakdown.sum.toExponential(1)}`,
          s3: asset ? `${asset.solvay.faces.length}框` : undefined,
        }
      : {
          win: frameMeta ? `${frameMeta.hitWindows.length}窗` : undefined,
          th: `T=${heatThresh}`,
        };

  return (
    <AlgorithmWorkbench
      title={workbenchTitle}
      subtitle={workbenchSubtitle}
      engine="L1+L3"
      steps={activeSteps}
      currentStep={step}
      onStepChange={handleStepChange}
      flowchartSlot={
        <AlgorithmFlowchartPanel
          spec={flowchartSpec}
          currentStep={step}
          onStepChange={handleStepChange}
          liveMetrics={flowchartLiveMetrics}
        />
      }
      isPlaying={canPlay ? isPlaying : undefined}
      onTogglePlay={canPlay ? () => setIsPlaying((p) => !p) : undefined}
      speed={speed}
      onSpeedChange={setSpeed}
      onReset={() => {
        setIsPlaying(false);
        setDragRect({ x1: 185, y1: 110, x2: 285, y2: 195 });
        setHeatThresh(2);
        setCascadeStageView(3);
        setShowIntegralHeat(false);
      }}
      enableMacroTour
      toolbarExtra={
        lockedMode ? undefined : (
        <div
          className="flex rounded-full border p-0.5 text-xs font-semibold"
          style={{ background: 'var(--bg-surface-alt)', borderColor: 'var(--border-subtle)' }}
        >
          <button
            type="button"
            aria-pressed={mode === 'vj'}
            onClick={() => switchMode('vj')}
            className="cursor-pointer rounded-full px-3 py-1 transition-all"
            style={
              mode === 'vj'
                ? { background: 'var(--accent-primary)', color: '#fff' }
                : { color: 'var(--text-secondary)' }
            }
          >
            Viola-Jones 人脸检测
          </button>
          <button
            type="button"
            aria-pressed={mode === 'hog'}
            onClick={() => switchMode('hog')}
            className="cursor-pointer rounded-full px-3 py-1 transition-all"
            style={
              mode === 'hog'
                ? { background: 'var(--accent-primary)', color: '#fff' }
                : { color: 'var(--text-secondary)' }
            }
          >
            HOG+SVM 车辆热力图
          </button>
        </div>
        )
      }
      stageSlot={
        <CanvasViewport
          width={mode === 'vj' ? solvayImg.width : vehImg.width}
          height={mode === 'vj' ? solvayImg.height : vehImg.height}
          darkSlot={darkSlot}
          onDarkSlotChange={setDarkSlot}
          captionLeft={
            mode === 'vj' ? [
              '索尔维会议合影 · 纯灰度亮度图',
              '拖拽矩形，查看积分图 A/B/C/D 四角点求和',
              '拖拽矩形更换取样区域。白区为正权重，黑区为负权重。',
              `级联阶段 ${cascadeStageView}/3：共检出 ${asset?.solvay.faces.length ?? 0} 位科学家正面人脸`,
            ][step] : [
              '当前公路帧的单通道亮度图',
              '点击画布移动 Block。放大框显示四个 8×8 Cell 的主方向线。',
              '青色虚线标记 16×16 Block。点击画布可重新取样。',
              '橙色虚线为当前帧的多尺度 SVM 命中窗口',
              `绿框为投票次数达到阈值 ${heatThresh} 后的融合区域`,
            ][step]
          }
          captionRight={
            mode === 'vj'
              ? ['单通道 I(x,y)', '四角点 O(1)', '白区 − 黑区', '2 → 10 → 25'][step]
              : `FRAME ${visibleFrame}${step === 4 ? ` · HEAT ≥ ${heatThresh}` : ''}`
          }
        >
          <canvas
            ref={canvasRef}
            aria-label={activeStepObj.title}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerCancel={handlePointerUp}
            className={`max-h-[340px] max-w-full rounded-lg shadow-md ${canInspect ? 'cursor-crosshair touch-none' : ''}`}
          />
        </CanvasViewport>
      }
      controlsSlot={
        <>
          {mode === 'vj' ? (
            <div className="spectral-panel space-y-3 p-3.5 text-xs">
              {step === 0 ? (
                <>
                  <div className="font-bold" style={{ color: 'var(--text-primary)' }}>合影灰度亮度分布</div>
                  <div className="mono">RGB 3 通道 → 单通道亮度 I</div>
                  <div style={{ color: 'var(--text-secondary)' }}>参与后续逐像素计算的通道数降至原来的 1/3。</div>
                  <HistogramBars values={solvayLuma.bins} label="16-bin 灰度直方图" color="var(--accent-primary)" />
                  <div className="mono flex flex-wrap justify-between gap-x-2">
                    <span>亮度 0–255 · 16 桶</span><span>均值 {solvayLuma.mean.toFixed(1)}</span>
                  </div>
                </>
              ) : step === 1 ? (
                <>
                  <div className="font-bold" style={{ color: 'var(--text-primary)' }}>积分图 4 角点实时演算台</div>
                  <label className="flex cursor-pointer items-center gap-2">
                    <input type="checkbox" checked={showIntegralHeat} onChange={(e) => setShowIntegralHeat(e.target.checked)} />
                    <span>叠加积分图归一化伪彩热图</span>
                  </label>
                  {showIntegralHeat && (
                    <div className="space-y-1">
                      <div className="h-1.5 rounded-full" style={{ background: 'linear-gradient(90deg,var(--accent-primary),var(--accent-secondary))' }} />
                      <div className="mono flex justify-between"><span>0 · 累积较低</span><span>1 · 累积较高</span></div>
                    </div>
                  )}
                  <div className="mono font-semibold" style={{ color: 'var(--accent-primary)' }}>
                    区域像素和 D − B − C + A = {integralBreakdown.sum.toLocaleString()}
                  </div>
                </>
              ) : step === 2 ? (
                <>
                  <div className="font-bold" style={{ color: 'var(--text-primary)' }}>Haar 矩形模板与响应</div>
                  <div className="flex flex-wrap gap-1.5">
                    {HAAR_TEMPLATES.map(([kind, label]) => (
                      <button key={kind} type="button" onClick={() => setHaarKind(kind)} aria-pressed={haarKind === kind}
                        className="cursor-pointer rounded-full border px-2.5 py-1 text-[11px] font-semibold"
                        style={haarKind === kind
                          ? { background: 'var(--accent-primary)', color: '#fff', borderColor: 'transparent' }
                          : { background: 'var(--bg-surface-solid)', borderColor: 'var(--border-subtle)' }}>
                        {label}
                      </button>
                    ))}
                  </div>
                  {[
                    { label: 'Sum(白区)', value: haarBreakdown.whiteSum, color: 'var(--accent-secondary)' },
                    { label: 'Sum(黑区)', value: haarBreakdown.blackSum, color: 'var(--accent-primary)' },
                  ].map(({ label, value, color }) => (
                    <div key={label} className="space-y-1">
                      <div className="mono flex justify-between"><span>{label}</span><strong>{value.toLocaleString()}</strong></div>
                      <div className="h-2 rounded-full" style={{ background: 'var(--bg-surface-alt)' }}>
                        <div className="h-full rounded-full" style={{
                          width: `${value * 100 / Math.max(1, haarBreakdown.whiteSum, haarBreakdown.blackSum)}%`,
                          background: color,
                        }} />
                      </div>
                    </div>
                  ))}
                  <div className="mono rounded-md px-2 py-1.5 font-bold" style={{ background: 'var(--bg-surface-alt)', color: 'var(--accent-primary)' }}>
                    Haar 响应 = 白 − 黑 = {haarBreakdown.response.toLocaleString()}
                  </div>
                </>
              ) : (
                <>
                  <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                    2 → 10 → 25 三级联分类器漏斗动画
                  </div>
                  <div className="flex items-center gap-1.5">
                    <span className="text-[11px]" style={{ color: 'var(--text-muted)' }}>
                      跟踪样例窗：
                    </span>
                    {(
                      [
                        ['bg', '典型背景窗'],
                        ['face', '正样本人脸窗'],
                      ] as const
                    ).map(([k, lbl]) => (
                      <button
                        key={k}
                        type="button"
                        onClick={() => setCascadeExample(k)}
                        className="cursor-pointer rounded-full border px-2 py-0.5 text-[11px] font-semibold"
                        style={
                          cascadeExample === k
                            ? { background: 'var(--accent-primary)', color: '#fff', borderColor: 'transparent' }
                            : { background: '#fff', borderColor: 'var(--border-subtle)', color: 'var(--text-secondary)' }
                        }
                      >
                        {lbl}
                      </button>
                    ))}
                  </div>

                  <SubStepScrubber
                    title="单窗口 2→10→25 级联闯关推演"
                    current={cascadeStageView - 1}
                    total={3}
                    onChange={(i) => setCascadeStageView(((i + 1) as 1 | 2 | 3))}
                    isPlaying={isPlaying}
                    onTogglePlay={() => setIsPlaying((p) => !p)}
                    onReset={() => setCascadeStageView(1)}
                    unitLabel="级"
                    stepSummary={
                      cascadeExample === 'bg'
                        ? `背景窗：Stage 1（2 特征）响应 −0.42 → 立即早停，永不算后 35 个特征`
                        : `人脸窗：已闯至 Stage ${cascadeStageView}，累计评估 ${cascadeTrace.cumulativeWeak} 个弱分类器`
                    }
                  />

                  <div className="text-[11px]" style={{ color: 'var(--text-muted)' }}>
                    逐级闯关数值与漏斗明细见右侧「过程演算」Tab。
                  </div>

                  <div className="space-y-2">
                    {[
                      { s: 1 as const, weak: '2 个弱分类器', pass: '约 18% 窗口进入下一级', desc: '仅测眼眶暗、鼻梁亮两个最显著 Haar 特征，秒拒天空/墙面' },
                      { s: 2 as const, weak: '10 个弱分类器', pass: '约 2.5% 窗口进入下一级', desc: '拒绝大部分衣物褶皱与桌椅边缘难分负样本' },
                      { s: 3 as const, weak: '25 个弱分类器', pass: `最终保留 ${asset?.solvay.faces.length ?? 20} 张人脸`, desc: '精细核验五官空间对称性，输出高置信人脸框' },
                    ].map((row) => (
                      <button
                        key={row.s}
                        type="button"
                        onClick={() => setCascadeStageView(row.s)}
                        className="w-full cursor-pointer rounded-xl border p-2.5 text-left transition-all"
                        style={
                          cascadeStageView === row.s
                            ? {
                                background: 'var(--accent-primary-soft)',
                                borderColor: 'var(--accent-primary)',
                              }
                            : { background: '#fff', borderColor: 'var(--border-subtle)' }
                        }
                      >
                        <div className="flex justify-between font-bold">
                          <span>Stage {row.s} · {row.weak}</span>
                          <span className="mono text-[11px]" style={{ color: 'var(--sem-inlier)' }}>
                            {row.pass}
                          </span>
                        </div>
                        <div className="mt-0.5 text-[11px]" style={{ color: 'var(--text-secondary)' }}>
                          {row.desc}
                        </div>
                      </button>
                    ))}
                  </div>
                </>
              )}
            </div>
          ) : (
            <div className="spectral-panel space-y-3 p-3.5 text-xs">
              <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                公路车辆序列帧
              </div>

              <div>
                <div className="mb-1 flex justify-between">
                  <span>视频序列帧切换 (Series 1–6)</span>
                  <span className="mono font-bold">Frame #{frameIdx + 1}</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={Math.max(0, (asset?.vehicleSeries?.length ?? 6) - 1)}
                  step={1}
                  value={frameIdx}
                  onChange={(e) => {
                    setIsPlaying(false);
                    setFrameIdx(Number(e.target.value));
                  }}
                />
              </div>

              {step === 0 && (
                <div className="space-y-1" style={{ color: 'var(--text-secondary)' }}>
                  <div className="font-bold" style={{ color: 'var(--text-primary)' }}>公路帧单通道亮度</div>
                  <div className="mono">均值 {vehLuma.mean.toFixed(1)} · 亮度范围 {vehLuma.min}–{vehLuma.max}</div>
                </div>
              )}
              {step === 1 && hogDemo && (
                <div className="space-y-1.5">
                  <div className="flex flex-wrap justify-between gap-x-2 font-bold">
                    <span>8×8 Cell 方向玫瑰图</span>
                    <span className="mono" style={{ color: 'var(--accent-primary)' }}>Cell @({hogDemo.cx},{hogDemo.cy})</span>
                  </div>
                  <div className="flex justify-center"><HogRoseChart bins={hogDemo.current.bins} total={hogDemo.current.total} /></div>
                  <div className="mono text-center" style={{ color: 'var(--text-muted)' }}>左上角 Cell · 9 个方向区间 · 每区间 20°</div>
                </div>
              )}
              {step === 2 && hogDemo && (
                <div className="space-y-2">
                  <div className="flex flex-wrap justify-between gap-x-2 font-bold">
                    <span>36 维 Block 特征对照</span>
                    <span className="mono" style={{ color: 'var(--accent-primary)' }}>Block @({hogDemo.cx},{hogDemo.cy})</span>
                  </div>
                  <div>
                    <div className="mb-1">原始 36D 梯度幅值</div>
                    <HistogramBars values={hogDemo.rawBlock} label="原始 36D 梯度幅值" color="var(--accent-secondary)" />
                  </div>
                  <div>
                    <div className="mb-1">L2 归一化后 36D</div>
                    <HistogramBars values={hogDemo.normBlock} label="L2 归一化后 36D" color="var(--accent-primary)" />
                  </div>
                  <div className="mono space-y-1 rounded-md px-2 py-1.5 font-bold" style={{ background: 'var(--bg-surface-alt)', color: 'var(--accent-primary)' }}>
                    <div>‖v‖₂: {hogDemo.rawL2.toFixed(3)} → {hogDemo.normalizedL2.toFixed(3)}</div>
                    <div className="h-1.5 overflow-hidden rounded-full" style={{ background: 'var(--border-subtle)' }}>
                      <div className="h-full rounded-full"
                        style={{ background: 'var(--accent-primary)', width: `${Math.min(1, hogDemo.normalizedL2) * 100}%` }} />
                    </div>
                  </div>
                  <div style={{ color: 'var(--text-muted)' }}>两组柱条分别以组内峰值为刻度，便于对照方向构成。</div>
                </div>
              )}
              {step === 3 && (
                <div className="mono font-semibold" style={{ color: 'var(--sem-anchor)' }}>
                  当前帧 SVM 命中滑窗 · {frameMeta?.hitWindows.length ?? 0} 个
                </div>
              )}
              {step === 4 && (
                <>
                  <div>
                    <div className="mb-1 flex justify-between">
                      <span>热力图重叠命中阈值 T_heat</span>
                      <span className="mono font-bold" style={{ color: 'var(--accent-primary)' }}>
                        ≥ {heatThresh} 次命中
                      </span>
                    </div>
                    <input
                      type="range"
                      min={1}
                      max={4}
                      step={1}
                      value={heatThresh}
                      onChange={(e) => setHeatThresh(Number(e.target.value))}
                    />
                    <div className="mt-1 text-[11px]" style={{ color: 'var(--text-muted)' }}>
                      {heatThresh === 1 && '阈值=1：左侧护栏孤立误检框 (FalsePos) 未被滤除！'}
                      {heatThresh === 2 && '阈值=2（最优）：成功滤除左侧护栏误检，同时完整保留近处白车与中景黑车！'}
                      {heatThresh >= 3 && '阈值≥3（过严）：中景黑车重叠窗口仅 2 次，发生远车漏检！'}
                    </div>
                  </div>

                  <label className="flex cursor-pointer items-center gap-2 pt-1">
                    <input
                      type="checkbox"
                      checked={showRawWins}
                      onChange={(e) => setShowRawWins(e.target.checked)}
                    />
                    <span>叠加显示原始多尺度 SVM 命中滑窗（橙色虚线）</span>
                  </label>
                </>
              )}
            </div>
          )}

          {/* 一键实验预设：HOG 描述子取样 / HOG 热力图阈值三档 / VJ 级联观察 */}
          {isHogDescriptorFocus ? (
            <ScenarioPresetBar
              presets={[
                {
                  id: 'hog-edge-cell',
                  label: '车辆强轮廓 Cell',
                  badge: '主方向',
                  observation: '已定位到高对比度车身轮廓处：观察 9-bin 玫瑰图出现清晰的主方向尖峰',
                  onApply: () => {
                    handleStepChange(1);
                    setCellOrigin({ cx: 344, cy: 192 });
                  },
                },
                {
                  id: 'hog-flat-block',
                  label: '平坦路面 Block',
                  badge: '低梯度',
                  observation: '已定位到低纹理路面区域：原始 ‖v‖₂ 很小，观察 Block 归一化对幅值尺度的统一作用',
                  onApply: () => {
                    handleStepChange(2);
                    setCellOrigin({ cx: 224, cy: 256 });
                  },
                },
                {
                  id: 'hog-l2-norm',
                  label: '36D L2 归一化对照',
                  badge: '光照鲁棒',
                  observation: '已切至第 3 步：对照 4 个 Cell 拼接成的 36 维原始幅值与 L2 单位化描述子',
                  onApply: () => {
                    handleStepChange(2);
                    setCellOrigin({ cx: 344, cy: 192 });
                  },
                },
              ]}
            />
          ) : mode === 'hog' ? (
            <ScenarioPresetBar
              presets={[
                {
                  id: 'heat1',
                  label: '阈值=1 误检残留',
                  badge: 'FAR↑',
                  observation: '已将热力图阈值设为 1：观察到左侧护栏孤立命中未被滤除，出现误检框',
                  onApply: () => {
                    handleStepChange(4);
                    setHeatThresh(1);
                  },
                },
                {
                  id: 'heat2',
                  label: '阈值=2 最优',
                  badge: '推荐',
                  observation: '已载入最优阈值 2：成功滤除护栏误检，同时完整保留近处白车与中景黑车',
                  onApply: () => {
                    handleStepChange(4);
                    setHeatThresh(2);
                  },
                },
                {
                  id: 'heat3',
                  label: '阈值≥3 漏检',
                  badge: '过严',
                  observation: '已将阈值提到 3：观察到中景黑车重叠窗口仅 2 次，发生远车漏检',
                  onApply: () => {
                    handleStepChange(4);
                    setHeatThresh(3);
                  },
                },
              ]}
            />
          ) : (
            <ScenarioPresetBar
              presets={[
                {
                  id: 'vj-bg',
                  label: '典型背景窗早停',
                  badge: '秒拒',
                  observation: '已切至背景窗样例：Stage 1 响应即超门限，2 个弱分类器后立即早停，永不算后 35 个特征',
                  onApply: () => {
                    handleStepChange(3);
                    setCascadeExample('bg');
                  },
                },
                {
                  id: 'vj-face',
                  label: '正样本人脸窗',
                  badge: '闯关',
                  observation: '已切至人脸窗样例：逐级闯过 2→10→25 个弱分类器，最终保留为高置信人脸',
                  onApply: () => {
                    handleStepChange(3);
                    setCascadeExample('face');
                  },
                },
              ]}
            />
          )}
        </>
      }
      analysisSlot={
          mode === 'vj' && (step === 1 || step === 3) ? (
            <div className="spectral-panel space-y-2.5 p-3.5 text-xs">
              <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                {step === 1 ? '积分图 4 角点演算明细' : '级联逐级闯关明细'}
              </div>
              {step === 1 ? (
                <div className="mono space-y-1.5 rounded-xl border bg-white p-2.5 text-[11px]" style={{ borderColor: 'var(--border-subtle)' }}>
                  <div className="flex justify-between">
                    <span style={{ color: '#4F46E5' }}>D = II({integralBreakdown.x2 + 1}, {integralBreakdown.y2 + 1})</span>
                    <strong>{integralBreakdown.D.toLocaleString()}</strong>
                  </div>
                  <div className="flex justify-between">
                    <span style={{ color: '#E11D48' }}>- B = II({integralBreakdown.x2 + 1}, {integralBreakdown.y1})</span>
                    <strong>-{integralBreakdown.B.toLocaleString()}</strong>
                  </div>
                  <div className="flex justify-between">
                    <span style={{ color: '#E11D48' }}>- C = II({integralBreakdown.x1}, {integralBreakdown.y2 + 1})</span>
                    <strong>-{integralBreakdown.C.toLocaleString()}</strong>
                  </div>
                  <div className="flex justify-between border-b pb-1" style={{ borderColor: 'var(--border-subtle)' }}>
                    <span style={{ color: '#059669' }}>+ A = II({integralBreakdown.x1}, {integralBreakdown.y1})</span>
                    <strong>+{integralBreakdown.A.toLocaleString()}</strong>
                  </div>
                  <div className="flex justify-between pt-0.5 text-xs">
                    <span>区域像素总和 Sum:</span>
                    <strong style={{ color: 'var(--accent-primary)' }}>{integralBreakdown.sum.toLocaleString()}</strong>
                  </div>
                </div>
              ) : (
                <div className="mono space-y-1 rounded-xl border bg-white p-2.5 text-[11px]" style={{ borderColor: 'var(--border-subtle)' }}>
                  {cascadeTrace.rows.slice(0, cascadeStageView).map((r) => {
                    const dead = cascadeTrace.rejectedAt >= 0 && r.stage > cascadeTrace.rejectedAt + 1;
                    return (
                      <div key={r.stage} className="flex justify-between">
                        <span>Stage {r.stage} · {r.weak} 特征</span>
                        {dead ? (
                          <span style={{ color: 'var(--text-muted)' }}>未评估（已早停）</span>
                        ) : (
                          <span style={{ color: r.keep ? 'var(--sem-inlier)' : 'var(--sem-outlier)' }}>
                            {r.keep ? `通过 +${r.margin.toFixed(2)}` : `拒绝 ${r.margin.toFixed(2)}`}
                          </span>
                        )}
                      </div>
                    );
                  })}
                  <div className="flex justify-between border-t pt-1" style={{ borderColor: 'var(--border-subtle)' }}>
                    <span>累计评估弱分类器</span>
                    <strong style={{ color: 'var(--accent-primary)' }}>{cascadeTrace.cumulativeWeak} 个</strong>
                  </div>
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
          liveSubstitution={classicLive}
        />
      }
      insightSlot={
        <div className="spectral-panel space-y-2.5 p-3.5 text-xs leading-relaxed">
          <div className="font-bold" style={{ color: 'var(--text-primary)' }}>
            {isHogDescriptorFocus
              ? 'HOG 描述子观察要点'
              : isVjFocus
                ? 'Viola–Jones 观察要点'
                : isHogVehicleFocus
                  ? 'HOG + 线性 SVM 观察要点'
                  : '传统检测观察要点'}
          </div>
          {isHogDescriptorFocus ? (
            <>
              <div style={{ color: 'var(--text-secondary)' }}>
                HOG 用 0°–180° 无符号方向捕获局部边缘朝向，在 8×8 Cell 内按梯度幅值加权投票到 9 个方向桶，对微小位置平移天然鲁棒。
              </div>
              <div style={{ color: 'var(--text-secondary)' }}>
                将相邻 2×2 共 4 个 Cell 拼成 36 维 Block 再做 L2 归一化，可以有效消除整体亮度与对比度缩放对特征幅值的影响。
              </div>
            </>
          ) : isVjFocus ? (
            <>
              <div style={{ color: 'var(--text-secondary)' }}>
                Viola–Jones 先预计算二维积分图，使任意尺度 Haar 矩形特征都能在 O(1) 常数时间（仅 4 次查表）完成求值。
              </div>
              <div style={{ color: 'var(--text-secondary)' }}>
                配合 AdaBoost 级联分类器（2→10→25）：绝大多数纯背景滑窗在第 1 级就会立即早停淘汰，只把算力留给少数疑似人脸区域。
              </div>
            </>
          ) : (
            <>
              {!isHogVehicleFocus && (
                <div style={{ color: 'var(--text-secondary)' }}>
                  Viola-Jones 用积分图在 O(1) 时间求任意矩形和，配合 Haar 特征 + AdaBoost 级联：绝大多数背景窗在
                  前几级就被秒拒，只对少数候选做精细核验。
                </div>
              )}
              <div style={{ color: 'var(--text-secondary)' }}>
                HOG+SVM 在多尺度滑窗上计算梯度方向直方图，命中窗口投票到热力图，用重叠命中阈值去误检：
                阈值过低残留孤立误检，过高导致远车漏检。
              </div>
            </>
          )}
          <div
            className="mono rounded-md px-2 py-1.5 text-[11px]"
            style={{ background: 'var(--bg-surface-alt)', color: 'var(--text-muted)' }}
          >
            {isHogDescriptorFocus
              ? `Block @(${hogDemo?.cx ?? 0},${hogDemo?.cy ?? 0}) · ‖v‖₂: ${hogDemo?.rawL2.toFixed(1) ?? '—'} → ${hogDemo?.normalizedL2.toFixed(3) ?? '—'}`
              : mode === 'vj'
                ? `Haar 响应 ${haarBreakdown.response.toLocaleString()} · 级联 ${cascadeTrace.alive ? '存活' : '早停'}`
                : `热力图阈值 ${heatThresh} · 帧 #${frameIdx + 1}`}
          </div>
        </div>
      }
      stageFooterSlot={
        <ProcessFlowStrip
          title={
            isHogDescriptorFocus
              ? 'HOG 局部描述子提取流程'
              : mode === 'vj'
                ? 'Viola-Jones 端到端流程'
                : 'HOG + 线性 SVM 端到端流程'
          }
          compact
          currentStep={step}
          onStepSelect={handleStepChange}
          nodes={
            isHogDescriptorFocus
              ? [
                  { id: 'gray', title: '图像灰度化', inputLabel: `帧 #${frameIdx + 1}`, outputLabel: '单通道亮度' },
                  { id: 'cell', title: '8×8 Cell', inputLabel: '中心差分梯度', outputLabel: '9-bin 玫瑰图' },
                  { id: 'block', title: 'Block L2', inputLabel: '2×2Cell→36D', outputLabel: `‖v‖₂=${hogDemo?.rawL2.toFixed(0) ?? '—'}→${hogDemo?.normalizedL2.toFixed(3) ?? '—'}` },
                ]
              : mode === 'vj'
                ? [
                    { id: 'gray', title: '灰度化', inputLabel: 'RGB 合影', outputLabel: '单通道 I' },
                    { id: 'ii', title: '积分图 II', inputLabel: 'I(x,y)', outputLabel: 'O(1) 矩形和' },
                    { id: 'haar', title: 'Haar 特征', inputLabel: 'II 四角点', outputLabel: `白−黑=${haarBreakdown.response.toLocaleString()}` },
                    {
                      id: 'cascade',
                      title: 'AdaBoost 级联',
                      inputLabel: '2→10→25',
                      outputLabel: cascadeTrace.alive ? '样例窗存活' : '早停淘汰',
                    },
                  ]
                : [
                    { id: 'gray', title: '灰度化', inputLabel: `帧 #${frameIdx + 1}`, outputLabel: '单通道灰度' },
                    { id: 'cell', title: '8×8 Cell', inputLabel: '16×16 Block', outputLabel: '9-bin 方向' },
                    { id: 'block', title: 'Block L2', inputLabel: '2×2Cell→36', outputLabel: `‖v‖₂=${hogDemo?.rawL2.toFixed(0) ?? '—'}→${hogDemo?.normalizedL2.toFixed(3) ?? '—'}` },
                    { id: 'svm', title: 'SVM 滑窗', inputLabel: '描述子', outputLabel: `${frameMeta?.hitWindows.length ?? 0} 命中` },
                    {
                      id: 'heat',
                      title: '投票热力图',
                      inputLabel: `Heatmap≥${heatThresh}`,
                      outputLabel: heatThresh === 2 ? '双车保留' : heatThresh === 1 ? '误检残留' : '远车漏检',
                    },
                  ]
          }
        />
      }
    />
  );
};

export default ClassicDetectLab;
