import { useLabResource } from '../../components/workbench/useLabResource';
import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Eraser, PenTool } from 'lucide-react';
import { AlgorithmFlowchartPanel } from '../../components/workbench/AlgorithmFlowchartPanel';
import { AlgorithmWorkbench } from '../../components/workbench/AlgorithmWorkbench';
import { CanvasViewport } from '../../components/workbench/CanvasViewport';
import { FormulaCodeCard } from '../../components/workbench/FormulaCodeCard';
import { ProcessFlowStrip } from '../../components/workbench/ProcessFlowStrip';
import { MetricChart } from '../../components/charts/MetricChart';
import {
  normalizeHandwrittenTo28x28,
  runLeNetForward,
  mapFeatureCellToInputReceptiveField,
  type LeNetFeatureLayer,
  type LeNetWeightsJson,
  type ReceptiveFieldRect,
} from '../../core/algorithms/lenetInference';
import { loadImageAsImageData, loadJsonAsset } from '../../core/assetLoader';
import type { PipelineStep } from '../../core/types';
import { LENET_FLOWCHART } from './flowcharts';

interface LeNetMetaAsset {
  ablationSummary: Array<{
    network: string;
    repeats: string;
    parameters: string;
    test_accuracy_mean: string;
    test_loss_mean: string;
    errors_mean: string;
  }>;
  seed42Histories: Record<
    string,
    Array<{ epoch: number; train_accuracy: number; val_accuracy: number; train_loss: number }>
  >;
  mnistSamples: Array<{
    digit: number;
    label: string;
    url: string;
    pixels28x28: number[][];
  }>;
}

const STEPS: PipelineStep[] = [
  {
    id: 'lenet-input',
    title: '28×28 手写画板输入',
    summary: '支持鼠标/触屏自由书写任意数字或一键载入真实 MNIST 样图，自动质心对齐至 [0,1] 张量',
    formulaTitle: 'MNIST 最小外接框缩放与质心对齐归一化',
    formulaLatex: 'X ∈ [0, 1]^{28×28×1} ,   CenterOfMass(X) → (13.5, 13.5)',
  },
  {
    id: 'lenet-conv1',
    title: 'Conv1(6) & Pool1 特征图',
    summary: '6 个 5×5 卷积核提取边缘方向等浅层基元特征，经 Tanh 激活与 2×2 平均池化降采样至 14×14',
    formulaTitle: '第一卷积池化层组 (Same Padding + Tanh)',
    formulaLatex: 'C₁ = tanh( W₁ * X + b₁ ) ∈ ℝ^{28×28×6} ,  S₂ = AvgPool₂×₂(C₁) ∈ ℝ^{14×14×6}',
    pseudoCode: [
      'conv1[c][y][x] = tanh(bias1[c] + sum_{u,v} input[y+u][x+v] * kernel1[u][v][0][c])',
      'pool1[c][py][px] = 0.25 * sum2x2(conv1[c], py*2, px*2)',
    ],
    highlightLines: [0, 1],
  },
  {
    id: 'lenet-conv2',
    title: 'Conv2(16) & Pool2 特征图',
    summary: '16 个多通道 5×5 核组合浅层笔画形成拐角、圆弧等高阶部件响应，输出 16 张 10×10 特征图',
    formulaTitle: '第二卷积池化层组 (Valid Padding + 多通道汇聚)',
    formulaLatex: 'C₃ = tanh( Σ_{i=1}^6 W₂^{(i)} * S₂^{(i)} + b₂ ) ∈ ℝ^{10×10×16} → S₄ ∈ ℝ^{5×5×16}',
  },
  {
    id: 'lenet-fc-ablation',
    title: '全连接 Softmax & 加层消融',
    summary: '400 维展平后经 120→84→10 输出类别概率；对比新增 ExtraConv(16,3×3) 后的参数与精度增益',
    formulaTitle: 'Softmax 概率分布与加层改进参数增量',
    formulaLatex: 'P(y=k|x) = exp(z_k) / Σ_j exp(z_j) ,   ΔParams = K² · C_in · C_out + C_out',
  },
];

const FEATURE_LAYERS = [
  { field: 'conv1', layer: 'c1', title: 'Conv1 · 6×28×28 边缘方向激活', label: 'C1', sizePx: 58, receptiveField: '5×5' },
  { field: 'pool1', layer: 's2', title: 'Pool1 · 6×14×14 平均池化', label: 'P1', sizePx: 62, receptiveField: '6×6',
    summary: '28×28×6 (4,704) → 14×14×6 (1,176) · 空间压缩 75%' },
  { field: 'conv2', layer: 'c3', title: 'Conv2 · 16×10×10 局部部件组合', label: 'C3', sizePx: 38, receptiveField: '14×14' },
  { field: 'pool2', layer: 's4', title: 'Pool2 · 16×5×5 平均池化', label: 'P2', sizePx: 46, receptiveField: '16×16',
    summary: '16×5×5 → Flatten 400 维' },
] as const;

function strongestIndices(values: number[]) {
  return values.map((_, index) => index)
    .sort((a, b) => Math.abs(values[b]) - Math.abs(values[a]))
    .slice(0, 5);
}

const DenseActivationMatrix: React.FC<React.PropsWithChildren<{ layer: 'FC1' | 'FC2'; values: number[] }>> =
  ({ layer, values, children }) => {
    const columns = 12;
    const rows = values.length / columns;
    return (
      <div className="space-y-2.5 text-xs">
        <div className="font-bold">{layer} · {layer === 'FC1' ? '400 → 120' : '120 → 84'} · tanh 激活</div>
        <svg role="img" aria-label={`${layer} ${columns}×${rows} 双极热力矩阵`} viewBox={`0 0 ${columns * 20} ${rows * 20}`}
          className="w-full max-w-[300px] rounded-lg bg-slate-900">
          {values.map((value, index) => (
            <rect key={index} x={(index % columns) * 20 + 1} y={Math.floor(index / columns) * 20 + 1}
              width="18" height="18" rx="2" fill={value < 0 ? 'var(--sem-outlier)' : 'var(--accent-secondary)'}
              fillOpacity={Math.abs(value)}>
              <title>{layer}[{index}] = {value >= 0 ? '+' : ''}{value.toFixed(3)}</title>
            </rect>
          ))}
        </svg>
        <div className="flex flex-wrap items-center gap-3 text-[11px]">
          <span><span className="mr-1 inline-block h-2 w-2 rounded-sm" style={{ background: 'var(--sem-outlier)' }} />−1 抑制</span>
          <span>0 中性</span>
          <span><span className="mr-1 inline-block h-2 w-2 rounded-sm" style={{ background: 'var(--accent-secondary)' }} />+1 激活</span>
        </div>
        <div className="space-y-1 text-[11px]">{children}</div>
      </div>
    );
  };

const FeatureMapTile: React.FC<{
  grid: number[][];
  label: string;
  sizePx?: number;
  interactive?: boolean;
  highlight?: { row: number; col: number } | null;
  onCellPick?: (row: number, col: number, value: number) => void;
}> = ({ grid, label, sizePx = 68, interactive = false, highlight = null, onCellPick }) => {
  const ref = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const h = grid.length;
    const w = grid[0]?.length ?? 1;
    c.width = w;
    c.height = h;
    const ctx = c.getContext('2d');
    if (!ctx) return;

    const img = ctx.createImageData(w, h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        // tanh 激活值在 [-1, 1]，正激活用亮青白，负抑制用深靛蓝
        const v = grid[y][x];
        const o = (y * w + x) * 4;
        if (v >= 0) {
          const t = Math.min(1, v);
          img.data[o] = Math.round(17 + t * 86);
          img.data[o + 1] = Math.round(24 + t * 218);
          img.data[o + 2] = Math.round(48 + t * 207);
        } else {
          const t = Math.min(1, -v);
          img.data[o] = Math.round(17 + t * 185);
          img.data[o + 1] = Math.round(20);
          img.data[o + 2] = Math.round(48 + t * 90);
        }
        img.data[o + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);

    // 悬停/选中单元十字高亮（原生像素坐标，随画布等比缩放显示）
    if (highlight && highlight.row >= 0 && highlight.col >= 0) {
      ctx.save();
      ctx.strokeStyle = '#FDE047';
      ctx.lineWidth = 1;
      ctx.strokeRect(highlight.col + 0.5, highlight.row + 0.5, 1, 1);
      ctx.strokeStyle = 'rgba(253, 224, 71, 0.5)';
      ctx.beginPath();
      ctx.moveTo(0, highlight.row + 0.5);
      ctx.lineTo(w, highlight.row + 0.5);
      ctx.moveTo(highlight.col + 0.5, 0);
      ctx.lineTo(highlight.col + 0.5, h);
      ctx.stroke();
      ctx.restore();
    }
  }, [grid, highlight]);

  const pick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!interactive) return;
    const c = ref.current;
    if (!c) return;
    const rect = c.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const h = grid.length;
    const w = grid[0]?.length ?? 1;
    const col = Math.max(0, Math.min(w - 1, Math.floor(((e.clientX - rect.left) / rect.width) * w)));
    const row = Math.max(0, Math.min(h - 1, Math.floor(((e.clientY - rect.top) / rect.height) * h)));
    onCellPick?.(row, col, grid[row][col]);
  };

  return (
    <div className="flex flex-col items-center gap-1">
      <canvas
        ref={ref}
        onMouseMove={interactive ? pick : undefined}
        onClick={interactive ? pick : undefined}
        style={{
          width: sizePx,
          height: sizePx,
          imageRendering: 'pixelated',
          cursor: interactive ? 'crosshair' : undefined,
        }}
        className="rounded-md border border-slate-500/40 shadow-sm"
      />
      <span className="mono text-[10px] opacity-80">{label}</span>
    </div>
  );
};

const InputRFOverlay: React.FC<{
  grid: number[][];
  rect: ReceptiveFieldRect | null;
}> = ({ grid, rect }) => {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const n = 28;
    c.width = n;
    c.height = n;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    const img = ctx.createImageData(n, n);
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        const v = Math.max(0, Math.min(1, grid[y]?.[x] ?? 0));
        const o = (y * n + x) * 4;
        img.data[o] = img.data[o + 1] = img.data[o + 2] = Math.round(v * 255);
        img.data[o + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);

    if (rect) {
      ctx.save();
      ctx.imageSmoothingEnabled = false;
      ctx.setLineDash([1.5, 1]);
      ctx.strokeStyle = '#FDE047';
      ctx.lineWidth = 1;
      ctx.strokeRect(
        rect.clampedX1 + 0.5,
        rect.clampedY1 + 0.5,
        rect.clampedX2 - rect.clampedX1 + 1,
        rect.clampedY2 - rect.clampedY1 + 1,
      );
      ctx.setLineDash([]);
      const cx = (rect.clampedX1 + rect.clampedX2) / 2;
      const cy = (rect.clampedY1 + rect.clampedY2) / 2;
      ctx.strokeStyle = '#22D3EE';
      ctx.beginPath();
      ctx.moveTo(cx - 2, cy);
      ctx.lineTo(cx + 2, cy);
      ctx.moveTo(cx, cy - 2);
      ctx.lineTo(cx, cy + 2);
      ctx.stroke();
      ctx.restore();
    }
  }, [grid, rect]);

  return (
    <div className="flex flex-col items-center gap-1">
      <canvas
        ref={ref}
        style={{ width: 140, height: 140, imageRendering: 'pixelated' }}
        className="rounded-md border border-slate-500/50 shadow"
      />
      <span className="mono text-[10px] opacity-80">输入 28×28 · 感受野反投</span>
    </div>
  );
};

export const LeNetStudioLab: React.FC = () => {
  const [step, setStep] = useState(1);
  const [activeLayerIdx, setActiveLayerIdx] = useState(1);
  const [weights, setWeights] = useState<LeNetWeightsJson | null>(null);
  const [meta, setMeta] = useState<LeNetMetaAsset | null>(null);

  const [activeGrid28, setActiveGrid28] = useState<number[][]>(() =>
    Array.from({ length: 28 }, () => Array(28).fill(0)),
  );
  const [selectedPreset, setSelectedPreset] = useState<number | 'hand' | 'photo'>(8);
  const [archTab, setArchTab] = useState<'LeNet' | 'LeNet_ExtraConv'>('LeNet_ExtraConv');
  const [darkSlot, setDarkSlot] = useState(true);
  // 悬停/点击特征图单元时，反向联动到 28×28 输入的感受野选中态
  const [rfSel, setRfSel] = useState<
    | { layer: LeNetFeatureLayer; row: number; col: number; channel: number; value: number }
    | null
  >(null);

  const padRef = useRef<HTMLCanvasElement | null>(null);
  const isDrawingRef = useRef(false);
  const lastPtRef = useRef<{ x: number; y: number } | null>(null);

  const assetNotice = useLabResource('LeNet 权重或实验数据', () => Promise.all([
    loadJsonAsset<LeNetWeightsJson>('models/lenet5-weights.json'),
    loadJsonAsset<LeNetMetaAsset>('data/m2-classify/lenet/lenet_meta.json'),
  ]), ([w, m]) => {
    setWeights(w);
    setMeta(m);
    const sample8 = m.mnistSamples.find((s) => s.digit === 8) ?? m.mnistSamples[0];
    if (sample8) {
      setActiveGrid28(sample8.pixels28x28);
      paintGridToPad(sample8.pixels28x28);
    }
  }, []);

  const paintGridToPad = (grid28: number[][]) => {
    const pad = padRef.current;
    if (!pad) return;
    const ctx = pad.getContext('2d');
    if (!ctx) return;

    const tmp = document.createElement('canvas');
    tmp.width = 28;
    tmp.height = 28;
    const tCtx = tmp.getContext('2d');
    if (!tCtx) return;
    const id = tCtx.createImageData(28, 28);
    let maxV = 0;
    for (const r of grid28) for (const v of r) if (v > maxV) maxV = v;
    const mul = maxV <= 1.5 ? 255 : 1;

    for (let r = 0; r < 28; r++) {
      for (let c = 0; c < 28; c++) {
        const val = Math.round(grid28[r][c] * mul);
        const o = (r * 28 + c) * 4;
        id.data[o] = val;
        id.data[o + 1] = val;
        id.data[o + 2] = val;
        id.data[o + 3] = 255;
      }
    }
    tCtx.putImageData(id, 0, 0);

    ctx.fillStyle = '#090D1A';
    ctx.fillRect(0, 0, pad.width, pad.height);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(tmp, 0, 0, pad.width, pad.height);
  };

  const syncPadToInference = () => {
    const pad = padRef.current;
    if (!pad) return;
    const small = document.createElement('canvas');
    small.width = 56;
    small.height = 56;
    const sCtx = small.getContext('2d');
    if (!sCtx) return;
    sCtx.drawImage(pad, 0, 0, 56, 56);
    const data = sCtx.getImageData(0, 0, 56, 56).data;
    const raw56: number[][] = Array.from({ length: 56 }, (_, r) =>
      Array.from({ length: 56 }, (__, c) => data[(r * 56 + c) * 4]),
    );
    const centered28 = normalizeHandwrittenTo28x28(raw56);
    setActiveGrid28(centered28);
  };

  const clearPad = () => {
    const pad = padRef.current;
    if (pad) {
      const ctx = pad.getContext('2d');
      if (ctx) {
        ctx.fillStyle = '#090D1A';
        ctx.fillRect(0, 0, pad.width, pad.height);
      }
    }
    setSelectedPreset('hand');
    setActiveGrid28(Array.from({ length: 28 }, () => Array(28).fill(0)));
  };

  const imageNotice = useLabResource('手写照片', selectedPreset === 'photo'
    ? () => loadImageAsImageData('data/m2-classify/lenet/handwritten.jpg', 84) : null, (img) => {
    // 纸面手写照片为白底黑字，自动检测背景亮度并反相为黑底白字
    const cornerAvg =
      (img.data[0] +
        img.data[(img.width - 1) * 4] +
        img.data[(img.height - 1) * img.width * 4]) /
      3;
    const invert = cornerAvg > 128;
    const raw: number[][] = Array.from({ length: img.height }, (_, r) =>
      Array.from({ length: img.width }, (__, c) => {
        const o = (r * img.width + c) * 4;
        const g = 0.299 * img.data[o] + 0.587 * img.data[o + 1] + 0.114 * img.data[o + 2];
        const v = invert ? 255 - g : g;
        return v > 65 ? v : 0;
      }),
    );
    const norm28 = normalizeHandwrittenTo28x28(raw);
    setActiveGrid28(norm28);
    paintGridToPad(norm28);
  }, [selectedPreset]);

  const getPadCoords = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const pad = padRef.current!;
    const rect = pad.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * pad.width,
      y: ((e.clientY - rect.top) / rect.height) * pad.height,
    };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const pad = padRef.current;
    if (!pad) return;
    if (selectedPreset !== 'hand') {
      // 从预设样图切换为手写时自动清空画板方便直接书写
      const ctx = pad.getContext('2d');
      if (ctx) {
        ctx.fillStyle = '#090D1A';
        ctx.fillRect(0, 0, pad.width, pad.height);
      }
      setSelectedPreset('hand');
    }
    isDrawingRef.current = true;
    pad.setPointerCapture(e.pointerId);
    const pt = getPadCoords(e);
    lastPtRef.current = pt;

    const ctx = pad.getContext('2d');
    if (ctx) {
      ctx.fillStyle = '#FFFFFF';
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 9, 0, Math.PI * 2);
      ctx.fill();
    }
    syncPadToInference();
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!isDrawingRef.current || !padRef.current || !lastPtRef.current) return;
    const ctx = padRef.current.getContext('2d');
    if (!ctx) return;
    const pt = getPadCoords(e);
    ctx.strokeStyle = '#FFFFFF';
    ctx.lineWidth = 18;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    ctx.moveTo(lastPtRef.current.x, lastPtRef.current.y);
    ctx.lineTo(pt.x, pt.y);
    ctx.stroke();
    lastPtRef.current = pt;
    syncPadToInference();
  };

  const handlePointerUp = () => {
    isDrawingRef.current = false;
    lastPtRef.current = null;
  };

  const inference = useMemo(() => {
    if (!weights) return null;
    return runLeNetForward(activeGrid28, weights);
  }, [activeGrid28, weights]);

  // 当前选中特征单元 → 输入 28×28 感受野矩形
  const rfRect = rfSel
    ? mapFeatureCellToInputReceptiveField(rfSel.layer, rfSel.row, rfSel.col)
    : null;

  const base = meta?.ablationSummary.find(row => row.network === 'LeNet');
  const extra = meta?.ablationSummary.find(row => row.network === 'LeNet_ExtraConv');
  const selectedArch = archTab === 'LeNet' ? base : extra;
  const parameters = (row?: LeNetMetaAsset['ablationSummary'][number]) =>
    row ? Number(row.parameters).toLocaleString('en-US') : '—';
  const delta = base && extra ? Number(extra.parameters) - Number(base.parameters) : null;
  const comparison = base && extra && delta != null
    ? `加层参数变化 ${delta.toLocaleString('en-US', { signDisplay: 'exceptZero' })}，平均错分样本 ${Number(base.errors_mean).toFixed(1)} → ${Number(extra.errors_mean).toFixed(1)}`
    : '等待加层实验数据';
  const ablationChartOption = useMemo(() => {
    const hBase = meta?.seed42Histories?.LeNet ?? [];
    const hExtra = meta?.seed42Histories?.LeNet_ExtraConv ?? [];
    return {
      tooltip: { trigger: 'axis' },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { left: 48, right: 24, top: 32, bottom: 26 },
      xAxis: {
        type: 'category',
        data: hBase.map(row => `Epoch ${row.epoch}`),
      },
      yAxis: { type: 'value', name: 'Val Acc (%)', scale: true },
      series: [
        {
          name: `原版 LeNet-5 (${parameters(base)} 参数)`,
          type: 'line',
          smooth: true,
          data: hBase.map((r) => Number((r.val_accuracy * 100).toFixed(2))),
          itemStyle: { color: '#06B6D4' },
        },
        {
          name: `加层 LeNet_ExtraConv (${parameters(extra)} 参数)`,
          type: 'line',
          smooth: true,
          lineStyle: { width: 3 },
          data: hExtra.map((r) => Number((r.val_accuracy * 100).toFixed(2))),
          itemStyle: { color: '#4F46E5' },
        },
      ],
    };
  }, [meta, base, extra]);

  const activeStep = STEPS[step];
  const featureLayer = activeLayerIdx >= 1 && activeLayerIdx <= 4 ? FEATURE_LAYERS[activeLayerIdx - 1] : null;

  const handleMacroStepChange = (index: number) => {
    setStep(index);
    setActiveLayerIdx([0, 1, 3, 7][index] ?? 0);
    setRfSel(null);
  };

  const handleLayerSelect = (index: number) => {
    setActiveLayerIdx(index);
    setStep([0, 1, 1, 2, 2, 3, 3, 3][index] ?? 0);
    setRfSel(null);
  };

  return (
    <AlgorithmWorkbench
      resourceNotice={<>{assetNotice}{imageNotice}</>}
      title="LeNet-5 手写数字实时白盒推理台"
      subtitle="加载真实训练权重在浏览器端毫秒级执行前向传播，同步透视 Conv1(6) / Conv2(16) 全通道激活热力图与加层消融改进"
      engine="L2"
      steps={STEPS}
      currentStep={step}
      onStepChange={handleMacroStepChange}
      flowchartSlot={
        <AlgorithmFlowchartPanel
          spec={LENET_FLOWCHART}
          currentStep={step}
          onStepChange={handleMacroStepChange}
          liveMetrics={{
            draw: '28×28',
            sm: inference ? `Pred=${inference.predictedDigit}` : undefined,
            out: inference ? `${(inference.confidence * 100).toFixed(1)}%` : undefined,
          }}
        />
      }
      onReset={clearPad}
      enableMacroTour
      toolbarExtra={
        <div className="flex flex-wrap items-center gap-1">
          <span className="mr-1 text-xs font-semibold" style={{ color: 'var(--text-muted)' }}>
            MNIST 预设:
          </span>
          {meta?.mnistSamples.map((s) => (
            <button
              key={s.digit}
              type="button"
              onClick={() => {
                setSelectedPreset(s.digit);
                setActiveGrid28(s.pixels28x28);
                paintGridToPad(s.pixels28x28);
              }}
              className="mono h-7 w-7 cursor-pointer rounded-full border text-xs font-bold transition-all"
              style={
                selectedPreset === s.digit
                  ? {
                      background: 'var(--accent-primary)',
                      color: '#fff',
                      borderColor: 'transparent',
                    }
                  : { background: 'var(--bg-surface)', borderColor: 'var(--border-subtle)' }
              }
            >
              {s.digit}
            </button>
          ))}
          <button
            type="button"
            onClick={() => setSelectedPreset('photo')}
            className="ml-1 cursor-pointer rounded-full border px-2.5 py-1 text-xs font-semibold"
            style={
              selectedPreset === 'photo'
                ? { background: 'var(--accent-secondary)', color: '#fff', borderColor: 'transparent' }
                : { background: 'var(--bg-surface)', borderColor: 'var(--border-subtle)' }
            }
          >
            实拍手写照
          </button>
        </div>
      }
      stageSlot={
        <CanvasViewport
          width={560}
          height={330}
          darkSlot={darkSlot}
          onDarkSlotChange={setDarkSlot}
          showRulers={false}
          enableAutoCanvasProbe={false}
          captionLeft="左侧手写画板支持鼠标或触屏直接书写数字（0-9），右侧特征图与预测概率毫秒级同步更新"
          captionRight={
            inference
              ? `PREDICT: #${inference.predictedDigit} (${(inference.confidence * 100).toFixed(
                  2,
                )}%) · ${inference.elapsedMs} ms`
              : '正在加载权重…'
          }
        >
          <div className="grid w-full grid-cols-1 items-center gap-5 p-1 md:grid-cols-[205px_1fr]">
            {/* 左侧 200x200 丝滑手写板 */}
            <div className="flex flex-col items-center gap-2">
              <div className="relative">
                <canvas
                  ref={padRef}
                  width={200}
                  height={200}
                  onPointerDown={handlePointerDown}
                  onPointerMove={handlePointerMove}
                  onPointerUp={handlePointerUp}
                  onPointerCancel={handlePointerUp}
                  className="cursor-crosshair touch-none rounded-xl border-2 border-indigo-400/60 shadow-lg"
                />
                <span className="mono pointer-events-none absolute top-2 left-2 rounded bg-indigo-500/30 px-1.5 py-0.5 text-[10px] text-indigo-200">
                  <PenTool className="mr-1 inline h-3 w-3" />
                  在此手写
                </span>
              </div>

              <div className="flex w-full max-w-[200px] gap-2">
                <button
                  type="button"
                  onClick={clearPad}
                  className="flex flex-1 cursor-pointer items-center justify-center gap-1 rounded-lg border px-2.5 py-1 text-xs font-semibold"
                  style={{
                    background: darkSlot ? '#1E293B' : '#FFFFFF',
                    color: darkSlot ? '#E2E8F0' : 'var(--text-primary)',
                    borderColor: 'rgba(148,163,184,0.35)',
                  }}
                >
                  <Eraser className="h-3.5 w-3.5" />
                  清空重写
                </button>
              </div>
            </div>

            {/* 右侧随步骤切换的逐层白盒张量可视化 */}
            <div
              className="min-w-0 rounded-xl border p-3"
              style={{
                background: darkSlot ? 'rgba(15, 23, 42, 0.65)' : 'rgba(255, 255, 255, 0.88)',
                borderColor: 'rgba(148, 163, 184, 0.25)',
                color: darkSlot ? '#E2E8F0' : '#0F172A',
              }}
            >
              {inference && activeLayerIdx === 0 && (
                <div className="flex flex-col items-center gap-2 py-2">
                  <div className="text-xs font-bold">质心居中归一化后的 28×28 输入张量</div>
                  <FeatureMapTile grid={inference.input28x28} label="Input 28×28×1" sizePx={148} />
                </div>
              )}

              {inference && featureLayer && (
                <div className="flex flex-wrap items-start gap-3">
                  <div className="min-w-0 flex-1 basis-52 space-y-2.5">
                    <div className="text-xs font-bold">{featureLayer.title}</div>
                    <div className="flex flex-wrap gap-2">
                      {inference[featureLayer.field].map((grid, channel) => (
                        <FeatureMapTile
                          key={channel}
                          grid={grid}
                          label={`${featureLayer.label} #${channel + 1}`}
                          sizePx={featureLayer.sizePx}
                          interactive
                          highlight={rfSel?.layer === featureLayer.layer && rfSel.channel === channel ? rfSel : null}
                          onCellPick={(row, col, value) => setRfSel({ layer: featureLayer.layer, row, col, channel, value })}
                        />
                      ))}
                    </div>
                    {'summary' in featureLayer && (
                      <div className="mono rounded-lg border border-indigo-400/30 px-2.5 py-1.5 text-[11px]">
                        {featureLayer.summary}
                      </div>
                    )}
                  </div>
                  <div className="flex flex-col items-center gap-2 rounded-xl border border-slate-400/30 p-2.5">
                    <span className="mono text-[10.5px]">输入感受野 · {featureLayer.receptiveField}</span>
                    <InputRFOverlay grid={inference.input28x28} rect={rfRect} />
                    {rfSel && rfRect ? (
                      <div className="mono text-center text-[10.5px] leading-relaxed">
                        {rfSel.layer.toUpperCase()} ({rfSel.row},{rfSel.col}) · 通道 #{rfSel.channel + 1}
                        <br />
                        激活 {rfSel.value.toFixed(3)} · [{rfRect.x1},{rfRect.y1}]→[{rfRect.x2},{rfRect.y2}] ({rfRect.size}²)
                      </div>
                    ) : (
                      <span className="text-[10.5px] opacity-75">悬停特征图单元查看反投</span>
                    )}
                  </div>
                </div>
              )}

              {inference && activeLayerIdx === 5 && (
                <DenseActivationMatrix layer="FC1" values={inference.fc1}>
                  <div className="mono">活跃 |v| &gt; 0.5 · {inference.fc1.filter((value) => Math.abs(value) > 0.5).length}/120</div>
                  <div className="mono">L2 模长 · {Math.hypot(...inference.fc1).toFixed(3)}</div>
                  <div className="mono">响应 Top-5 · {strongestIndices(inference.fc1).map((index) => `#${index}`).join(' · ')}</div>
                </DenseActivationMatrix>
              )}

              {inference && weights && activeLayerIdx === 6 && (
                <DenseActivationMatrix layer="FC2" values={inference.fc2}>
                  <div className="mono">
                    正 {(inference.fc2.filter((value) => value > 0).length / 84 * 100).toFixed(1)}% ·
                    负 {(inference.fc2.filter((value) => value < 0).length / 84 * 100).toFixed(1)}%
                  </div>
                  <div className="mono">
                    数字 {inference.predictedDigit} · |连接权重| Top-5 · {strongestIndices(
                      weights.layers.fc3.kernel.map((row) => row[inference.predictedDigit]),
                    ).map((index) => `#${index} (${weights.layers.fc3.kernel[index][inference.predictedDigit].toFixed(3)})`).join(' · ')}
                  </div>
                  <div className="mono">400 维空间特征 → 120 → 84 维紧致表征</div>
                </DenseActivationMatrix>
              )}

              {activeLayerIdx === 7 && (
                <div className="space-y-2.5">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-bold">网络结构拓扑对比（原版 vs 加层改进版）</span>
                    <div className="flex gap-1">
                      {(['LeNet', 'LeNet_ExtraConv'] as const).map((v) => (
                        <button
                          key={v}
                          type="button"
                          onClick={() => setArchTab(v)}
                          className="cursor-pointer rounded-full px-2.5 py-0.5 text-[11px] font-semibold"
                          style={
                            archTab === v
                              ? { background: '#4F46E5', color: '#fff' }
                              : { background: 'rgba(148,163,184,0.2)' }
                          }
                        >
                          {v === 'LeNet' ? '原版 LeNet' : '加层 ExtraConv'}
                        </button>
                      ))}
                    </div>
                  </div>

                  <svg viewBox="0 0 430 92" className="w-full">
                    {[
                      { x: 6, w: 46, t: 'Input', s: '28×28' },
                      { x: 60, w: 50, t: 'Conv1', s: '28×28×6' },
                      { x: 118, w: 46, t: 'Pool1', s: '14×14×6' },
                      { x: 172, w: 52, t: 'Conv2', s: '10×10×16' },
                      ...(archTab === 'LeNet_ExtraConv'
                        ? [{ x: 232, w: 62, t: '+ExtraConv', s: '3×3×16', hi: true }]
                        : []),
                      { x: archTab === 'LeNet_ExtraConv' ? 302 : 242, w: 46, t: 'Pool2', s: '5×5×16' },
                      { x: archTab === 'LeNet_ExtraConv' ? 356 : 306, w: 68, t: 'FC 120→10', s: 'Softmax' },
                    ].map((b) => (
                      <g key={b.t}>
                        <rect
                          x={b.x}
                          y={18}
                          width={b.w}
                          height={52}
                          rx={7}
                          fill={b.hi ? '#059669' : '#312E81'}
                          stroke={b.hi ? '#34D399' : '#818CF8'}
                          strokeWidth={1.4}
                        />
                        <text x={b.x + b.w / 2} y={40} textAnchor="middle" fontSize="9.5" fontWeight="700" fill="#FFF">
                          {b.t}
                        </text>
                        <text x={b.x + b.w / 2} y={56} textAnchor="middle" fontSize="8.5" fill="#C7D2FE">
                          {b.s}
                        </text>
                      </g>
                    ))}
                  </svg>

                  <div className="mono grid grid-cols-3 gap-2 text-center text-[11px]">
                    <div className="rounded-lg border border-slate-500/30 p-1.5">
                      <div className="opacity-70">总参数量</div>
                      <div className="font-bold">
                        {parameters(selectedArch)}
                      </div>
                    </div>
                    <div className="rounded-lg border border-slate-500/30 p-1.5">
                      <div className="opacity-70">参数增量</div>
                      <div className="font-bold text-cyan-400">
                        {archTab === 'LeNet' ? 'Baseline' : base && delta != null
                          ? (delta / Number(base.parameters)).toLocaleString('en-US', {
                            style: 'percent', signDisplay: 'exceptZero', minimumFractionDigits: 2,
                          }) : '—'}
                      </div>
                    </div>
                    <div className="rounded-lg border border-slate-500/30 p-1.5">
                      <div className="opacity-70">{selectedArch?.repeats ?? '—'} 次平均测试精度</div>
                      <div className="font-bold text-emerald-400">
                        {selectedArch ? `${(Number(selectedArch.test_accuracy_mean) * 100).toFixed(2)}%` : '—'}
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>
        </CanvasViewport>
      }
      controlsSlot={
        <>
          {/* 实时 Top-10 Softmax 置信度分布面板 */}
          <div className="spectral-panel space-y-2 p-3.5 text-xs">
            <div className="flex items-center justify-between font-bold">
              <span style={{ color: 'var(--text-secondary)' }}>Softmax 10 类实时预测概率</span>
              {inference && (
                <span
                  className="mono rounded-full px-2.5 py-0.5 text-xs font-extrabold text-white"
                  style={{ background: 'var(--btn-gradient)' }}
                >
                  预测数字: {inference.predictedDigit}
                </span>
              )}
            </div>

            <div className="space-y-1.5 pt-1">
              {(inference?.probs ?? Array(10).fill(0)).map((p, d) => {
                const isWinner = inference?.predictedDigit === d && p > 0.05;
                return (
                  <div key={d} className="mono flex items-center gap-2 text-[11px]">
                    <span className="w-4 font-bold">{d}</span>
                    <div className="h-2.5 flex-1 overflow-hidden rounded-full bg-slate-200/80">
                      <div
                        className="h-full rounded-full transition-all duration-150"
                        style={{
                          width: `${Math.max(1, p * 100)}%`,
                          background: isWinner ? 'var(--btn-gradient)' : '#94A3B8',
                        }}
                      />
                    </div>
                    <span
                      className="w-12 text-right font-semibold"
                      style={{ color: isWinner ? 'var(--accent-primary)' : 'var(--text-muted)' }}
                    >
                      {(p * 100).toFixed(1)}%
                    </span>
                    {activeLayerIdx === 7 && inference && (
                      <span className="w-20 text-right" style={{ color: 'var(--text-muted)' }}>z={inference.logits[d].toFixed(3)}</span>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        </>
      }
      formulaSlot={
        <FormulaCodeCard
          title={activeStep.formulaTitle ?? activeStep.title}
            description={activeStep.summary}
            formula={activeStep.formulaLatex ?? ''}
            pseudoCode={activeStep.pseudoCode}
            highlightLines={activeStep.highlightLines}
            liveSubstitution={
              rfSel && rfRect
                ? {
                    label: `${rfSel.layer.toUpperCase()} 特征单元 (${rfSel.row}, ${rfSel.col}) 反投感受野`,
                    expression: `input ⊂ [${rfRect.x1}, ${rfRect.y1}] → [${rfRect.x2}, ${rfRect.y2}]  (${rfRect.size}²)`,
                    result: `该单元 tanh 激活值 = ${rfSel.value.toFixed(3)}`,
                    verdict: `裁断至输入 [${rfRect.clampedX1},${rfRect.clampedY1}]→[${rfRect.clampedX2},${rfRect.clampedY2}]`,
                    verdictTone: 'neutral',
                  }
                : inference
                  ? {
                      label: 'Softmax 最高概率类别实时代入',
                      expression: `P(y=${inference.predictedDigit}|x) = exp(z_${inference.predictedDigit}) / Σⱼ exp(zⱼ)`,
                      result: `= ${(inference.confidence * 100).toFixed(2)}% · logit[${inference.predictedDigit}]=${inference.logits[
                        inference.predictedDigit
                      ].toFixed(3)}`,
                      verdict: `浏览器前向推理耗时 ${inference.elapsedMs} ms`,
                      verdictTone: inference.confidence > 0.6 ? 'success' : 'neutral',
                    }
                  : undefined
            }
          />
      }
      insightSlot={
        <div className="spectral-panel space-y-2.5 p-3.5 text-xs leading-relaxed">
          <div className="font-bold" style={{ color: 'var(--text-primary)' }}>
            LeNet-5 白盒推理观察要点
          </div>
          <div style={{ color: 'var(--text-secondary)' }}>
            主舞台保留 6/16 通道特征图交互：Conv1 提取笔画的水平/斜向边缘，Conv2 组合出更抽象的结构基元；
            点击任一特征单元可反投到输入 28×28 感受野。
          </div>
          <div style={{ color: 'var(--text-secondary)' }}>
            网络在浏览器端用真实权重毫秒级前向：Conv→Pool→Conv→Pool→FC→FC→Softmax。
            {comparison}。
          </div>
          <div
            className="mono rounded-md px-2 py-1.5 text-[11px]"
            style={{ background: 'var(--bg-surface-alt)', color: 'var(--text-muted)' }}
          >
            {inference
              ? `预测 ${inference.predictedDigit} · 置信 ${(inference.confidence * 100).toFixed(1)}% · ${inference.elapsedMs} ms`
              : '绘制或选择手写数字后实时推理'}
          </div>
        </div>
      }
      stageFooterSlot={
        <ProcessFlowStrip
          title="LeNet-5 张量流分镜胶片带（浏览器实时前向）"
          compact
          currentStep={activeLayerIdx}
          onStepSelect={handleLayerSelect}
          nodes={[
            { id: 'input', title: '输入', inputLabel: '手写/MNIST', outputLabel: '1×28×28' },
            { id: 'c1', title: 'Conv1', inputLabel: '1×28×28', outputLabel: '6×28×28' },
            { id: 's2', title: 'Pool1', inputLabel: '6×28×28', outputLabel: '6×14×14' },
            { id: 'c3', title: 'Conv2', inputLabel: '6×14×14', outputLabel: '16×10×10' },
            { id: 's4', title: 'Pool2', inputLabel: '16×10×10', outputLabel: '16×5×5' },
            { id: 'fc1', title: 'FC1', inputLabel: '400', outputLabel: '120' },
            { id: 'fc2', title: 'FC2', inputLabel: '120', outputLabel: '84' },
            {
              id: 'softmax',
              title: 'Softmax',
              inputLabel: '84→10',
              outputLabel: inference ? `#${inference.predictedDigit} (${(inference.confidence * 100).toFixed(0)}%)` : '10',
            },
          ]}
        />
      }
      bottomSlot={
        <div className="spectral-card p-5">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <div className="text-sm font-bold">
              上机 3 课后受控对比实验：原版 LeNet vs 加层 LeNet_ExtraConv 验证精度曲线
            </div>
            <span className="mono text-xs" style={{ color: 'var(--text-muted)' }}>
              {comparison}
            </span>
          </div>
          <MetricChart option={ablationChartOption} height={220} />
        </div>
      }
    />
  );
};

export default LeNetStudioLab;
