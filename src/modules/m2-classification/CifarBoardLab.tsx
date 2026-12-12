import { useLabJson } from '../../components/workbench/useLabResource';
import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { CheckCircle2, Pause, Play, XCircle } from 'lucide-react';
import { AlgorithmFlowchartPanel } from '../../components/workbench/AlgorithmFlowchartPanel';
import { AlgorithmWorkbench } from '../../components/workbench/AlgorithmWorkbench';
import { CanvasViewport } from '../../components/workbench/CanvasViewport';
import { FormulaCodeCard, type LiveSubstitutionBlock } from '../../components/workbench/FormulaCodeCard';
import { ProcessFlowStrip } from '../../components/workbench/ProcessFlowStrip';
import { SubStepScrubber, type SubStepMarker } from '../../components/workbench/SubStepScrubber';
import { MetricChart } from '../../components/charts/MetricChart';
import { resolveAssetUrl } from '../../core/assetLoader';
import type { PipelineStep } from '../../core/types';
import { RESNET_FLOWCHART } from './flowcharts';
import { ResidualGradientLab } from './ResidualGradientLab';

interface CifarSampleCard {
  testIndex: number;
  file: string;
  trueClass: string;
  predictedClass: string;
  confidence: number;
  top5: Array<{ className: string; prob: number }>;
  logits?: number[];
}

interface CifarAsset {
  network: string;
  dataset: string;
  epochs: number;
  bestEpoch: number;
  testAccuracy: number;
  top5Accuracy: number;
  testLoss: number;
  classes?: string[];
  history: Array<{ epoch: number; trainLoss: number | null; testAccuracy: number | null }>;
  samples: CifarSampleCard[];
}

// 参数按 CIFAR 版 ResNet-18 的无偏置卷积、可训练 BN 与含偏置分类层计数。
const RESNET_LAYER_SPECS = [
  { id: 'in', title: '输入', short: '输入', inShape: '32×32 RGB', outShape: '3×32×32', spatialSize: 32, channels: 3, stride: '—', shortcutType: '无', params: 0, paramsText: '无可训练参数', roleDesc: '将 CIFAR-100 的 RGB 样本组织为三通道输入张量。' },
  { id: 'stem', title: 'Stem 3×3', short: 'Stem', inShape: '3×32×32', outShape: '64×32×32', spatialSize: 32, channels: 64, stride: '1', shortcutType: '无', params: 1856, paramsText: '1,856', roleDesc: '提取低层边缘与纹理，保留 32×32 空间分辨率。' },
  { id: 'r1', title: 'R1 · Residual×2', short: 'R1', inShape: '64×32×32', outShape: '64×32×32', spatialSize: 32, channels: 64, stride: '1', shortcutType: '恒等 +x', params: 147968, paramsText: '147,968', roleDesc: '以两个恒等残差块深化纹理特征，保持空间尺寸与通道数。' },
  { id: 'r2', title: 'R2 · Residual×2', short: 'R2', inShape: '64×32×32', outShape: '128×16×16', spatialSize: 16, channels: 128, stride: '首块 2，后续 1', shortcutType: '首块 1×1 投影降采样，后续恒等', params: 525568, paramsText: '525,568', roleDesc: '压缩空间网格并扩展通道，以组合局部结构。' },
  { id: 'r3', title: 'R3 · Residual×2', short: 'R3', inShape: '128×16×16', outShape: '256×8×8', spatialSize: 8, channels: 256, stride: '首块 2，后续 1', shortcutType: '首块 1×1 投影降采样，后续恒等', params: 2099712, paramsText: '2,099,712', roleDesc: '扩大感受野，组合更复杂的部件与形状。' },
  { id: 'r4', title: 'R4 · Residual×2', short: 'R4', inShape: '256×8×8', outShape: '512×4×4', spatialSize: 4, channels: 512, stride: '首块 2，后续 1', shortcutType: '首块 1×1 投影降采样，后续恒等', params: 8393728, paramsText: '8,393,728', roleDesc: '以低分辨率的高通道特征表征全局类别语义。' },
  { id: 'gap', title: '全局平均池化', short: 'GAP', inShape: '512×4×4', outShape: '512×1×1', spatialSize: 1, channels: 512, stride: '全局 4×4', shortcutType: '无', params: 0, paramsText: '无可训练参数', roleDesc: '对每个通道的 4×4 网格取平均，汇总为 512 维向量。' },
  { id: 'fc', title: '分类', short: 'FC', inShape: '512', outShape: '100', spatialSize: 1, channels: 100, stride: '—', shortcutType: '无', params: 51300, paramsText: '51,300', roleDesc: '将 512 维向量线性映射为 100 类 logits，再经 Softmax 得到概率。' },
] as const;
const RESNET_PARAMS = RESNET_LAYER_SPECS.reduce((sum, layer) => sum + layer.params, 0);
const LR_MILESTONES = [60, 120, 160];
const REPLAY_SPEEDS = [0.5, 1, 2];
const STAGE_LABELS = ['梯度沙盒', '训练回放', '样本剖析'];
const SAMPLE_FILTERS = [
  { id: 'all', label: '全部' },
  { id: 'correct', label: '仅看答对' },
  { id: 'wrong', label: '仅看答错（混淆样本）' },
] as const;
type SampleFilter = (typeof SAMPLE_FILTERS)[number]['id'];

const isCorrectSample = (sample: CifarSampleCard) => sample.trueClass === sample.predictedClass;
const matchesFilter = (sample: CifarSampleCard, filter: SampleFilter) =>
  filter === 'all' || isCorrectSample(sample) === (filter === 'correct');
const formatAccuracy = (value: number) => `${(value * 100).toFixed(2)}%`;
// 逐轮日志没有学习率字段，按原训练脚本的默认 SGD 配置推算。
const lrAtEpoch = (epoch: number) => (0.1 * 0.2 ** LR_MILESTONES.filter((milestone) => milestone <= epoch).length).toPrecision(1);

function buildSteps(epochs: number | string, bestEp: number | string, sampleCount: number | string, scores: string): PipelineStep[] {
  return [
    {
      id: 'resnet-skip',
      title: 'ResNet-18 残差恒等映射',
      summary: '针对 32×32 小分辨率图像定制首层 3×3 Conv (无首层 MaxPool)，通过恒等快捷连接缓解梯度退化',
      formulaTitle: '残差学习基本单元 (Residual Block)',
      formulaLatex: 'y = F(x, {W_i}) + x ,   ∂L/∂x = ∂L/∂y · (1 + ∂F/∂x)',
    },
    {
      id: 'epochs',
      title: `${epochs} 轮学习率衰减与最佳点`,
      summary: `查看 ${epochs} 轮训练损失与测试集 Top-1 准确率，最佳权重来自第 ${bestEp} 轮。`,
      formulaTitle: '交叉熵损失与 MultiStepLR 阶梯衰减',
      formulaLatex: `Best Checkpoint @ Epoch ${bestEp} · ${scores}`,
    },
    {
      id: 'sample-top5',
      title: `${sampleCount} 张真实测试样本 Top-5 剖析`,
      summary: '点击任意真实测试图像，查看正确高置信案例与细粒度相似物种（如 seal vs otter）混淆原因',
      formulaTitle: 'Top-k 分类评价准则',
      formulaLatex: 'Correct@Top-5  iff  y_true ∈ argsort_5( Softmax(z_1..z_100) )',
    },
  ];
}

export const CifarBoardLab: React.FC = () => {
  const [step, setStep] = useState(2);
  const [selectedLayerIdx, setSelectedLayerIdx] = useState(7);
  const [hoveredLayerIdx, setHoveredLayerIdx] = useState<number | null>(null);
  const [asset, setAsset] = useState<CifarAsset | null>(null);
  const [selectedTestIndex, setSelectedTestIndex] = useState<number | null>(null);
  const [sampleFilter, setSampleFilter] = useState<SampleFilter>('all');
  const [temperature, setTemperature] = useState(1);
  const [darkSlot, setDarkSlot] = useState(false);
  const [cursorIdx, setCursorIdx] = useState<number | null>(null);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [depth, setDepth] = useState(18);
  const [alpha, setAlpha] = useState(0.5);
  const [shortcut, setShortcut] = useState(true);

  const assetNotice = useLabJson<CifarAsset>('data/m2-classify/cifar100.json', setAsset);

  const samples = asset?.samples ?? [];
  const visibleSamples = samples.filter((sample) => matchesFilter(sample, sampleFilter));
  const selectedSample = visibleSamples.find((sample) => sample.testIndex === selectedTestIndex) ?? visibleSamples[0];
  const predictedClass = selectedSample?.predictedClass;
  const sampleCorrect = selectedSample && isCorrectSample(selectedSample);
  const classes = asset?.classes;
  const logits = selectedSample?.logits;
  const hasLogits = !!classes?.length && logits?.length === classes.length;
  const top5 = useMemo(() => {
    if (!hasLogits || !classes || !logits) return selectedSample?.top5 ?? [];
    const maxLogit = Math.max(...logits);
    const weights = logits.map((logit) => Math.exp((logit - maxLogit) / temperature));
    const total = weights.reduce((sum, weight) => sum + weight, 0);
    return classes.map((className, index) => ({ className, prob: weights[index] / total }))
      .sort((a, b) => b.prob - a.prob)
      .slice(0, 5);
  }, [classes, hasLogits, logits, selectedSample, temperature]);
  const confidence = hasLogits ? top5[0]?.prob : selectedSample?.confidence;

  const probeLayerIdx = hoveredLayerIdx ?? selectedLayerIdx;
  const selectedLayer = RESNET_LAYER_SPECS[probeLayerIdx];
  const parameterShare = selectedLayer.params * 100 / RESNET_PARAMS;
  const handleStepChange = useCallback((index: number) => {
    if (index === step) return;
    setStep(index);
    setSelectedLayerIdx(index === 0 ? 2 : index === 1 ? 4 : 7);
    setHoveredLayerIdx(null);
    setPlaying(false);
  }, [step]);

  const hist = asset?.history ?? [];
  const epochs = asset?.epochs ?? '—';
  const bestEp = asset?.bestEpoch ?? '—';
  const sampleCount = asset?.samples.length ?? '—';
  const bestAccuracy = asset ? formatAccuracy(asset.testAccuracy) : '—';
  const top5Accuracy = asset ? formatAccuracy(asset.top5Accuracy) : '—';
  const scores = `Top-1 ${bestAccuracy} · Top-5 ${top5Accuracy}`;
  const steps = buildSteps(epochs, bestEp, sampleCount, scores);
  const bestIdx = Math.max(
    0,
    hist.findIndex((h) => h.epoch === bestEp),
  );
  const safeCursorIdx = Math.min(cursorIdx ?? bestIdx, Math.max(0, hist.length - 1));
  const cursorRow = hist[safeCursorIdx] ?? null;
  const cursorAccuracy = cursorRow?.testAccuracy != null ? formatAccuracy(cursorRow.testAccuracy) : '—';
  const cursorMilestone = !!cursorRow && LR_MILESTONES.includes(cursorRow.epoch);
  const previousAccuracy = hist[safeCursorIdx - 1]?.testAccuracy;
  const milestoneChange = cursorMilestone && cursorRow.testAccuracy != null && previousAccuracy != null
    ? (cursorRow.testAccuracy - previousAccuracy) * 100
    : null;

  const toggleReplay = () => {
    if (playing) {
      setPlaying(false);
      return;
    }
    if (hist.length < 2) return;
    if (cursorIdx === null || safeCursorIdx === hist.length - 1) setCursorIdx(0);
    setPlaying(true);
  };

  useEffect(() => {
    if (!playing || step !== 1 || !cursorRow || safeCursorIdx >= hist.length - 1) return;
    const holdMs = cursorRow.epoch === bestEp ? 700 : cursorMilestone ? 400 : 80;
    const timer = window.setTimeout(() => {
      const next = safeCursorIdx + 1;
      setCursorIdx(next);
      if (next === hist.length - 1) setPlaying(false);
    }, holdMs / speed);
    return () => window.clearTimeout(timer);
  }, [bestEp, cursorMilestone, cursorRow, hist.length, playing, safeCursorIdx, speed, step]);

  const seekTo = (index: number | null) => {
    setPlaying(false);
    setCursorIdx(index);
  };

  const changeFilter = (filter: SampleFilter) => {
    setSampleFilter(filter);
    setSelectedTestIndex(selectedSample && matchesFilter(selectedSample, filter)
      ? selectedSample.testIndex
      : samples.find((sample) => matchesFilter(sample, filter))?.testIndex ?? null);
  };

  const curveOption = useMemo(() => {
    const histData = asset?.history ?? [];
    const bestRow = histData.find((h) => h.epoch === bestEp);
    const cursorEpoch = histData[safeCursorIdx]?.epoch;
    const milestoneLines = LR_MILESTONES.filter((epoch) => histData.some((row) => row.epoch === epoch))
      .map((epoch) => ({
        name: `LR ↓ ${epoch}`,
        xAxis: String(epoch),
        label: { position: 'insideEndTop', color: '#0369a1' },
        lineStyle: { color: '#93c5fd', type: 'dashed' },
      }));

    return {
      animation: false,
      tooltip: { trigger: 'axis' },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { left: 48, right: 48, top: 34, bottom: 28 },
      xAxis: {
        type: 'category',
        data: histData.map((h) => `${h.epoch}`),
        boundaryGap: false,
      },
      yAxis: [
        { type: 'value', name: 'Test Acc (%)', min: 0, max: 100 },
        { type: 'value', name: 'Train Loss', min: 0 },
      ],
      series: [
        {
          name: 'Test Top-1 Accuracy (%)',
          type: 'line',
          showSymbol: false,
          lineStyle: { width: 2.4 },
          itemStyle: { color: '#4F46E5' },
          data: histData.map((h) =>
            h.testAccuracy !== null ? Number((h.testAccuracy * 100).toFixed(2)) : null,
          ),
          markPoint: bestRow?.testAccuracy != null
            ? {
                data: [
                  {
                    name: '最佳权重',
                    coord: [
                      `${bestEp}`,
                      bestRow.testAccuracy * 100,
                    ],
                    value: bestAccuracy,
                    symbolSize: 24,
                    label: { position: 'left', fontSize: 10 },
                    itemStyle: { color: '#059669' },
                  },
                ],
              }
            : undefined,
          markLine:
            cursorEpoch != null
              ? {
                  symbol: 'none',
                  silent: true,
                  label: { formatter: '{b}', fontSize: 10 },
                  data: [...milestoneLines, {
                    name: `第 ${cursorEpoch} 轮`, xAxis: `${cursorEpoch}`,
                    label: { position: 'insideStartTop', color: '#92400e' },
                    lineStyle: { color: '#d97706', width: 1.5 },
                  }],
                }
              : undefined,
        },
        {
          name: 'Train Loss',
          type: 'line',
          yAxisIndex: 1,
          showSymbol: false,
          lineStyle: { width: 1.8, type: 'dashed' },
          itemStyle: { color: '#06B6D4' },
          data: histData.map((h) => h.trainLoss),
        },
      ],
    };
  }, [asset, bestAccuracy, bestEp, safeCursorIdx]);

  const activeStep = steps[step];

  // 各步骤「真实数值实时代入」块
  const cifarLive: LiveSubstitutionBlock | undefined =
    step === 1 && cursorRow
      ? {
          label: `训练过程游标 · Epoch ${cursorRow.epoch}`,
          expression: `TrainLoss=${cursorRow.trainLoss?.toFixed(4) ?? '—'} , TestAcc=${cursorAccuracy}`,
          result: `脚本学习率 (MultiStepLR) = ${lrAtEpoch(cursorRow.epoch)}`,
          verdict:
            cursorRow.epoch === bestEp ? `最佳权重复测 ${bestAccuracy}` : '里程碑衰减 @ 60 / 120 / 160',
          verdictTone: cursorRow.epoch === bestEp ? 'success' : 'neutral',
        }
      : step === 2 && selectedSample
        ? {
            label: `测试样本 #${selectedSample.testIndex} 的 Top-1 判定`,
            expression: `argmax_c Softmax(z₁..z₁₀₀ / T) = ${selectedSample.predictedClass}`,
            result: `置信度 ${((confidence ?? 0) * 100).toFixed(1)}% · 真实标签 ${
              selectedSample.trueClass
            }`,
            verdict: sampleCorrect ? '判定：Top-1 正确' : '判定：Top-1 混淆',
            verdictTone: sampleCorrect ? 'success' : 'danger',
          }
        : step === 0
          ? {
              label: shortcut ? 'ResNet 残差恒等映射' : '普通深层网络',
              expression: shortcut ? '∂L/∂x = ∂L/∂y · (1 + ∂F/∂x)' : '∂L/∂x = ∂L/∂y · ∏ᵢ ∂fᵢ/∂x',
              result: `深度 L = ${depth} · 单层梯度系数 α = ${alpha.toFixed(2)}`,
              verdict: shortcut ? '完整残差块的梯度系数为 1 + α²' : '普通网络的梯度逐层乘以 α',
              verdictTone: shortcut ? 'success' : 'neutral',
            }
          : undefined;

  return (
    <AlgorithmWorkbench
      resourceNotice={assetNotice}
      title="CIFAR-100 ResNet-18 深度分类看板"
      subtitle={`回放 ${epochs} 轮训练，查看第 ${bestEp} 轮最佳权重（${scores}）和 ${sampleCount} 张测试样本`}
      engine="L3"
      steps={steps}
      currentStep={step}
      onStepChange={handleStepChange}
      speed={speed}
      isPlaying={playing}
      onTogglePlay={step === 1 ? toggleReplay : undefined}
      toolbarExtra={step === 1 && (
        <div role="group" aria-label="训练回放倍速" className="flex items-center gap-0.5 rounded-full border px-1 py-0.5 text-xs"
          style={{ background: 'var(--bg-surface)', borderColor: 'var(--border-subtle)' }}>
          {REPLAY_SPEEDS.map((rate) => (
            <button key={rate} type="button" aria-pressed={rate === speed} onClick={() => setSpeed(rate)}
              className="mono cursor-pointer rounded-full px-2 py-1 font-semibold focus-visible:outline-2"
              style={rate === speed ? { background: 'var(--accent-primary-soft)', color: 'var(--accent-primary)' } : { color: 'var(--text-secondary)' }}>
              {rate}x
            </button>
          ))}
        </div>
      )}
      flowchartSlot={
        <AlgorithmFlowchartPanel
          spec={RESNET_FLOWCHART}
          currentStep={step}
          onStepChange={handleStepChange}
          liveMetrics={{
            train: `${epochs} Ep`,
            out: predictedClass && predictedClass.length > 8 ? `${predictedClass.slice(0, 7)}…` : predictedClass,
          }}
        />
      }
      enableMacroTour
      stageSlot={
        <div className="space-y-2.5">
          <div role="group" aria-label="CIFAR 实验步骤" className="flex flex-wrap gap-1.5">
            {STAGE_LABELS.map((label, index) => (
              <button key={label} type="button" aria-pressed={step === index} onClick={() => handleStepChange(index)}
                className="cursor-pointer rounded-full border px-2.5 py-1 text-xs font-semibold focus-visible:outline-2"
                style={{
                  borderColor: step === index ? 'var(--accent-primary)' : 'var(--border-subtle)',
                  background: step === index ? 'var(--accent-primary-soft)' : 'var(--bg-surface-solid)',
                  color: step === index ? 'var(--accent-primary)' : 'var(--text-secondary)',
                }}>
                {label}
              </button>
            ))}
          </div>
          <CanvasViewport
            width={560}
            height={330}
            darkSlot={darkSlot}
            onDarkSlotChange={setDarkSlot}
            showRulers={false}
            enableAutoCanvasProbe={false}
            captionLeft={step === 1 ? '蓝色虚线标记学习率衰减轮次，橙线表示回放游标。' : undefined}
            captionRight={step !== 0 ? `ResNet-18 · Best Epoch ${bestEp} · Top-5 ${top5Accuracy}` : undefined}
          >
            {step === 0 ? (
              <ResidualGradientLab depth={depth} alpha={alpha} shortcut={shortcut}
                onDepthChange={setDepth} onAlphaChange={setAlpha} onShortcutChange={setShortcut} />
            ) : !asset ? (
              <p role="status" className="rounded-lg bg-white px-3 py-2 text-sm text-slate-700">
                {assetNotice ? 'CIFAR-100 实验数据加载失败。' : '正在加载 CIFAR-100 实验数据…'}
              </p>
            ) : step === 1 ? (
              <div className="w-full rounded-xl bg-white/92 p-3">
                <MetricChart option={curveOption} height={280} />
              </div>
            ) : (
              <div className="w-full space-y-3">
                <div role="group" aria-label="按预测结果筛选" className="flex flex-wrap gap-1.5">
                  {SAMPLE_FILTERS.map(({ id, label }) => (
                    <button key={id} type="button" aria-pressed={sampleFilter === id} onClick={() => changeFilter(id)}
                      className="cursor-pointer rounded-full border px-2.5 py-1 text-xs font-semibold focus-visible:outline-2"
                      style={sampleFilter === id
                        ? { background: 'var(--accent-primary)', borderColor: 'var(--accent-primary)', color: '#fff' }
                        : { background: 'var(--bg-surface-solid)', borderColor: 'var(--border-subtle)', color: 'var(--text-secondary)' }}>
                      {label} <span className="mono">{samples.filter((sample) => matchesFilter(sample, id)).length}</span>
                    </button>
                  ))}
                </div>
                <div role="group" aria-label="测试样本" className="grid grid-cols-4 gap-2 p-1 xl:grid-cols-8">
                  {visibleSamples.map((item) => {
                    const isCorrect = isCorrectSample(item);
                    const isSelected = item.testIndex === selectedSample?.testIndex;
                    return (
                      <button
                        key={item.testIndex}
                        type="button"
                        aria-pressed={isSelected}
                        aria-label={`样本 ${item.testIndex} · ${item.trueClass} → ${item.predictedClass}`}
                        onClick={() => setSelectedTestIndex(item.testIndex)}
                        className="flex min-w-0 cursor-pointer flex-col items-center rounded-xl border p-1.5 transition-colors focus-visible:outline-2"
                        style={{
                          background: darkSlot ? 'rgba(30,41,59,0.8)' : '#FFFFFF',
                          borderColor: isSelected
                            ? 'var(--accent-primary)'
                            : isCorrect
                              ? 'rgba(5,150,105,0.4)'
                              : 'rgba(225,29,72,0.45)',
                          boxShadow: isSelected ? '0 0 0 1px var(--accent-primary)' : undefined,
                        }}
                      >
                        <img
                          src={resolveAssetUrl(item.file)}
                          alt={item.trueClass}
                          style={{ imageRendering: 'pixelated' }}
                          className="h-12 w-12 rounded object-cover"
                        />
                        <span
                          className="mono mt-1 max-w-full truncate text-[9.5px] font-semibold"
                          style={{
                            color: isCorrect ? 'var(--sem-inlier)' : 'var(--sem-outlier)',
                          }}
                        >
                          {item.predictedClass}
                        </span>
                      </button>
                    );
                  })}
                </div>
                {!visibleSamples.length && <p className="rounded-lg bg-white px-3 py-2 text-xs text-slate-600">当前筛选没有样本。</p>}
              </div>
            )}
          </CanvasViewport>
        </div>
      }
      controlsSlot={
        <>
          <div className="spectral-panel space-y-2.5 p-3.5 text-xs">
            <div className="flex flex-wrap justify-between gap-1 font-bold" style={{ color: 'var(--text-primary)' }}>
              <span>ResNet-18 选中层张量剖面</span>
              <span className="mono" style={{ color: 'var(--accent-primary)' }}>{selectedLayer.title}</span>
            </div>
            <div role="group" aria-label="ResNet-18 八阶段层探针" title="块高对应空间尺寸，块宽和色深对应通道数"
              onMouseLeave={() => setHoveredLayerIdx(null)} className="grid grid-cols-8 gap-px rounded-lg p-1"
              style={{ background: 'var(--bg-surface-alt)' }}>
              {RESNET_LAYER_SPECS.map((layer, index) => {
                const width = 8 + 24 * Math.log2(layer.channels) / 9;
                const height = 5 + 49 * layer.spatialSize / 32;
                const active = index === probeLayerIdx;
                return (
                  <button key={layer.id} type="button" aria-label={`探针 ${layer.short} · ${layer.outShape}`}
                    aria-pressed={index === selectedLayerIdx} title={`${layer.title} · ${layer.outShape}`}
                    onClick={() => setSelectedLayerIdx(index)} onMouseEnter={() => setHoveredLayerIdx(index)}
                    onMouseLeave={() => setHoveredLayerIdx(null)}
                    className="flex min-w-0 cursor-pointer flex-col items-center justify-end gap-1.5 rounded-md px-0.5 py-1.5 focus-visible:outline-2 focus-visible:outline-indigo-600"
                    style={{ background: active ? 'var(--accent-primary-soft)' : undefined }}>
                    <span aria-hidden="true" className="block max-w-full rounded-sm border" style={{
                      width, height,
                      background: active ? 'var(--accent-primary)' : 'var(--accent-secondary)',
                      opacity: active ? 0.9 : 0.3 + layer.channels / 1024,
                      borderColor: active ? 'var(--accent-primary)' : 'var(--border-strong)',
                    }} />
                    <span className="mono text-[10px] font-semibold" style={{ color: active ? 'var(--accent-primary)' : 'var(--text-secondary)' }}>
                      {layer.short}
                    </span>
                  </button>
                );
              })}
            </div>
            <dl className="space-y-1">
              <div className="flex flex-wrap justify-between gap-x-2"><dt>输入 → 输出</dt><dd className="mono font-semibold">{selectedLayer.inShape} → {selectedLayer.outShape}</dd></div>
              <div className="flex flex-wrap justify-between gap-x-2"><dt>输出空间尺寸 · 通道</dt>
                <dd className="mono">{selectedLayer.id === 'fc' ? '100 类 logits' : `${selectedLayer.spatialSize}×${selectedLayer.spatialSize} · ${selectedLayer.channels}`}</dd>
              </div>
              <div className="flex flex-wrap justify-between gap-x-2"><dt>步长</dt><dd>{selectedLayer.stride}</dd></div>
              <div className="flex flex-wrap justify-between gap-x-2"><dt>跳跃连接</dt><dd>{selectedLayer.shortcutType}</dd></div>
              <div className="flex flex-wrap justify-between gap-x-2"><dt>参数量 · 全网占比</dt>
                <dd className="mono">{selectedLayer.paramsText} · {parameterShare.toFixed(2)}%</dd>
              </div>
            </dl>
            <div aria-hidden="true" className="h-1.5 overflow-hidden rounded-full" style={{ background: 'var(--bg-surface-alt)' }}>
              <div className="h-full rounded-full" style={{ width: `${parameterShare}%`, background: 'var(--accent-primary)' }} />
            </div>
            <p style={{ color: 'var(--text-secondary)' }}>{selectedLayer.roleDesc}</p>
            {step === 2 && selectedLayer.id === 'fc' && selectedSample && confidence != null && (
              <div className="mono font-semibold" style={{ color: 'var(--accent-primary)' }}>
                样本 #{selectedSample.testIndex} · Top-1 {selectedSample.predictedClass} · {(confidence * 100).toFixed(1)}%
              </div>
            )}
            {step !== 0 && selectedLayerIdx >= 2 && selectedLayerIdx <= 5 && (
              <button type="button" onClick={() => handleStepChange(0)}
                className="cursor-pointer rounded-full border px-2.5 py-1 font-semibold"
                style={{ borderColor: 'var(--border-subtle)', color: 'var(--accent-primary)' }}>
                打开残差梯度沙盒
              </button>
            )}
          </div>

          {step === 2 && selectedSample && (
            <section aria-label="测试样本诊断" className="spectral-panel space-y-3 p-3.5 text-xs">
              <div className="flex items-center justify-between">
                <span className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                  测试集样本 #{selectedSample.testIndex} 诊断
                </span>
                {sampleCorrect ? (
                  <span className="flex items-center gap-1 font-bold" style={{ color: 'var(--sem-inlier)' }}>
                    <CheckCircle2 className="h-3.5 w-3.5" /> 预测正确
                  </span>
                ) : (
                  <span className="flex items-center gap-1 font-bold" style={{ color: 'var(--sem-outlier)' }}>
                    <XCircle className="h-3.5 w-3.5" /> 细粒度混淆
                  </span>
                )}
              </div>

              <div className="flex items-center gap-3 rounded-xl border bg-white p-2.5" style={{ borderColor: 'var(--border-subtle)' }}>
                <img
                  src={resolveAssetUrl(selectedSample.file)}
                  alt={selectedSample.trueClass}
                  style={{ imageRendering: 'pixelated' }}
                  className="h-16 w-16 rounded-lg border border-slate-200"
                />
                <div className="space-y-1">
                  <div>
                    真实类别: <strong className="mono">{selectedSample.trueClass}</strong>
                  </div>
                  <div>
                    Top-1 预测:{' '}
                    <strong
                      className="mono"
                      style={{
                        color:
                          sampleCorrect ? 'var(--sem-inlier)' : 'var(--sem-outlier)',
                      }}
                    >
                      {selectedSample.predictedClass} ({((confidence ?? 0) * 100).toFixed(1)}%)
                    </strong>
                  </div>
                </div>
              </div>

              <label className="grid gap-1.5 rounded-lg border p-2.5" style={{ background: 'var(--bg-surface-alt)', borderColor: 'var(--border-subtle)' }}>
                <span className="flex justify-between gap-2 font-semibold">
                  <span>Softmax 温度系数 T</span><output className="mono">{hasLogits ? temperature.toFixed(1) : '—'}</output>
                </span>
                <input type="range" aria-label="Softmax 温度系数 T" min={0.2} max={4} step={0.1}
                  value={temperature} disabled={!hasLogits} onChange={(event) => setTemperature(Number(event.target.value))}
                  className="w-full cursor-pointer accent-indigo-600 disabled:cursor-not-allowed" />
                <span className="text-[11px]" style={{ color: 'var(--text-muted)' }}>
                  {hasLogits ? 'T = 1 为原始概率。升温摊平分布，类别排名保持一致。' : '该样本仅有离线预测记录，温度调节需要完整的 100 类 logits。'}
                </span>
              </label>

              <div className="space-y-1.5">
                <div className="text-[11px] font-semibold" style={{ color: 'var(--text-muted)' }}>
                  {hasLogits ? '100 类 Softmax 概率 · Top-5' : '离线预测概率'}
                </div>
                {top5.map((cand, rIdx) => {
                  const isTrue = cand.className === selectedSample.trueClass;
                  return (
                    <div key={cand.className} className="mono flex items-center gap-2 text-[11px]">
                      <span className="w-24 truncate font-medium" title={cand.className}>
                        {rIdx + 1}. {cand.className}
                      </span>
                      <div className="h-2 flex-1 overflow-hidden rounded-full bg-slate-200">
                        <div
                          className="h-full rounded-full"
                          style={{
                            width: `${cand.prob * 100}%`,
                            background: isTrue ? 'var(--sem-inlier)' : 'var(--accent-primary)',
                          }}
                        />
                      </div>
                      <span className="w-11 text-right">{(cand.prob * 100).toFixed(1)}%</span>
                    </div>
                  );
                })}
              </div>
            </section>
          )}

          {step === 1 && hist.length > 0 && (
            <div className="spectral-panel space-y-2 p-3.5 text-xs">
              <div className="flex flex-wrap items-center gap-2">
                <button type="button" onClick={toggleReplay} disabled={hist.length < 2}
                  className="inline-flex cursor-pointer items-center gap-1.5 rounded-full px-3 py-1.5 font-semibold text-white focus-visible:outline-2 disabled:opacity-50"
                  style={{ background: 'var(--btn-gradient)' }}>
                  {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                  {playing ? '暂停训练回放' : `播放 ${epochs} 轮训练回放`}
                </button>
                <button type="button" onClick={() => seekTo(null)} className="cursor-pointer rounded-full border px-2.5 py-1.5 font-semibold"
                  style={{ borderColor: 'var(--border-subtle)', color: 'var(--accent-primary)' }}>
                  跳到最佳轮
                </button>
              </div>
              <SubStepScrubber
                title={`${epochs} 轮训练过程游标`}
                current={safeCursorIdx}
                total={hist.length}
                positionLabel={`第 ${cursorRow?.epoch ?? '—'} / ${hist.at(-1)?.epoch} 轮`}
                onChange={seekTo}
                markers={hist.flatMap<SubStepMarker>(({ epoch }, index) => LR_MILESTONES.includes(epoch)
                  ? [{ index, label: `第 ${epoch} 轮学习率衰减`, tone: 'info' }]
                  : epoch === bestEp ? [{ index, label: `第 ${epoch} 轮最佳权重`, tone: 'success' }] : [])}
              />
              {cursorRow && (
                <div className="mono grid grid-cols-3 gap-1.5 text-center text-[11px]">
                  <div className="rounded border p-1.5" style={{ borderColor: 'var(--border-subtle)' }}>
                    <div style={{ color: 'var(--text-muted)' }}>训练损失</div>
                    <div className="font-bold" style={{ color: 'var(--text-primary)' }}>
                      {cursorRow.trainLoss?.toFixed(4) ?? '—'}
                    </div>
                  </div>
                  <div className="rounded border p-1.5" style={{ borderColor: 'var(--border-subtle)' }}>
                    <div style={{ color: 'var(--text-muted)' }}>Test Top-1</div>
                    <div className="font-bold" style={{ color: 'var(--accent-primary)' }}>
                      {cursorAccuracy}
                    </div>
                  </div>
                  <div className="rounded border p-1.5" style={{ borderColor: 'var(--border-subtle)' }}>
                    <div style={{ color: 'var(--text-muted)' }}>脚本学习率</div>
                    <div className="font-bold" style={{ color: 'var(--accent-secondary)' }}>
                      {lrAtEpoch(cursorRow.epoch)}
                    </div>
                  </div>
                </div>
              )}
              {(cursorMilestone || cursorRow?.epoch === bestEp) && (
                <p className="rounded-lg px-2.5 py-2 text-[11px] font-semibold"
                  style={{ background: 'var(--accent-secondary-soft)', color: 'var(--text-primary)' }}>
                  {cursorMilestone && cursorRow ? (
                    <>第 {cursorRow.epoch} 轮 · 学习率 ×0.2{milestoneChange != null && ` · Top-1 较上一轮 ${milestoneChange >= 0 ? '+' : ''}${milestoneChange.toFixed(2)} 个百分点`}</>
                  ) : <>第 {bestEp} 轮 · 训练日志峰值 {cursorAccuracy} · 最佳权重复测 {bestAccuracy}</>}
                </p>
              )}
            </div>
          )}
        </>
      }
      formulaSlot={
        <FormulaCodeCard
          title={activeStep.formulaTitle ?? activeStep.title}
          description={activeStep.summary}
          formula={activeStep.formulaLatex ?? ''}
          liveSubstitution={cifarLive}
        />
      }
      insightSlot={
        <div className="spectral-panel space-y-2.5 p-3.5 text-xs leading-relaxed">
          <div className="font-bold" style={{ color: 'var(--text-primary)' }}>
            ResNet 残差学习观察要点
          </div>
          <div style={{ color: 'var(--text-secondary)' }}>
            残差块学习的是 F(x) 而非直接 H(x)，输出 y=F(x)+x：恒等跳跃让梯度可直接回传，缓解深层网络退化。
          </div>
          <div style={{ color: 'var(--text-secondary)' }}>
            {epochs} 轮训练中第 {bestEp} 轮达到最佳表现。
            可以逐轮回放训练记录，也可以在 {sampleCount} 张真实测试图上调节 Softmax 温度。
          </div>
          <div
            className="mono rounded-md px-2 py-1.5 text-[11px]"
            style={{ background: 'var(--bg-surface-alt)', color: 'var(--text-muted)' }}
          >
            最佳 Epoch {bestEp} · {scores}
          </div>
        </div>
      }
      stageFooterSlot={
        <ProcessFlowStrip
          title="ResNet-18 前向张量流分镜胶片带 @ CIFAR-100"
          compact
          currentStep={selectedLayerIdx}
          onStepSelect={setSelectedLayerIdx}
          nodes={RESNET_LAYER_SPECS.map(({ id, title, inShape, outShape }) => ({
            id, title, inputLabel: inShape, outputLabel: outShape,
          }))}
        />
      }
      bottomSlot={
        step !== 1 ? (
          <div className="spectral-card p-5">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <div className="text-sm font-bold">
                ResNet-18 @ CIFAR-100 完整 {epochs} 轮收敛曲线（标注第 {bestEp} 轮最佳 Checkpoint）
              </div>
              <span className="mono text-xs font-semibold" style={{ color: 'var(--sem-inlier)' }}>
                {scores} · Loss {asset?.testLoss?.toFixed(4) ?? '—'}
              </span>
            </div>
            <MetricChart option={curveOption} height={225} />
          </div>
        ) : null
      }
    />
  );
};

export default CifarBoardLab;
