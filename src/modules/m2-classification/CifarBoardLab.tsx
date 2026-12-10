import React, { useEffect, useMemo, useState } from 'react';
import { CheckCircle2, XCircle } from 'lucide-react';
import { AlgorithmFlowchartPanel } from '../../components/workbench/AlgorithmFlowchartPanel';
import { AlgorithmWorkbench } from '../../components/workbench/AlgorithmWorkbench';
import { CanvasViewport } from '../../components/workbench/CanvasViewport';
import { FormulaCodeCard, type LiveSubstitutionBlock } from '../../components/workbench/FormulaCodeCard';
import { ProcessFlowStrip } from '../../components/workbench/ProcessFlowStrip';
import { SubStepScrubber } from '../../components/workbench/SubStepScrubber';
import { MetricChart } from '../../components/charts/MetricChart';
import { loadJsonAsset, resolveAssetUrl } from '../../core/assetLoader';
import type { PipelineStep } from '../../core/types';
import { RESNET_FLOWCHART } from './flowcharts';

interface CifarSampleCard {
  testIndex: number;
  file: string;
  trueClass: string;
  predictedClass: string;
  confidence: number;
  top5: Array<{ className: string; prob: number }>;
}

interface CifarAsset {
  network: string;
  dataset: string;
  epochs: number;
  bestEpoch: number;
  testAccuracy: number;
  top5Accuracy: number;
  testLoss: number;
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

const STEPS: PipelineStep[] = [
  {
    id: 'resnet-skip',
    title: 'ResNet-18 残差恒等映射',
    summary: '针对 32×32 小分辨率图像定制首层 3×3 Conv (无首层 MaxPool)，通过恒等快捷连接缓解梯度退化',
    formulaTitle: '残差学习基本单元 (Residual Block)',
    formulaLatex: 'y = F(x, {W_i}) + x ,   ∂L/∂x = ∂L/∂y · (1 + ∂F/∂x)',
  },
  {
    id: 'epochs-200',
    title: '200 轮学习率衰减与最佳点',
    summary: '跟踪全部 200 轮训练损失与测试集 Top-1 准确率跃升拐点（第 60 / 120 / 160 轮里程碑衰减，第 194 轮达峰值）',
    formulaTitle: '交叉熵损失与 MultiStepLR 阶梯衰减',
    formulaLatex: 'Best Checkpoint @ Epoch 194 :  Top-1 = 76.03% ,  Top-5 = 92.97%',
  },
  {
    id: 'sample-top5',
    title: '16 张真实测试样本 Top-5 剖析',
    summary: '点击任意真实测试图像，查看正确高置信案例与细粒度相似物种（如 seal vs otter）混淆原因',
    formulaTitle: 'Top-k 分类评价准则',
    formulaLatex: 'Correct@Top-5  iff  y_true ∈ argsort_5( Softmax(z_1..z_100) )',
  },
];

const ResidualBlockDiagram: React.FC<{ mode: 'residual' | 'plain' }> = ({ mode }) => {
  const box = (x: number, y: number, w: number, h: number, label: string, fill: string) => (
    <g key={`${label}-${x}-${y}`}>
      <rect x={x} y={y} width={w} height={h} rx={6} fill={fill} stroke="#818CF8" strokeWidth={1.2} />
      <text x={x + w / 2} y={y + h / 2 + 3} textAnchor="middle" fontSize="9" fontWeight="700" fill="#0F172A">
        {label}
      </text>
    </g>
  );
  const arrow = (x1: number, y1: number, x2: number, y2: number, color = '#64748B') => (
    <line x1={x1} y1={y1} x2={x2} y2={y2} stroke={color} strokeWidth={1.4} markerEnd="url(#cifarrow)" />
  );

  return (
    <svg viewBox="0 0 460 150" className="w-full">
      <defs>
        <marker id="cifarrow" markerWidth="7" markerHeight="7" refX="5.5" refY="3.5" orient="auto">
          <path d="M0 0 L7 3.5 L0 7 z" fill="#64748B" />
        </marker>
      </defs>

      {mode === 'residual' ? (
        <>
          {/* 输入 x */}
          <text x={10} y={80} fontSize="12" fontWeight="800" fill="#4F46E5">x</text>
          {/* 主路径 Conv→BN→ReLU→Conv→BN */}
          {box(30, 24, 56, 26, 'Conv 3×3', '#E0E7FF')}
          {box(94, 24, 40, 26, 'BN', '#DBEAFE')}
          {box(142, 24, 46, 26, 'ReLU', '#DCFCE7')}
          {box(196, 24, 56, 26, 'Conv 3×3', '#E0E7FF')}
          {box(260, 24, 40, 26, 'BN', '#DBEAFE')}
          {arrow(86, 37, 94, 37)}
          {arrow(134, 37, 142, 37)}
          {arrow(188, 37, 196, 37)}
          {arrow(252, 37, 260, 37)}
          {/* 恒等跳跃 x → ⊕ */}
          {arrow(20, 76, 320, 76, '#059669')}
          <text x={150} y={70} fontSize="9" fill="#059669">恒等跳跃 (+x)</text>
          {/* 主路径向下汇入 ⊕ */}
          {arrow(300, 50, 320, 90)}
          {/* ⊕ 相加 */}
          <circle cx={326} cy={96} r={11} fill="#FDE68A" stroke="#D97706" strokeWidth={1.4} />
          <text x={326} y={100} textAnchor="middle" fontSize="12" fontWeight="800" fill="#92400E">+</text>
          {arrow(337, 96, 360, 96)}
          {box(360, 84, 40, 24, 'ReLU', '#DCFCE7')}
          <text x={414} y={100} fontSize="12" fontWeight="800" fill="#059669">y</text>
          <text x={232} y={132} fontSize="9" fill="#334155">
            y = F(x) + x → ∂L/∂x = ∂L/∂y·(1 + ∂F/∂x)，梯度恒有直通路径
          </text>
        </>
      ) : (
        <>
          {/* 普通深层网络：堆叠卷积，梯度逐层相乘易消失 */}
          {box(16, 60, 52, 28, 'Conv', '#E0E7FF')}
          {box(78, 60, 52, 28, 'ReLU', '#DCFCE7')}
          {box(140, 60, 52, 28, 'Conv', '#E0E7FF')}
          {box(202, 60, 52, 28, 'ReLU', '#DCFCE7')}
          {box(264, 60, 52, 28, '⋯', '#F1F5F9')}
          {box(326, 60, 52, 28, 'Conv', '#E0E7FF')}
          {arrow(68, 74, 78, 74)}
          {arrow(130, 74, 140, 74)}
          {arrow(192, 74, 202, 74)}
          {arrow(254, 74, 264, 74)}
          {arrow(316, 74, 326, 74)}
          {/* 反向梯度衰减箭头 */}
          {arrow(352, 108, 40, 108, '#E11D48')}
          <text x={196} y={102} textAnchor="middle" fontSize="9" fill="#E11D48">
            反向梯度 ∏ ∂fᵢ/∂x 逐层衰减 → 退化
          </text>
          <text x={230} y={132} textAnchor="middle" fontSize="9" fill="#334155">
            无跳跃连接：网络加深训练精度反降（退化问题），残差可缓解
          </text>
        </>
      )}
    </svg>
  );
};

export const CifarBoardLab: React.FC = () => {
  const [step, setStep] = useState(2);
  const [selectedLayerIdx, setSelectedLayerIdx] = useState(7);
  const [asset, setAsset] = useState<CifarAsset | null>(null);
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [darkSlot, setDarkSlot] = useState(false);
  // 训练轮次过程游标（null 表示默认停在最佳轮）
  const [cursorIdx, setCursorIdx] = useState<number | null>(null);
  // 残差块对比模式：false=残差恒等映射，true=普通深层网络退化
  const [plainVsResidual, setPlainVsResidual] = useState(false);

  useEffect(() => {
    loadJsonAsset<CifarAsset>('data/m2-classify/cifar100.json').then(setAsset).catch(() => {});
  }, []);

  const selectedSample = asset?.samples?.[selectedIdx] ?? null;
  const predictedClass = selectedSample?.predictedClass;
  const selectedLayer = RESNET_LAYER_SPECS[selectedLayerIdx];
  const handleStepChange = (index: number) => {
    setStep(index);
    setSelectedLayerIdx(index === 0 ? 2 : index === 1 ? 4 : 7);
  };

  const hist = asset?.history ?? [];
  const bestEp = asset?.bestEpoch ?? 194;
  const bestIdx = Math.max(
    0,
    hist.findIndex((h) => h.epoch === bestEp),
  );
  const safeCursorIdx = Math.min(cursorIdx ?? bestIdx, Math.max(0, hist.length - 1));
  const cursorRow = hist[safeCursorIdx] ?? null;

  // MultiStepLR [60,120,160] 阶梯衰减：初始 lr=0.1
  const lrAtEpoch = (ep: number): number => {
    if (ep <= 60) return 0.1;
    if (ep <= 120) return 0.01;
    if (ep <= 160) return 0.001;
    return 0.0001;
  };

  const curveOption = useMemo(() => {
    const histData = asset?.history ?? [];
    const bestRow = histData.find((h) => h.epoch === (asset?.bestEpoch ?? 194));
    const cursorEpoch = histData[safeCursorIdx]?.epoch;

    return {
      tooltip: { trigger: 'axis' },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { left: 48, right: 48, top: 34, bottom: 28 },
      xAxis: {
        type: 'category',
        data: histData.map((h) => `${h.epoch}`),
        name: 'Epoch',
      },
      yAxis: [
        { type: 'value', name: 'Test Acc (%)', min: 0, max: 85 },
        { type: 'value', name: 'Train Loss', min: 0, max: 4.5 },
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
          markPoint: bestRow
            ? {
                data: [
                  {
                    name: '最佳权重',
                    coord: [
                      `${asset?.bestEpoch ?? 194}`,
                      Number(((bestRow.testAccuracy ?? 0.7603) * 100).toFixed(2)),
                    ],
                    value: `Ep${asset?.bestEpoch ?? 194}: 76.03%`,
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
                  label: { formatter: `游标 Ep ${cursorEpoch}`, fontSize: 10, color: '#F59E0B' },
                  lineStyle: { color: '#F59E0B', type: 'dashed', width: 1.5 },
                  data: [{ xAxis: `${cursorEpoch}` }],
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
  }, [asset, safeCursorIdx]);

  const activeStep = STEPS[step];

  // 各步骤「真实数值实时代入」块
  const cifarLive: LiveSubstitutionBlock | undefined =
    step === 1 && cursorRow
      ? {
          label: `训练过程游标 · Epoch ${cursorRow.epoch}`,
          expression: `TrainLoss=${cursorRow.trainLoss?.toFixed(4) ?? '—'} , TestAcc=${
            cursorRow.testAccuracy != null ? (cursorRow.testAccuracy * 100).toFixed(2) + '%' : '—'
          }`,
          result: `当前学习率 (MultiStepLR) = ${lrAtEpoch(cursorRow.epoch)}`,
          verdict:
            cursorRow.epoch === bestEp ? '★ 最佳 Checkpoint @ Epoch 194 (76.03%)' : '里程碑衰减 @ 60 / 120 / 160',
          verdictTone: cursorRow.epoch === bestEp ? 'success' : 'neutral',
        }
      : step === 2 && selectedSample
        ? {
            label: `测试样本 #${selectedSample.testIndex} 的 Top-1 判定`,
            expression: `argmax_c Softmax(z₁..z₁₀₀) = ${selectedSample.predictedClass}`,
            result: `置信度 ${(selectedSample.confidence * 100).toFixed(1)}% · 真实标签 ${
              selectedSample.trueClass
            }`,
            verdict:
              selectedSample.trueClass === selectedSample.predictedClass
                ? '判定：Top-1 正确'
                : '判定：细粒度混淆',
            verdictTone:
              selectedSample.trueClass === selectedSample.predictedClass ? 'success' : 'danger',
          }
        : step === 0
          ? {
              label: plainVsResidual ? '普通深层网络（退化对照）' : 'ResNet 残差恒等映射',
              expression: plainVsResidual
                ? '∂L/∂x = ∂L/∂y · ∏ᵢ ∂fᵢ/∂x  (逐层连乘 → 梯度衰减)'
                : '∂L/∂x = ∂L/∂y · (1 + ∂F/∂x)  (跳跃直通 → 梯度稳定)',
              result: plainVsResidual ? '加深后训练误差反升（退化）' : 'y = F(x) + x，18 层仍可平滑优化',
              verdict: plainVsResidual ? '对照：展示退化现象' : '残差缓解退化',
              verdictTone: plainVsResidual ? 'danger' : 'success',
            }
          : undefined;

  return (
    <AlgorithmWorkbench
      title="CIFAR-100 ResNet-18 深度分类看板"
      subtitle="完整呈现 100 细粒度类别 200 轮训练轨迹（第 194 轮最佳点 76.03% / Top-5 92.97%）与 16 张真实样本诊断"
      engine="L3"
      steps={STEPS}
      currentStep={step}
      onStepChange={handleStepChange}
      flowchartSlot={
        <AlgorithmFlowchartPanel
          spec={RESNET_FLOWCHART}
          currentStep={step}
          onStepChange={handleStepChange}
          liveMetrics={{
            train: `${asset?.epochs ?? 200} Ep`,
            out: predictedClass && predictedClass.length > 8 ? `${predictedClass.slice(0, 7)}…` : predictedClass,
          }}
        />
      }
      enableMacroTour
      stageSlot={
        <CanvasViewport
          width={560}
          height={330}
          darkSlot={darkSlot}
          onDarkSlotChange={setDarkSlot}
          showRulers={false}
          enableAutoCanvasProbe={false}
          captionLeft="点击任意 32×32 测试样图，右侧实时展开真实标签、模型预测与 Top-5 候选类别分布"
          captionRight={`ResNet-18 · Best Epoch ${asset?.bestEpoch ?? 194} · Top-5 ${((asset?.top5Accuracy ?? 0.9297) * 100).toFixed(2)}%`}
        >
          {step === 1 ? (
            <div className="w-full rounded-xl bg-white/92 p-3">
              <MetricChart option={curveOption} height={280} />
            </div>
          ) : (
            <div className="grid w-full grid-cols-4 gap-2.5 p-1 sm:grid-cols-8">
              {(asset?.samples ?? []).map((item, idx) => {
                const isCorrect = item.trueClass === item.predictedClass;
                const isSelected = idx === selectedIdx;
                return (
                  <button
                    key={`${item.testIndex}-${idx}`}
                    type="button"
                    onClick={() => setSelectedIdx(idx)}
                    className="flex cursor-pointer flex-col items-center rounded-xl border p-1.5 transition-all"
                    style={{
                      background: darkSlot ? 'rgba(30,41,59,0.8)' : '#FFFFFF',
                      borderColor: isSelected
                        ? 'var(--accent-primary)'
                        : isCorrect
                          ? 'rgba(5,150,105,0.4)'
                          : 'rgba(225,29,72,0.45)',
                      transform: isSelected ? 'scale(1.06)' : 'none',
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
          )}
        </CanvasViewport>
      }
      controlsSlot={
        <>
          <div className="spectral-panel space-y-2.5 p-3.5 text-xs">
            <div className="flex flex-wrap justify-between gap-1 font-bold" style={{ color: 'var(--text-primary)' }}>
              <span>ResNet-18 选中层张量剖面</span>
              <span className="mono" style={{ color: 'var(--accent-primary)' }}>{selectedLayer.title}</span>
            </div>
            <svg role="img" aria-label="ResNet-18 八阶段张量体块，块高为空间尺寸，块宽和色深为通道数"
              viewBox="0 0 336 86" className="max-h-28 w-full rounded-md" style={{ background: 'var(--bg-surface-alt)' }}>
              {RESNET_LAYER_SPECS.map((layer, index) => {
                const x = 21 + index * 42;
                const width = 8 + 24 * Math.log2(layer.channels) / 9;
                const height = 5 + 49 * layer.spatialSize / 32;
                const active = index === selectedLayerIdx;
                return (
                  <g key={layer.id}>
                    <title>{layer.title} · {layer.outShape}</title>
                    <rect x={x - width / 2} y={62 - height} width={width} height={height} rx="2"
                      fill={active ? 'var(--accent-primary)' : 'var(--accent-secondary)'}
                      fillOpacity={active ? 0.9 : 0.25 + layer.channels / 1024}
                      stroke={active ? 'var(--accent-primary)' : 'var(--border-strong)'}
                      strokeWidth={active ? 2 : 1}
                      style={active ? { filter: 'drop-shadow(0 0 3px var(--accent-primary))' } : undefined} />
                    <text x={x} y="77" textAnchor="middle" fontSize="9" fontWeight={active ? 700 : 500}
                      fill={active ? 'var(--accent-primary)' : 'var(--text-secondary)'}>{layer.short}</text>
                  </g>
                );
              })}
            </svg>
            <dl className="space-y-1">
              <div className="flex flex-wrap justify-between gap-x-2"><dt>输入 → 输出</dt><dd className="mono font-semibold">{selectedLayer.inShape} → {selectedLayer.outShape}</dd></div>
              <div className="flex flex-wrap justify-between gap-x-2"><dt>步长</dt><dd>{selectedLayer.stride}</dd></div>
              <div className="flex flex-wrap justify-between gap-x-2"><dt>跳跃连接</dt><dd>{selectedLayer.shortcutType}</dd></div>
              <div className="flex flex-wrap justify-between gap-x-2"><dt>参数量 · 全网占比</dt>
                <dd className="mono">{selectedLayer.paramsText} · {(selectedLayer.params * 100 / RESNET_PARAMS).toFixed(2)}%</dd>
              </div>
            </dl>
            <p style={{ color: 'var(--text-secondary)' }}>{selectedLayer.roleDesc}</p>
            {selectedLayer.id === 'fc' && selectedSample && (
              <div className="mono font-semibold" style={{ color: 'var(--accent-primary)' }}>
                样本 #{selectedSample.testIndex} · Top-1 {selectedSample.predictedClass} · {(selectedSample.confidence * 100).toFixed(1)}%
              </div>
            )}
            {selectedLayerIdx >= 2 && selectedLayerIdx <= 5 && (
              <button type="button" onClick={() => setStep(0)}
                className="cursor-pointer rounded-full border px-2.5 py-1 font-semibold"
                style={{ borderColor: 'var(--border-subtle)', color: 'var(--accent-primary)' }}>
                切到残差块原理图
              </button>
            )}
          </div>

          {selectedSample && (
            <div className="spectral-panel space-y-3 p-3.5 text-xs">
              <div className="flex items-center justify-between">
                <span className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                  测试集样本 #{selectedSample.testIndex} 诊断
                </span>
                {selectedSample.trueClass === selectedSample.predictedClass ? (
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
                          selectedSample.trueClass === selectedSample.predictedClass
                            ? 'var(--sem-inlier)'
                            : 'var(--sem-outlier)',
                      }}
                    >
                      {selectedSample.predictedClass} ({(selectedSample.confidence * 100).toFixed(1)}%)
                    </strong>
                  </div>
                </div>
              </div>

              <div className="space-y-1.5">
                <div className="text-[11px] font-semibold" style={{ color: 'var(--text-muted)' }}>
                  Top-5 候选类别概率分布：
                </div>
                {selectedSample.top5.map((cand, rIdx) => {
                  const isTrue = cand.className === selectedSample.trueClass;
                  return (
                    <div key={rIdx} className="mono flex items-center gap-2 text-[11px]">
                      <span className="w-24 truncate font-medium" title={cand.className}>
                        {rIdx + 1}. {cand.className}
                      </span>
                      <div className="h-2 flex-1 overflow-hidden rounded-full bg-slate-200">
                        <div
                          className="h-full rounded-full"
                          style={{
                            width: `${Math.max(2, cand.prob * 100)}%`,
                            background: isTrue ? 'var(--sem-inlier)' : 'var(--accent-primary)',
                          }}
                        />
                      </div>
                      <span className="w-11 text-right">{(cand.prob * 100).toFixed(1)}%</span>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {step === 0 && (
            <div className="spectral-panel space-y-2 p-3.5 text-xs">
              <div className="flex items-center justify-between">
                <span className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                  ResNet-18 残差块数据流
                </span>
                <div className="flex gap-1">
                  {(
                    [
                      { v: false, t: '残差恒等' },
                      { v: true, t: '普通退化' },
                    ] as const
                  ).map((opt) => (
                    <button
                      key={opt.t}
                      type="button"
                      onClick={() => setPlainVsResidual(opt.v)}
                      className="cursor-pointer rounded-full border px-2 py-0.5 text-[11px] font-semibold"
                      style={
                        plainVsResidual === opt.v
                          ? { background: 'var(--accent-primary)', color: '#fff', borderColor: 'transparent' }
                          : { background: 'var(--bg-surface)', borderColor: 'var(--border-subtle)' }
                      }
                    >
                      {opt.t}
                    </button>
                  ))}
                </div>
              </div>
              <ResidualBlockDiagram mode={plainVsResidual ? 'plain' : 'residual'} />
            </div>
          )}

          {step === 1 && hist.length > 0 && (
            <div className="spectral-panel space-y-2 p-3.5 text-xs">
              <SubStepScrubber
                title="200 轮训练过程游标"
                unitLabel="轮"
                current={safeCursorIdx}
                total={hist.length}
                onChange={(i) => setCursorIdx(i)}
                onReset={() => setCursorIdx(bestIdx)}
                stepSummary={
                  cursorRow
                    ? `Epoch ${cursorRow.epoch} · TrainLoss ${cursorRow.trainLoss?.toFixed(3) ?? '—'} · TestAcc ${
                        cursorRow.testAccuracy != null ? (cursorRow.testAccuracy * 100).toFixed(2) + '%' : '—'
                      } · LR ${lrAtEpoch(cursorRow.epoch)}`
                    : undefined
                }
              />
              {cursorRow && (
                <div className="mono grid grid-cols-3 gap-1.5 text-center text-[11px]">
                  <div className="rounded border p-1.5" style={{ borderColor: 'var(--border-subtle)' }}>
                    <div style={{ color: 'var(--text-muted)' }}>Epoch</div>
                    <div className="font-bold" style={{ color: 'var(--text-primary)' }}>
                      {cursorRow.epoch}
                    </div>
                  </div>
                  <div className="rounded border p-1.5" style={{ borderColor: 'var(--border-subtle)' }}>
                    <div style={{ color: 'var(--text-muted)' }}>Test Top-1</div>
                    <div className="font-bold" style={{ color: 'var(--accent-primary)' }}>
                      {cursorRow.testAccuracy != null ? (cursorRow.testAccuracy * 100).toFixed(2) + '%' : '—'}
                    </div>
                  </div>
                  <div className="rounded border p-1.5" style={{ borderColor: 'var(--border-subtle)' }}>
                    <div style={{ color: 'var(--text-muted)' }}>学习率</div>
                    <div className="font-bold" style={{ color: 'var(--accent-secondary)' }}>
                      {lrAtEpoch(cursorRow.epoch)}
                    </div>
                  </div>
                </div>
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
            200 轮训练中第 194 轮达最佳 Checkpoint（Top-1 76.03% / Top-5 92.97%）；
            右侧可拖动训练游标回放任意轮次，并查看 16 张真实测试样本的 Top-5 概率分布。
          </div>
          <div
            className="mono rounded-md px-2 py-1.5 text-[11px]"
            style={{ background: 'var(--bg-surface-alt)', color: 'var(--text-muted)' }}
          >
            最佳 Epoch {bestEp} · Top-1 76.03% · Top-5 92.97%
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
                ResNet-18 @ CIFAR-100 完整 200 轮收敛曲线（标注第 194 轮最佳 Checkpoint）
              </div>
              <span className="mono text-xs font-semibold" style={{ color: 'var(--sem-inlier)' }}>
                Top-1: 76.03% · Top-5: 92.97% · Loss: 0.9589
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
