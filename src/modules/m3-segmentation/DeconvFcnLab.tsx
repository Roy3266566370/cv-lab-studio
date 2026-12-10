import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Images } from 'lucide-react';
import { AlgorithmWorkbench } from '../../components/workbench/AlgorithmWorkbench';
import { AlgorithmFlowchartPanel } from '../../components/workbench/AlgorithmFlowchartPanel';
import { FCN_FLOWCHART } from './flowcharts';
import { CanvasViewport } from '../../components/workbench/CanvasViewport';
import { FormulaCodeCard, type LiveSubstitutionBlock } from '../../components/workbench/FormulaCodeCard';
import { ProcessFlowStrip } from '../../components/workbench/ProcessFlowStrip';
import { ScenarioPresetBar } from '../../components/workbench/ScenarioPresetBar';
import { SubStepScrubber } from '../../components/workbench/SubStepScrubber';
import { SplitCompare } from '../../components/workbench/SplitCompare';
import { MetricChart } from '../../components/charts/MetricChart';
import { computeTransposedConv2D } from '../../core/algorithms/deconv';
import { loadJsonAsset, resolveAssetUrl } from '../../core/assetLoader';
import type { PipelineStep } from '../../core/types';

interface FcnModelEntry {
  train_time_s: number;
  eval: { loss: number; meanIoU: number; pixelacc: number };
  history: {
    loss: number[];
    meanIoU: number[];
    pixelacc: number[];
    val_loss: number[];
    val_meanIoU: number[];
    val_pixelacc: number[];
  };
}

interface FcnAssetPayload {
  fullresAcc: { fcn32: number; fcn16: number; fcn8: number };
  models: { fcn32: FcnModelEntry; fcn16: FcnModelEntry; fcn8: FcnModelEntry };
  images: {
    input: string;
    gt: string;
    fcn32: string;
    fcn16: string;
    fcn8: string;
  };
}

const FALLBACK_FCN: FcnAssetPayload = {
  fullresAcc: { fcn32: 0.925766, fcn16: 0.969718, fcn8: 0.976258 },
  models: {
    fcn32: {
      train_time_s: 1726.8,
      eval: { loss: 0.1849, meanIoU: 0.5267, pixelacc: 0.9255 },
      history: {
        loss: [0.8556, 0.6034, 0.4841, 0.4122, 0.3435],
        meanIoU: [0.1886, 0.3388, 0.4444, 0.5145, 0.5861],
        pixelacc: [0.765, 0.8145, 0.8444, 0.8628, 0.8817],
        val_loss: [0.6361, 0.5315, 0.5263, 0.489, 0.465],
        val_meanIoU: [0.295, 0.402, 0.456, 0.498, 0.5267],
        val_pixelacc: [0.82, 0.86, 0.89, 0.91, 0.9255],
      },
    },
    fcn16: {
      train_time_s: 1810.2,
      eval: { loss: 0.112, meanIoU: 0.642, pixelacc: 0.9697 },
      history: {
        loss: [0.421, 0.285, 0.218, 0.176, 0.149],
        meanIoU: [0.485, 0.562, 0.604, 0.628, 0.648],
        pixelacc: [0.912, 0.938, 0.952, 0.961, 0.969],
        val_loss: [0.35, 0.26, 0.21, 0.18, 0.16],
        val_meanIoU: [0.51, 0.58, 0.61, 0.63, 0.642],
        val_pixelacc: [0.92, 0.94, 0.955, 0.963, 0.9697],
      },
    },
    fcn8: {
      train_time_s: 1895.4,
      eval: { loss: 0.089, meanIoU: 0.684, pixelacc: 0.9763 },
      history: {
        loss: [0.268, 0.192, 0.154, 0.128, 0.109],
        meanIoU: [0.582, 0.629, 0.655, 0.672, 0.689],
        pixelacc: [0.948, 0.961, 0.969, 0.973, 0.976],
        val_loss: [0.24, 0.18, 0.15, 0.13, 0.11],
        val_meanIoU: [0.59, 0.63, 0.66, 0.675, 0.684],
        val_pixelacc: [0.95, 0.962, 0.97, 0.974, 0.9763],
      },
    },
  },
  images: {
    input: 'data/m3-fcn/03_rider_input.png',
    gt: 'data/m3-fcn/04_rider_ground_truth.png',
    fcn32: 'data/m3-fcn/05_fcn32_pred_label.png',
    fcn16: 'data/m3-fcn/05_fcn16_pred_label.png',
    fcn8: 'data/m3-fcn/05_fcn8_pred_label.png',
  },
};

const INPUT_2X2 = [
  [2, 1],
  [3, 4],
];

const STEPS: PipelineStep[] = [
  {
    id: 'deconv-grid',
    title: '转置卷积步长与重叠累加',
    summary: '每个低分辨率特征值乘以卷积核后按步长 Stride 铺开至输出网格，重叠格子自动相加',
    formulaTitle: '二维转置卷积输出空间尺寸公式',
    formulaLatex: 'H_out = (H_in - 1) · Stride + K_size',
    pseudoCode: [
      'for r in 0..H_in-1:',
      '  for c in 0..W_in-1:',
      '    out[r*S : r*S+K, c*S : c*S+K] += input[r][c] * kernel',
    ],
    highlightLines: [2],
  },
  {
    id: 'skip-topology',
    title: 'FCN 跳跃连接拓扑融合',
    summary: '点击 SVG 中的 Pool5(32s) / Pool4(16s) / Pool3(8s) 支路，观察浅层高分辨率边缘如何注入深层语义',
    formulaTitle: 'FCN 多尺度跳跃特征逐元素相加',
    formulaLatex: 'Pred_{8s} = Upsample_{8×}( Conv1×1(Pool3) + Upsample_{2×}(Pool4 + Upsample_{2×}(Pool5)) )',
    pseudoCode: [
      'score_pool5_up2 = ConvTranspose2x(score_fr)           // 1/16 分辨率',
      'fuse_pool4 = score_pool5_up2 + Conv1x1(pool4)         // FCN-16s 融合点',
      'fuse_pool3 = ConvTranspose2x(fuse_pool4) + Conv1x1(pool3) // FCN-8s 融合点',
      'out_8s = ConvTranspose8x(fuse_pool3)                  // 恢复原图全分辨率',
    ],
    highlightLines: [1, 2, 3],
  },
  {
    id: 'rider-compare',
    title: 'Rider 掩码卷帘与收敛曲线',
    summary: '对比真实实验骑手图在 FCN-32s(92.58%)、FCN-16s(96.97%)、FCN-8s(97.63%) 下的车轮与人体边界精细度',
    formulaTitle: '语义分割平均交并比 (mean IoU) 与全分辨率像素精度',
    formulaLatex: 'mIoU = (1 / C) · Σ_c TP_c / (TP_c + FP_c + FN_c)',
  },
];

interface RiderCropCellSpec {
  key: string;
  label: string;
  url: string;
}

/** 单张图像局部放大卡：从原图按相对中心裁切小块并 4× 放大绘制 */
const RiderCropCell: React.FC<{ url: string; relX: number; relY: number; label: string }> = ({
  url,
  relX,
  relY,
  label,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [failed, setFailed] = useState(false);
  const SIZE = 96;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    let cancelled = false;
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      if (cancelled) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      // 裁切区域约为原图的 12%，再放大到 96×96
      const cropW = Math.max(8, Math.round(img.width * 0.12));
      const cropH = Math.max(8, Math.round(img.height * 0.12));
      const sx = Math.max(0, Math.min(img.width - cropW, Math.round(img.width * relX - cropW / 2)));
      const sy = Math.max(0, Math.min(img.height - cropH, Math.round(img.height * relY - cropH / 2)));
      canvas.width = SIZE;
      canvas.height = SIZE;
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(img, sx, sy, cropW, cropH, 0, 0, SIZE, SIZE);
    };
    img.onerror = () => {
      if (!cancelled) setFailed(true);
    };
    img.src = url;
    return () => {
      cancelled = true;
    };
  }, [url, relX, relY]);

  return (
    <div className="text-center">
      {failed ? (
        <div
          className="mx-auto grid place-items-center rounded-md border text-[10px]"
          style={{ width: SIZE, height: SIZE, borderColor: 'var(--border-subtle)', color: 'var(--text-muted)' }}
        >
          加载失败
        </div>
      ) : (
        <canvas
          ref={canvasRef}
          className="mx-auto rounded-md border"
          style={{ borderColor: 'var(--border-subtle)', width: SIZE, height: SIZE, imageRendering: 'pixelated' }}
        />
      )}
      <div className="mono mt-1 text-[10px] font-semibold" style={{ color: 'var(--text-secondary)' }}>
        {label}
      </div>
    </div>
  );
};

/** Rider 局部 4× 放大五宫格：原图 / GT / FCN-32s / 16s / 8s 同步同区域对比 */
const RiderCropGrid: React.FC<{ cells: RiderCropCellSpec[]; relX: number; relY: number }> = ({
  cells,
  relX,
  relY,
}) => (
  <div className="space-y-1.5 rounded-xl border p-3" style={{ borderColor: 'var(--border-subtle)', background: 'var(--bg-surface)' }}>
    <div className="mono flex items-center gap-1.5 text-[11px] font-bold" style={{ color: 'var(--text-secondary)' }}>
      <Images className="h-3.5 w-3.5" style={{ color: 'var(--accent-primary)' }} />
      局部 4× 放大五宫格同步对比
    </div>
    <div className="grid grid-cols-5 gap-1.5">
      {cells.map((c) => (
        <RiderCropCell key={c.key} url={c.url} relX={relX} relY={relY} label={c.label} />
      ))}
    </div>
    <div className="text-[10.5px] leading-relaxed" style={{ color: 'var(--text-muted)' }}>
      同一相对位置同步裁切并放大 4×：FCN-32s 仅 1/32 深层语义，车轮辐条等细长结构会糊成块；FCN-16s 引入
      Pool4、FCN-8s 再引入 Pool3 浅层高分辨率特征，边界逐步恢复清晰。
    </div>
  </div>
);

/** Rider 取样定位缩略图：点击任意位置即可把局部放大中心移到该处（红框为当前取样窗口） */
const RiderLocator: React.FC<{
  url: string;
  relX: number;
  relY: number;
  onPick: (x: number, y: number) => void;
}> = ({ url, relX, relY, onPick }) => {
  const boxRef = useRef<HTMLDivElement | null>(null);
  const CROP = 0.12;
  const left = Math.max(0, Math.min(1 - CROP, relX - CROP / 2));
  const top = Math.max(0, Math.min(1 - CROP, relY - CROP / 2));

  const handleClick = (e: React.MouseEvent<HTMLDivElement>) => {
    const el = boxRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const x = Math.max(0.03, Math.min(0.97, (e.clientX - rect.left) / rect.width));
    const y = Math.max(0.03, Math.min(0.97, (e.clientY - rect.top) / rect.height));
    onPick(x, y);
  };

  return (
    <div
      ref={boxRef}
      onClick={handleClick}
      title="点击任意位置取样"
      className="relative w-[132px] shrink-0 cursor-crosshair overflow-hidden rounded-md border"
      style={{ borderColor: 'var(--border-subtle)' }}
    >
      <img
        src={url}
        alt="Rider 取样定位"
        draggable={false}
        className="block h-auto w-full select-none"
      />
      <div
        className="pointer-events-none absolute border-2"
        style={{
          left: `${left * 100}%`,
          top: `${top * 100}%`,
          width: `${CROP * 100}%`,
          height: `${CROP * 100}%`,
          borderColor: '#E11D48',
        }}
      />
    </div>
  );
};

export const DeconvFcnLab: React.FC = () => {
  const [step, setStep] = useState(0);
  const [stride, setStride] = useState<1 | 2 | 4>(2);
  const [kSize, setKSize] = useState<1 | 2 | 3>(3);
  const [kernelWeight, setKernelWeight] = useState(1.0);
  const [cellStepIdx, setCellStepIdx] = useState(0);

  const [fcnData, setFcnData] = useState<FcnAssetPayload>(FALLBACK_FCN);
  const [activeVariant, setActiveVariant] = useState<'fcn32' | 'fcn16' | 'fcn8'>('fcn8');
  const [compareBase, setCompareBase] = useState<'input' | 'gt' | 'fcn32'>('gt');

  const [isPlaying, setIsPlaying] = useState(true);
  const [speed, setSpeed] = useState(1);
  const [darkSlot, setDarkSlot] = useState(true);

  // Rider 局部 4× 放大取样中心（图片相对坐标，默认车轮区域）
  const [riderCrop, setRiderCrop] = useState<{ x: number; y: number }>({ x: 0.35, y: 0.72 });
  const showRiderCrop = true;

  useEffect(() => {
    loadJsonAsset<FcnAssetPayload>('data/m3-fcn/fcn_data.json', FALLBACK_FCN).then(setFcnData);
  }, []);

  const kernelMatrix = useMemo(() => {
    return Array.from({ length: kSize }, (_, r) =>
      Array.from({ length: kSize }, (__, c) => {
        const isCenter = r === Math.floor(kSize / 2) && c === Math.floor(kSize / 2);
        return Number((isCenter ? kernelWeight : kernelWeight * 0.5).toFixed(2));
      }),
    );
  }, [kSize, kernelWeight]);

  const deconvRes = useMemo(
    () => computeTransposedConv2D(INPUT_2X2, kernelMatrix, stride),
    [kernelMatrix, stride],
  );

  // 转置卷积逐格展开由 SubStepScrubber 播放驱动（isPlaying 透传）

  const activeDeconvStep =
    deconvRes.steps[Math.min(cellStepIdx, deconvRes.steps.length - 1)];

  const chartOption = useMemo(() => {
    const epochs = ['Epoch 1', 'Epoch 2', 'Epoch 3', 'Epoch 4', 'Epoch 5'];
    return {
      tooltip: { trigger: 'axis' },
      legend: {
        top: 0,
        textStyle: { fontSize: 11, color: '#4B5563' },
      },
      grid: { left: 44, right: 44, top: 34, bottom: 26 },
      xAxis: { type: 'category', data: epochs },
      yAxis: [
        { type: 'value', name: 'mIoU', min: 0, max: 0.8 },
        { type: 'value', name: 'Loss', min: 0, max: 1.0 },
      ],
      series: [
        {
          name: 'FCN-32s mIoU',
          type: 'line',
          smooth: true,
          data: fcnData.models.fcn32.history.meanIoU.map((v) => Number(v.toFixed(4))),
          itemStyle: { color: '#94A3B8' },
        },
        {
          name: 'FCN-16s mIoU',
          type: 'line',
          smooth: true,
          data: fcnData.models.fcn16.history.meanIoU.map((v) => Number(v.toFixed(4))),
          itemStyle: { color: '#06B6D4' },
        },
        {
          name: 'FCN-8s mIoU',
          type: 'line',
          smooth: true,
          lineStyle: { width: 3 },
          data: fcnData.models.fcn8.history.meanIoU.map((v) => Number(v.toFixed(4))),
          itemStyle: { color: '#4F46E5' },
        },
        {
          name: `${activeVariant.toUpperCase()} Loss`,
          type: 'line',
          yAxisIndex: 1,
          smooth: true,
          lineStyle: { type: 'dashed' },
          data: fcnData.models[activeVariant].history.loss.map((v) => Number(v.toFixed(4))),
          itemStyle: { color: '#E11D48' },
        },
      ],
    };
  }, [fcnData, activeVariant]);

  const activeStepObj = STEPS[step] ?? STEPS[0];

  // 各步骤真实数值实时代入块
  let deconvLive: LiveSubstitutionBlock | undefined;
  if (step === 0) {
    // 找重叠度最高的输出格（棋盘效应最显著处）
    let bestR = 0;
    let bestC = 0;
    let bestN = -1;
    for (let r = 0; r < deconvRes.outRows; r++) {
      for (let c = 0; c < deconvRes.outCols; c++) {
        const n = deconvRes.overlapCountGrid[r][c];
        if (n > bestN) {
          bestN = n;
          bestR = r;
          bestC = c;
        }
      }
    }
    const contribs: string[] = [];
    let sum = 0;
    for (let r = 0; r < deconvRes.inRows; r++) {
      for (let c = 0; c < deconvRes.inCols; c++) {
        const kr = bestR - r * stride;
        const kc = bestC - c * stride;
        if (kr >= 0 && kr < kSize && kc >= 0 && kc < kSize) {
          const inVal = INPUT_2X2[r][c];
          const kv = kernelMatrix[kr][kc];
          sum += inVal * kv;
          contribs.push(`${inVal}×${kv}`);
        }
      }
    }
    deconvLive = {
      label: `输出格 (${bestR}, ${bestC}) 由 ${bestN} 个输入展开窗口重叠累加`,
      expression: `Σ 贡献 = ${contribs.join(' + ')}`,
      result: `Out(${bestR},${bestC}) = ${Number(sum.toFixed(3))} = 最终网格 ${
        deconvRes.finalGrid[bestR][bestC]
      }`,
      verdict:
        bestN >= 2
          ? `${bestN} 源叠加（stride=${stride} ≤ 核 ${kSize}）→ 棋盘效应风险`
          : '单源覆盖，无重叠累加',
      verdictTone: bestN >= 2 ? 'danger' : 'neutral',
    };
  } else if (step === 1) {
    deconvLive = {
      label: `${activeVariant.toUpperCase()} 多尺度跳跃融合`,
      expression:
        activeVariant === 'fcn8'
          ? 'Ups₈( Conv1×1(Pool3) + Ups₂( Conv1×1(Pool4) + Ups₂(Pool5) ) )'
          : activeVariant === 'fcn16'
            ? 'Ups₁₆( Conv1×1(Pool4) + Ups₂(Pool5) )'
            : 'Ups₃₂( Conv1×1(Pool5) )',
      result: `全分辨率精度 ${(fcnData.fullresAcc[activeVariant] * 100).toFixed(2)}% · mIoU ${fcnData.models[
        activeVariant
      ].eval.meanIoU.toFixed(4)}`,
      verdict: activeVariant === 'fcn32' ? '仅深层语义，边缘最粗' : '浅层 Pool3/4 注入恢复边缘细节',
      verdictTone: activeVariant === 'fcn32' ? 'danger' : 'success',
    };
  } else if (step === 2) {
    deconvLive = {
      label: '分割评价 · mean IoU 与像素精度',
      expression: 'mIoU = (1/C) · Σ_c TP_c / (TP_c + FP_c + FN_c)',
      result: `${activeVariant.toUpperCase()} mIoU=${fcnData.models[activeVariant].eval.meanIoU.toFixed(
        4,
      )} · pixelacc=${(fcnData.models[activeVariant].eval.pixelacc * 100).toFixed(2)}%`,
      verdict: `训练耗时 ${fcnData.models[activeVariant].train_time_s.toFixed(0)} s`,
      verdictTone: 'success',
    };
  }

  return (
    <AlgorithmWorkbench
      title="转置卷积展开动画 + FCN-32s / 16s / 8s 跳跃连接"
      subtitle="上半区拆解可学习上采样（转置卷积）重叠累加原理，下半区联动真实实验骑手分割掩码与 5 轮精度曲线"
      engine="L1+L3"
      steps={STEPS}
      currentStep={step}
      onStepChange={setStep}
      flowchartSlot={
        <AlgorithmFlowchartPanel
          spec={FCN_FLOWCHART}
          currentStep={step}
          onStepChange={setStep}
          liveMetrics={{
            up32: `演示 s=${stride}`,
            o32: `${(fcnData.fullresAcc.fcn32 * 100).toFixed(2)}%`,
            o16: `${(fcnData.fullresAcc.fcn16 * 100).toFixed(2)}%`,
            o8: `${(fcnData.fullresAcc.fcn8 * 100).toFixed(2)}%`,
          }}
        />
      }
      enableMacroTour
      isPlaying={step === 0 ? isPlaying : undefined}
      onTogglePlay={step === 0 ? () => setIsPlaying((p) => !p) : undefined}
      speed={speed}
      onSpeedChange={setSpeed}
      onReset={() => {
        setStride(2);
        setKSize(3);
        setKernelWeight(1.0);
        setCellStepIdx(0);
        setActiveVariant('fcn8');
      }}
      stageSlot={
        <CanvasViewport
          width={560}
          height={330}
          darkSlot={darkSlot}
          onDarkSlotChange={setDarkSlot}
          enableAutoCanvasProbe={false}
          captionLeft={
            step === 0
              ? '紫色高亮格为多个输入元素展开窗口发生重叠相加 (Overlap-Add) 的位置'
              : '点击跳跃节点或右侧胶囊实时切换 FCN-32s / 16s / 8s 分割预测掩码对比'
          }
          captionRight={
            step === 0
              ? `2×2 输入 → ${deconvRes.outRows}×${deconvRes.outCols} 输出 (Stride=${stride}, K=${kSize})`
              : `实测全分辨率精度: ${(fcnData.fullresAcc[activeVariant] * 100).toFixed(2)}%`
          }
        >
          {step === 0 && activeDeconvStep ? (
            <div className="flex flex-wrap items-center justify-center gap-6 py-2">
              {/* 输入 2x2 矩阵 */}
              <div className="text-center">
                <div
                  className="mono mb-1.5 text-[11px] font-semibold"
                  style={{ color: darkSlot ? '#CBD5E1' : 'var(--text-secondary)' }}
                >
                  输入特征图 (2×2)
                </div>
                <div className="mono grid grid-cols-2 gap-1.5">
                  {INPUT_2X2.map((row, r) =>
                    row.map((v, c) => {
                      const active =
                        r === activeDeconvStep.inRow && c === activeDeconvStep.inCol;
                      return (
                        <button
                          key={`${r}-${c}`}
                          type="button"
                          onClick={() => {
                            setIsPlaying(false);
                            setCellStepIdx(r * 2 + c);
                          }}
                          className="grid h-12 w-12 cursor-pointer place-items-center rounded-lg border text-sm font-bold transition-all"
                          style={
                            active
                              ? {
                                  background: '#4F46E5',
                                  color: '#FFF',
                                  borderColor: '#818CF8',
                                  transform: 'scale(1.06)',
                                }
                              : {
                                  background: darkSlot ? '#1E293B' : '#FFFFFF',
                                  color: darkSlot ? '#E2E8F0' : '#0F172A',
                                  borderColor: 'rgba(148,163,184,0.35)',
                                }
                          }
                        >
                          {v}
                        </button>
                      );
                    }),
                  )}
                </div>
              </div>

              <div className="mono text-lg font-bold text-cyan-400">⊗</div>

              {/* 卷积核 */}
              <div className="text-center">
                <div
                  className="mono mb-1.5 text-[11px] font-semibold"
                  style={{ color: darkSlot ? '#CBD5E1' : 'var(--text-secondary)' }}
                >
                  上采样核 ({kSize}×{kSize})
                </div>
                <div
                  className="mono grid gap-1"
                  style={{ gridTemplateColumns: `repeat(${kSize}, minmax(0, 1fr))` }}
                >
                  {kernelMatrix.flat().map((kv, idx) => (
                    <div
                      key={idx}
                      className="grid h-9 w-9 place-items-center rounded border text-xs font-semibold"
                      style={{
                        background: darkSlot ? '#1E293B' : '#FFFFFF',
                        color: '#06B6D4',
                        borderColor: 'rgba(6, 182, 212, 0.4)',
                      }}
                    >
                      {kv}
                    </div>
                  ))}
                </div>
              </div>

              <div className="mono text-lg font-bold text-indigo-400">⇒</div>

              {/* 输出累加矩阵 */}
              <div className="text-center">
                <div
                  className="mono mb-1.5 text-[11px] font-semibold"
                  style={{ color: darkSlot ? '#CBD5E1' : 'var(--text-secondary)' }}
                >
                  累加输出网格 ({deconvRes.outRows}×{deconvRes.outCols})
                </div>
                <div
                  className="mono grid gap-1"
                  style={{ gridTemplateColumns: `repeat(${deconvRes.outCols}, minmax(0, 1fr))` }}
                >
                  {activeDeconvStep.accumulatedGrid.map((row, r) =>
                    row.map((val, c) => {
                      const inPatch =
                        r >= activeDeconvStep.topRow &&
                        r < activeDeconvStep.topRow + kSize &&
                        c >= activeDeconvStep.leftCol &&
                        c < activeDeconvStep.leftCol + kSize;
                      const isOverlap = activeDeconvStep.overlapMask[r][c];
                      const cellSize = deconvRes.outCols >= 6 ? 'h-8 w-8 text-[10px]' : 'h-10 w-10 text-xs';
                      return (
                        <div
                          key={`${r}-${c}`}
                          className={`grid ${cellSize} place-items-center rounded border font-bold transition-all`}
                          style={
                            isOverlap
                              ? {
                                  background: 'rgba(124, 58, 237, 0.35)',
                                  borderColor: '#A855F7',
                                  color: darkSlot ? '#F3E8FF' : '#5B21B6',
                                }
                              : inPatch
                                ? {
                                    background: 'rgba(6, 182, 212, 0.28)',
                                    borderColor: '#06B6D4',
                                    color: darkSlot ? '#ECFEFF' : '#0E7490',
                                  }
                                : {
                                    background: darkSlot ? 'rgba(30,41,59,0.7)' : '#FFFFFF',
                                    borderColor: 'rgba(148,163,184,0.28)',
                                    color: darkSlot ? '#94A3B8' : '#475569',
                                  }
                          }
                        >
                          {val}
                        </div>
                      );
                    }),
                  )}
                </div>
              </div>
            </div>
          ) : (
            <div className="flex w-full flex-col items-center gap-3">
              {/* 可点击的 FCN 跳跃连接拓扑 SVG */}
              <svg
                viewBox="0 0 540 112"
                className="w-full max-w-[530px] rounded-xl border p-2"
                style={{
                  background: darkSlot ? 'rgba(15,23,42,0.75)' : '#FFFFFF',
                  borderColor: 'rgba(148,163,184,0.28)',
                }}
              >
                {/* 主干下采样连线 */}
                <line x1="56" y1="36" x2="465" y2="36" stroke="#64748B" strokeWidth="2" />
                {[
                  { x: 20, w: 58, label: 'Input', sub: '1/1' },
                  { x: 96, w: 58, label: 'Conv1-2', sub: '1/4' },
                  { x: 174, w: 62, label: 'Pool3', sub: '1/8', click: 'fcn8' as const },
                  { x: 256, w: 62, label: 'Pool4', sub: '1/16', click: 'fcn16' as const },
                  { x: 338, w: 66, label: 'Pool5', sub: '1/32', click: 'fcn32' as const },
                ].map((node) => {
                  const hi =
                    (node.click === 'fcn32') ||
                    (node.click === 'fcn16' && (activeVariant === 'fcn16' || activeVariant === 'fcn8')) ||
                    (node.click === 'fcn8' && activeVariant === 'fcn8');
                  return (
                    <g
                      key={node.label}
                      onClick={() => node.click && setActiveVariant(node.click)}
                      style={{ cursor: node.click ? 'pointer' : 'default' }}
                    >
                      <rect
                        x={node.x}
                        y={16}
                        width={node.w}
                        height={40}
                        rx={8}
                        fill={hi ? '#4F46E5' : darkSlot ? '#1E293B' : '#F1F5F9'}
                        stroke={hi ? '#818CF8' : '#94A3B8'}
                        strokeWidth={1.5}
                      />
                      <text
                        x={node.x + node.w / 2}
                        y={34}
                        textAnchor="middle"
                        fontSize="10.5"
                        fontWeight="700"
                        fill={hi ? '#FFFFFF' : darkSlot ? '#E2E8F0' : '#1E293B'}
                      >
                        {node.label}
                      </text>
                      <text
                        x={node.x + node.w / 2}
                        y={48}
                        textAnchor="middle"
                        fontSize="9"
                        fill={hi ? '#C7D2FE' : '#94A3B8'}
                      >
                        {node.sub}
                      </text>
                    </g>
                  );
                })}

                {/* 跳跃连接路径 */}
                <path
                  d="M 371 56 L 371 88 L 472 88"
                  fill="none"
                  stroke="#059669"
                  strokeWidth="2.2"
                />
                {(activeVariant === 'fcn16' || activeVariant === 'fcn8') && (
                  <path
                    d="M 287 56 L 287 88 L 371 88"
                    fill="none"
                    stroke="#06B6D4"
                    strokeWidth="2.4"
                  />
                )}
                {activeVariant === 'fcn8' && (
                  <path
                    d="M 205 56 L 205 88 L 287 88"
                    fill="none"
                    stroke="#EC4899"
                    strokeWidth="2.4"
                  />
                )}

                <rect
                  x={430}
                  y={68}
                  width={94}
                  height={34}
                  rx={8}
                  fill="#059669"
                />
                <text
                  x={477}
                  y={84}
                  textAnchor="middle"
                  fontSize="10.5"
                  fontWeight="700"
                  fill="#FFF"
                >
                  {activeVariant.toUpperCase()} 输出
                </text>
                <text
                  x={477}
                  y={96}
                  textAnchor="middle"
                  fontSize="9"
                  fill="#D1FAE5"
                >
                  {(fcnData.fullresAcc[activeVariant] * 100).toFixed(2)}% Acc
                </text>
              </svg>

              {/* 真实 Rider 分割预测卷帘对比 */}
              <SplitCompare
                leftUrl={resolveAssetUrl(fcnData.images[compareBase])}
                rightUrl={resolveAssetUrl(fcnData.images[activeVariant])}
                leftLabel={
                  compareBase === 'gt'
                    ? 'Ground Truth 标准标注'
                    : compareBase === 'input'
                      ? 'Rider 原始图像'
                      : 'FCN-32s 粗糙掩码 (92.58%)'
                }
                rightLabel={`${activeVariant.toUpperCase()} 预测掩码 (${(
                  fcnData.fullresAcc[activeVariant] * 100
                ).toFixed(2)}%)`}
                maxWidth={430}
              />

              {/* Step 2：Rider 局部 4× 放大五宫格同步对比 */}
              {step === 2 && showRiderCrop && (
                <div className="w-full max-w-[560px] space-y-2">
                  <RiderCropGrid
                    relX={riderCrop.x}
                    relY={riderCrop.y}
                    cells={[
                      { key: 'input', label: '原图', url: resolveAssetUrl(fcnData.images.input) },
                      { key: 'gt', label: 'Ground Truth', url: resolveAssetUrl(fcnData.images.gt) },
                      { key: 'fcn32', label: 'FCN-32s', url: resolveAssetUrl(fcnData.images.fcn32) },
                      { key: 'fcn16', label: 'FCN-16s', url: resolveAssetUrl(fcnData.images.fcn16) },
                      { key: 'fcn8', label: 'FCN-8s', url: resolveAssetUrl(fcnData.images.fcn8) },
                    ]}
                  />
                  {/* 点击取样定位缩略图 + 快捷定位按钮 */}
                  <div className="flex flex-wrap items-start gap-2">
                    <RiderLocator
                      url={resolveAssetUrl(fcnData.images.input)}
                      relX={riderCrop.x}
                      relY={riderCrop.y}
                      onPick={(x, y) => setRiderCrop({ x, y })}
                    />
                    <div className="min-w-[180px] flex-1 space-y-1.5">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="mono text-[10.5px]" style={{ color: 'var(--text-muted)' }}>
                          快捷定位：
                        </span>
                        {[
                          { id: 'spoke', label: '车轮辐条', x: 0.32, y: 0.74 },
                          { id: 'helmet', label: '头盔轮廓', x: 0.5, y: 0.24 },
                          { id: 'leg', label: '人物腿部', x: 0.56, y: 0.62 },
                        ].map((spot) => (
                          <button
                            key={spot.id}
                            type="button"
                            onClick={() => setRiderCrop({ x: spot.x, y: spot.y })}
                            className="mono cursor-pointer rounded-full border px-2 py-0.5 text-[10.5px] font-semibold"
                            style={
                              Math.abs(riderCrop.x - spot.x) < 0.02 && Math.abs(riderCrop.y - spot.y) < 0.02
                                ? { borderColor: 'var(--accent-primary)', background: 'var(--accent-primary-soft)', color: 'var(--accent-primary)' }
                                : { borderColor: 'var(--border-subtle)', background: 'var(--bg-surface)', color: 'var(--text-secondary)' }
                            }
                          >
                            {spot.label}
                          </button>
                        ))}
                      </div>
                      <div className="text-[10.5px] leading-relaxed" style={{ color: 'var(--text-muted)' }}>
                        点击左侧骑手缩略图任意位置即可取样（红框 = 当前 12% 取样窗口），五宫格同步放大该区域。
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}
        </CanvasViewport>
      }
      controlsSlot={
        <>
          {step === 0 ? (
            <div className="spectral-panel space-y-3 p-3.5 text-xs">
              <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                转置卷积网格参数调节
              </div>

              <div>
                <div className="mb-1 font-medium">上采样步长 Stride ∈ {'{1, 2, 4}'}</div>
                <div className="flex gap-2">
                  {([1, 2, 4] as const).map((s) => (
                    <button
                      key={s}
                      type="button"
                      onClick={() => setStride(s)}
                      className="mono flex-1 cursor-pointer rounded-lg border py-1.5 font-bold"
                      style={
                        stride === s
                          ? { background: 'var(--accent-primary)', color: '#fff', borderColor: 'transparent' }
                          : { background: '#fff', borderColor: 'var(--border-subtle)' }
                      }
                    >
                      Stride = {s}
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <div className="mb-1 font-medium">卷积核尺寸 Kernel ∈ {'{1, 2, 3}'}</div>
                <div className="flex gap-2">
                  {([1, 2, 3] as const).map((k) => (
                    <button
                      key={k}
                      type="button"
                      onClick={() => setKSize(k)}
                      className="mono flex-1 cursor-pointer rounded-lg border py-1.5 font-bold"
                      style={
                        kSize === k
                          ? { background: 'var(--accent-secondary)', color: '#fff', borderColor: 'transparent' }
                          : { background: '#fff', borderColor: 'var(--border-subtle)' }
                      }
                    >
                      {k}×{k} 核
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <div className="mb-1 flex justify-between">
                  <span>中心核权重系数</span>
                  <span className="mono font-bold" style={{ color: 'var(--accent-primary)' }}>
                    {kernelWeight.toFixed(1)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0.5}
                  max={3.0}
                  step={0.5}
                  value={kernelWeight}
                  onChange={(e) => setKernelWeight(Number(e.target.value))}
                />
              </div>

              <SubStepScrubber
                title="逐输入元素展开累加推演"
                unitLabel="格"
                current={Math.min(cellStepIdx, Math.max(0, deconvRes.steps.length - 1))}
                total={deconvRes.steps.length}
                onChange={(i) => setCellStepIdx(i)}
                isPlaying={isPlaying}
                onTogglePlay={() => setIsPlaying((p) => !p)}
                onReset={() => setCellStepIdx(0)}
                autoPlayIntervalMs={Math.max(220, Math.round(700 / speed))}
                stepSummary={
                  activeDeconvStep
                    ? `展开输入 (${activeDeconvStep.inRow},${activeDeconvStep.inCol})=${activeDeconvStep.inVal} ⊗ 核 → 输出自 [${activeDeconvStep.topRow},${activeDeconvStep.leftCol}] 起 ${kSize}² 区域累加`
                    : undefined
                }
              />
            </div>
          ) : (
            <div className="spectral-panel space-y-3 p-3.5 text-xs">
              <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                FCN 跳跃结构切换与实测精度对照
              </div>

              <div className="grid grid-cols-3 gap-1.5">
                {(
                  [
                    ['fcn32', 'FCN-32s', '仅 Pool5'],
                    ['fcn16', 'FCN-16s', '+ Pool4'],
                    ['fcn8', 'FCN-8s', '+ Pool3/4'],
                  ] as const
                ).map(([key, name, sub]) => {
                  const active = activeVariant === key;
                  return (
                    <button
                      key={key}
                      type="button"
                      onClick={() => setActiveVariant(key)}
                      className="cursor-pointer rounded-xl border p-2 text-left transition-all"
                      style={
                        active
                          ? {
                              background: 'var(--accent-primary-soft)',
                              borderColor: 'var(--accent-primary)',
                              color: 'var(--accent-primary)',
                            }
                          : { background: '#fff', borderColor: 'var(--border-subtle)' }
                      }
                    >
                      <div className="font-bold">{name}</div>
                      <div className="text-[10px] opacity-75">{sub}</div>
                      <div className="mono mt-1 text-xs font-extrabold" style={{ color: 'var(--sem-inlier)' }}>
                        {(fcnData.fullresAcc[key] * 100).toFixed(2)}%
                      </div>
                    </button>
                  );
                })}
              </div>

              <div>
                <div className="mb-1 font-medium">卷帘左侧对比基准：</div>
                <div className="flex gap-1.5">
                  {(
                    [
                      ['gt', 'Ground Truth'],
                      ['input', 'Rider 原图'],
                      ['fcn32', 'FCN-32s 掩码'],
                    ] as const
                  ).map(([id, lbl]) => (
                    <button
                      key={id}
                      type="button"
                      onClick={() => setCompareBase(id)}
                      className="flex-1 cursor-pointer rounded-lg border px-2 py-1 text-[11px] font-semibold"
                      style={
                        compareBase === id
                          ? { background: 'var(--accent-primary)', color: '#fff', borderColor: 'transparent' }
                          : { background: '#fff', borderColor: 'var(--border-subtle)' }
                      }
                    >
                      {lbl}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          )}

          {/* 一键实验预设：H_out = (H_in - 1)·S + K */}
          <ScenarioPresetBar
            presets={[
              {
                id: 'tile',
                label: '无重叠精确平铺',
                badge: 'S2 · K2',
                observation:
                  '已切至 Stride=2、K=2：窗口步长与核尺寸相等，2×2 输入展开为 4×4 输出，窗口无缝平铺——既无重叠累加也无空洞',
                onApply: () => {
                  setStep(0);
                  setStride(2);
                  setKSize(2);
                },
              },
              {
                id: 'overlap',
                label: '重叠累加棋盘效应',
                badge: 'S2 · K3',
                observation:
                  '已切至 Stride=2、K=3：K > S 使相邻窗口在行列交界处多重累加（紫色高亮格），输出 5×5，正是棋盘伪影来源',
                onApply: () => {
                  setStep(0);
                  setStride(2);
                  setKSize(3);
                },
              },
              {
                id: 'sparse',
                label: '大步长稀疏空洞',
                badge: 'S4 · K3',
                observation:
                  '已切至 Stride=4、K=3：S > K 导致相邻窗口之间留下整行整列全 0 未覆盖间隙（输出 7×7），信息被稀疏化',
                onApply: () => {
                  setStep(0);
                  setStride(4);
                  setKSize(3);
                },
              },
            ]}
          />
        </>
      }
      formulaSlot={
        <FormulaCodeCard
          title={activeStepObj.formulaTitle ?? activeStepObj.title}
          description={activeStepObj.summary}
          formula={activeStepObj.formulaLatex ?? ''}
          pseudoCode={activeStepObj.pseudoCode}
          highlightLines={activeStepObj.highlightLines}
          liveSubstitution={deconvLive}
        />
      }
      insightSlot={
        <div className="spectral-panel space-y-2.5 p-3.5 text-xs leading-relaxed">
          <div className="font-bold" style={{ color: 'var(--text-primary)' }}>
            FCN 跳跃连接观察要点
          </div>
          <div style={{ color: 'var(--text-secondary)' }}>
            FCN-32s 直接从 1/32 深层特征上采样 32 倍，语义强但边界粗；FCN-16s 融合 Pool4、FCN-8s 再融合 Pool3，
            把浅层高分辨率边缘注入深层语义，细长结构（车轮辐条、人物腿部）边界得以恢复。
          </div>
          <div style={{ color: 'var(--text-secondary)' }}>
            转置卷积的步长与核尺寸决定输出大小 (H−1)·S+K；重叠格自动累加是棋盘伪影来源。
          </div>
          <div
            className="mono rounded-md px-2 py-1.5 text-[11px]"
            style={{ background: 'var(--bg-surface-alt)', color: 'var(--text-muted)' }}
          >
            当前 {activeVariant.toUpperCase()} · 全分辨率精度 {(fcnData.fullresAcc[activeVariant] * 100).toFixed(2)}% · mIoU{' '}
            {fcnData.models[activeVariant].eval.meanIoU.toFixed(4)}
          </div>
        </div>
      }
      stageFooterSlot={
        <ProcessFlowStrip
          title="上采样 + FCN 跳跃分镜胶片带（真实 Rider 实验图）"
          compact
          currentStep={step === 0 ? 0 : activeVariant === 'fcn32' ? 1 : activeVariant === 'fcn16' ? 2 : 3}
          onStepSelect={(i) => {
            if (i === 0) {
              setStep(0);
              return;
            }
            setActiveVariant(i === 1 ? 'fcn32' : i === 2 ? 'fcn16' : 'fcn8');
            setStep(2);
          }}
          nodes={[
            {
              id: 'input',
              title: 'Rider 输入',
              inputLabel: '原图',
              outputLabel: '待分割',
              thumbnailUrl: resolveAssetUrl(fcnData.images.input),
            },
            {
              id: 'fcn32',
              title: 'FCN-32s',
              inputLabel: 'Pool5 上采样',
              outputLabel: `${(fcnData.fullresAcc.fcn32 * 100).toFixed(1)}%`,
              thumbnailUrl: resolveAssetUrl(fcnData.images.fcn32),
            },
            {
              id: 'fcn16',
              title: 'FCN-16s',
              inputLabel: '+ Pool4',
              outputLabel: `${(fcnData.fullresAcc.fcn16 * 100).toFixed(1)}%`,
              thumbnailUrl: resolveAssetUrl(fcnData.images.fcn16),
            },
            {
              id: 'fcn8',
              title: 'FCN-8s',
              inputLabel: '+ Pool3',
              outputLabel: `${(fcnData.fullresAcc.fcn8 * 100).toFixed(1)}%`,
              thumbnailUrl: resolveAssetUrl(fcnData.images.fcn8),
            },
          ]}
        />
      }
      bottomSlot={
        <div className="spectral-card p-5">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <div className="text-sm font-bold">
              上机 4 真实训练日志：FCN-32s / 16s / 8s 五轮收敛曲线对照
            </div>
            <div className="mono text-xs" style={{ color: 'var(--text-muted)' }}>
              全分辨率评估精度：FCN-32s 92.58% → FCN-16s 96.97% → FCN-8s 97.63%
            </div>
          </div>
          <MetricChart option={chartOption} height={240} />
        </div>
      }
    />
  );
};

export default DeconvFcnLab;
