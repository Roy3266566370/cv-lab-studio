import React, { useEffect, useMemo, useRef, useState } from 'react';
import { AlgorithmFlowchartPanel } from '../../components/workbench/AlgorithmFlowchartPanel';
import { AlgorithmWorkbench } from '../../components/workbench/AlgorithmWorkbench';
import { CanvasViewport } from '../../components/workbench/CanvasViewport';
import { CompareStage, type StageViewMode } from '../../components/workbench/CompareStage';
import { FormulaCodeCard } from '../../components/workbench/FormulaCodeCard';
import { PixelLoupe } from '../../components/workbench/PixelLoupe';
import { ProcessFlowStrip } from '../../components/workbench/ProcessFlowStrip';
import { SamplePicker } from '../../components/workbench/SamplePicker';
import { ScenarioPresetBar } from '../../components/workbench/ScenarioPresetBar';
import { SubStepScrubber } from '../../components/workbench/SubStepScrubber';
import {
  KERNEL_PRESETS,
  computeGradientFields,
  convolveGrayscale,
  inspectConvolutionWindow,
  scalarFieldToRgba,
} from '../../core/algorithms/convolution';
import { rgbaToGrayscale } from '../../core/algorithms/imageOps';
import { rgbaToThumbDataUrl } from '../../core/thumbUtils';
import {
  createSyntheticCalibrationImageData,
  loadImageAsImageData,
} from '../../core/assetLoader';
import type { PipelineStep, SampleImageItem } from '../../core/types';
import { CONV_FLOWCHART } from './flowcharts';

const SAMPLES: SampleImageItem[] = [
  { id: 'lena', label: 'Lena 标准图', url: 'data/samples/lena.png' },
  { id: 'rice', label: '米粒边缘图', url: 'data/samples/rice.png' },
  { id: 'eiffel1', label: '埃菲尔铁塔', url: 'data/samples/Eiffel_1.jpg' },
  { id: 'cat', label: '猫咪纹理', url: 'data/samples/cat.png' },
];

const STEPS: PipelineStep[] = [
  {
    id: 'sample-gray',
    title: '原图与灰度采样',
    summary: '将输入 RGB 图像转换为单通道亮度场，点击画布任意像素可锁定局部卷积观测点',
    formulaTitle: '二维离散亮度矩阵采样',
    formulaLatex: 'I(x, y) ∈ [0, 255]^{H×W}',
    pseudoCode: [
      'gray[y][x] = round(0.299 * R + 0.587 * G + 0.114 * B)',
      'patch = extractNeighborhood(gray, cx, cy, kSize)',
    ],
    highlightLines: [0],
  },
  {
    id: 'sliding-window',
    title: '3×3 / 5×5 卷积滑窗动画',
    summary: '滑窗扫描全图并实时展开「局部像素 × 卷积核权重 = 输出响应」白盒乘加计算明细',
    formulaTitle: '二维空间离散卷积定义',
    formulaLatex: 'Out(x, y) = (1 / Z) · Σ_u Σ_v K(u, v) · I(x + u, y + v)',
    pseudoCode: [
      'acc = 0',
      'for u in -r..r:',
      '  for v in -r..r:',
      '    acc += kernel[u + r][v + r] * gray[y + u][x + v]',
      'out[y][x] = clamp(acc / divisor)',
    ],
    highlightLines: [3, 4],
  },
  {
    id: 'gx-gy',
    title: '水平/垂直梯度 Gx 与 Gy',
    summary: '正梯度以棱镜青渲染、负梯度以玫红渲染，直观区分从暗到亮与从亮到暗的跃迁方向',
    formulaTitle: '一阶偏导有限差分算子',
    formulaLatex: 'G_x = ∂I/∂x ≈ K_x * I ,   G_y = ∂I/∂y ≈ K_y * I',
    pseudoCode: [
      'gx = convolve(gray, K_horizontal)  // 检测垂直走向边缘',
      'gy = convolve(gray, K_vertical)    // 检测水平走向边缘',
    ],
    highlightLines: [0, 1],
  },
  {
    id: 'edge-mag',
    title: '边缘幅值合成',
    summary: '合成各向同性梯度幅值并施加阈值分割，统计强边缘像素占比',
    formulaTitle: '梯度模长合成与二值边缘提取',
    formulaLatex: 'G(x, y) = √( G_x(x, y)² + G_y(x, y)² ) ≥ T',
    pseudoCode: [
      'mag = hypot(gx[y][x], gy[y][x])',
      'edge[y][x] = mag >= edgeThreshold ? clamp(mag) : 0',
    ],
    highlightLines: [0, 1],
  },
];

const GRAY_CHANNELS = [
  { label: 'R', weight: 0.299, color: 'var(--sem-outlier)' },
  { label: 'G', weight: 0.587, color: 'var(--sem-inlier)' },
  { label: 'B', weight: 0.114, color: 'var(--accent-primary)' },
];
const GRAY_BINS = 16;

export const ConvolutionMicroscopeLab: React.FC = () => {
  const [step, setStep] = useState(1);
  const [selectedSample, setSelectedSample] = useState(SAMPLES[0]);
  const [srcImg, setSrcImg] = useState<ImageData>(() =>
    createSyntheticCalibrationImageData(320, 240),
  );
  const [kernelId, setKernelId] = useState<string>('sobel');
  const [gradOp, setGradOp] = useState<'roberts' | 'prewitt' | 'sobel'>('sobel');
  const [gradView, setGradView] = useState<'gx' | 'gy'>('gx');
  const [edgeThreshold, setEdgeThreshold] = useState(55);

  const [focusPt, setFocusPt] = useState<{ x: number; y: number }>({ x: 140, y: 110 });
  const [isPlaying, setIsPlaying] = useState(true);
  const [speed, setSpeed] = useState(1);
  const [darkSlot, setDarkSlot] = useState(true);
  // 舞台对比模式与叠层透明度
  const [stageMode, setStageMode] = useState<StageViewMode>('single');
  const [overlayAlpha, setOverlayAlpha] = useState(0.5);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    let cancelled = false;
    loadImageAsImageData(selectedSample.url, 320).then((img) => {
      if (cancelled) return;
      setSrcImg(img);
      setFocusPt({ x: Math.floor(img.width / 2), y: Math.floor(img.height / 2) });
    });
    return () => {
      cancelled = true;
    };
  }, [selectedSample]);

  // 滑窗自动扫描动画（step 1 交由 SubStepScrubber 逐格驱动，此处仅驱动其它步动画）
  useEffect(() => {
    if (!isPlaying || step === 1) return;
    const id = window.setInterval(() => {
      setFocusPt((prev) => {
        const stepPx = Math.max(2, Math.round(4 * speed));
        let nx = prev.x + stepPx;
        let ny = prev.y;
        if (nx >= srcImg.width - 4) {
          nx = Math.min(4, srcImg.width - 1);
          ny = ny + 8 >= srcImg.height - 4 ? Math.min(4, srcImg.height - 1) : ny + 8;
        }
        return { x: nx, y: ny };
      });
    }, 55);
    return () => window.clearInterval(id);
  }, [isPlaying, step, speed, srcImg.width, srcImg.height]);

  const grayField = useMemo(
    () => rgbaToGrayscale(srcImg.data, srcImg.width, srcImg.height),
    [srcImg],
  );

  const grayDistribution = useMemo(() => {
    const bins = new Uint32Array(GRAY_BINS);
    let sum = 0;
    let sumOfSquares = 0;
    for (const value of grayField) {
      bins[value >> 4]++;
      sum += value;
      sumOfSquares += value * value;
    }
    const mean = sum / grayField.length;
    return {
      bins: Array.from(bins),
      peak: Math.max(1, ...bins),
      mean,
      standardDeviation: Math.sqrt(Math.max(0, sumOfSquares / grayField.length - mean ** 2)),
    };
  }, [grayField]);

  const focusIndex = focusPt.y * srcImg.width + focusPt.x;
  const grayValue = grayField[focusIndex];
  const grayContributions = GRAY_CHANNELS.map(({ weight }, index) => {
    const rgb = srcImg.data[focusIndex * 4 + index];
    return { rgb, value: weight * rgb };
  });

  const preset = KERNEL_PRESETS[kernelId] ?? KERNEL_PRESETS.sobel;

  const convolvedField = useMemo(
    () =>
      convolveGrayscale(
        grayField,
        srcImg.width,
        srcImg.height,
        preset.weights,
        preset.divisor,
        preset.category === 'edge',
      ),
    [grayField, srcImg.width, srcImg.height, preset],
  );

  const gradFields = useMemo(
    () => computeGradientFields(grayField, srcImg.width, srcImg.height, gradOp),
    [grayField, srcImg.width, srcImg.height, gradOp],
  );
  const focusGradVal = Math.round((gradView === 'gx' ? gradFields.gx : gradFields.gy)[focusIndex] ?? 0);

  const inspection = useMemo(
    () =>
      inspectConvolutionWindow(
        grayField,
        srcImg.width,
        srcImg.height,
        focusPt.x,
        focusPt.y,
        preset.weights,
        preset.divisor,
        preset.category === 'edge',
      ),
    [grayField, srcImg.width, srcImg.height, focusPt, preset],
  );

  // 逐格微观扫描：将整图按 SCAN_STEP 粗采样为行优先序列，供 SubStepScrubber 单步推演
  const SCAN_STEP = 4;
  const scanCols = Math.max(1, Math.ceil(srcImg.width / SCAN_STEP));
  const scanRows = Math.max(1, Math.ceil(srcImg.height / SCAN_STEP));
  const scanTotal = scanCols * scanRows;
  const scanIndex = Math.max(
    0,
    Math.min(
      scanTotal - 1,
      Math.round(focusPt.y / SCAN_STEP) * scanCols + Math.round(focusPt.x / SCAN_STEP),
    ),
  );
  const setScanFromIndex = (idx: number) => {
    setIsPlaying(false);
    const col = idx % scanCols;
    const row = Math.floor(idx / scanCols);
    setFocusPt({
      x: Math.max(0, Math.min(srcImg.width - 1, col * SCAN_STEP)),
      y: Math.max(0, Math.min(srcImg.height - 1, row * SCAN_STEP)),
    });
  };

  // 半窗半径与「复制边界」虚拟像素判定：滑窗越界处标注 Padding 来源
  const half = Math.floor(preset.size / 2);
  const isVirtualCell = (kx: number, ky: number) => {
    const sx = inspection.cx + kx - half;
    const sy = inspection.cy + ky - half;
    return sx < 0 || sy < 0 || sx >= srcImg.width || sy >= srcImg.height;
  };

  const edgePixelRatio = useMemo(() => {
    let cnt = 0;
    const mag = gradFields.magnitude;
    for (let i = 0; i < mag.length; i++) {
      if (mag[i] * 0.45 >= edgeThreshold) cnt++;
    }
    return ((cnt / Math.max(1, mag.length)) * 100).toFixed(1);
  }, [gradFields.magnitude, edgeThreshold]);

  // 灰度原图与当前步骤输出的 ImageData，用于前后对比与叠层
  const grayImageData = useMemo(
    () =>
      new ImageData(
        new Uint8ClampedArray(scalarFieldToRgba(grayField, srcImg.width, srcImg.height, { gain: 1 })),
        srcImg.width,
        srcImg.height,
      ),
    [grayField, srcImg.width, srcImg.height],
  );

  const stepImageData = useMemo(() => {
    const w = srcImg.width;
    const h = srcImg.height;
    let buf: Uint8ClampedArray;
    if (step === 0) {
      buf = scalarFieldToRgba(grayField, w, h, { gain: 1 });
    } else if (step === 1) {
      buf = scalarFieldToRgba(convolvedField, w, h, {
        gain: preset.category === 'edge' ? 0.55 : 1,
      });
    } else if (step === 2) {
      const targetField = gradView === 'gx' ? gradFields.gx : gradFields.gy;
      buf = scalarFieldToRgba(targetField, w, h, { signed: true, gain: 0.45 });
    } else {
      buf = scalarFieldToRgba(gradFields.magnitude, w, h, { threshold: edgeThreshold, gain: 0.45 });
    }
    return new ImageData(new Uint8ClampedArray(buf), w, h);
  }, [step, grayField, convolvedField, gradFields, gradView, edgeThreshold, preset, srcImg]);

  // 四步真实缩略图：灰度输入 → 滤波响应 → 梯度 Gx/Gy → 阈值边缘
  const flowThumbs = useMemo(() => {
    const w = srcImg.width;
    const h = srcImg.height;
    return {
      gray: rgbaToThumbDataUrl(scalarFieldToRgba(grayField, w, h), w, h, 96),
      response: rgbaToThumbDataUrl(
        scalarFieldToRgba(convolvedField, w, h, { gain: preset.category === 'edge' ? 0.55 : 1 }),
        w,
        h,
        96,
      ),
      grad: rgbaToThumbDataUrl(
        scalarFieldToRgba(gradView === 'gx' ? gradFields.gx : gradFields.gy, w, h, {
          signed: true,
          gain: 0.45,
        }),
        w,
        h,
        96,
      ),
      edge: rgbaToThumbDataUrl(
        scalarFieldToRgba(gradFields.magnitude, w, h, { threshold: edgeThreshold, gain: 0.45 }),
        w,
        h,
        96,
      ),
    };
  }, [srcImg, grayField, convolvedField, gradFields, gradView, edgeThreshold, preset]);

  const halfPreset = Math.floor(preset.size / 2);
  // 放大镜 gridSize 随核尺寸变化：3×3 核 → 5×5 镜（中心 2），5×5 核 → 7×7 镜（中心 3）
  const loupeHalf = preset.size === 5 ? 3 : 2;
  // 放大镜台上叠加：显示灰度数值，并高亮核覆盖窗口
  const loupeOverlay = (dx: number, dy: number, x: number, y: number) => {
    const inWindow =
      Math.abs(dx - loupeHalf) <= halfPreset && Math.abs(dy - loupeHalf) <= halfPreset;
    const inBounds = x >= 0 && y >= 0 && x < srcImg.width && y < srcImg.height;
    return {
      text: inBounds ? String(grayField[y * srcImg.width + x]) : '·',
      highlight: inWindow && inBounds,
      borderColor: inWindow && inBounds ? 'rgba(79, 70, 229, 0.7)' : undefined,
    };
  };

  // 梯度法向角（第 2、3 步用于放大镜方向箭头）：始终 atan2(Gy, Gx)，不随 gradView 互换
  const loupeAngleRad =
    step >= 2
      ? Math.atan2(
          gradFields.gy[focusPt.y * srcImg.width + focusPt.x],
          gradFields.gx[focusPt.y * srcImg.width + focusPt.x],
        )
      : undefined;

  // 渲染主画布与动态卷积滑窗标记框
  useEffect(() => {
    const c = canvasRef.current;
    if (!c) return;
    const w = srcImg.width;
    const h = srcImg.height;
    c.width = w;
    c.height = h;
    const ctx = c.getContext('2d');
    if (!ctx) return;

    ctx.putImageData(stepImageData, 0, 0);

    // 绘制滑窗显微镜聚焦框
    const boxR = step !== 0 && preset.size === 5 ? 9 : 6;
    ctx.strokeStyle = '#06B6D4';
    ctx.lineWidth = 1.8;
    ctx.strokeRect(focusPt.x - boxR, focusPt.y - boxR, boxR * 2 + 1, boxR * 2 + 1);

    ctx.strokeStyle = 'rgba(79, 70, 229, 0.75)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(focusPt.x - boxR - 6, focusPt.y);
    ctx.lineTo(focusPt.x - boxR, focusPt.y);
    ctx.moveTo(focusPt.x + boxR + 1, focusPt.y);
    ctx.lineTo(focusPt.x + boxR + 7, focusPt.y);
    ctx.stroke();
  }, [step, srcImg, stepImageData, focusPt, preset.size, stageMode]);

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const c = canvasRef.current;
    if (!c) return;
    const rect = c.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const x = Math.floor(((e.clientX - rect.left) / rect.width) * c.width);
    const y = Math.floor(((e.clientY - rect.top) / rect.height) * c.height);
    setIsPlaying(false);
    setFocusPt({
      x: Math.max(0, Math.min(c.width - 1, x)),
      y: Math.max(0, Math.min(c.height - 1, y)),
    });
  };

  const activeStep = STEPS[step] ?? STEPS[0];

  return (
    <AlgorithmWorkbench
      title="空间滤波与边缘算子 · 卷积显微镜"
      subtitle="3×3 / 5×5 离散卷积滑窗动态扫描，白盒拆解局部邻域像素与算子权重的逐项点积过程"
      engine="L1"
      steps={STEPS}
      currentStep={step}
      onStepChange={setStep}
      flowchartSlot={
        <AlgorithmFlowchartPanel
          spec={CONV_FLOWCHART}
          currentStep={step}
          onStepChange={setStep}
          liveMetrics={{
            k: preset.id,
            slide: `${inspection.cx},${inspection.cy}`,
            mag: `G=${Math.round(gradFields.magnitude[focusIndex] ?? 0)}`,
          }}
        />
      }
      isPlaying={isPlaying}
      onTogglePlay={() => setIsPlaying((p) => !p)}
      speed={speed}
      onSpeedChange={setSpeed}
      enableMacroTour
      onReset={() => {
        setIsPlaying(false);
        setKernelId('sobel');
        setGradOp('sobel');
        setEdgeThreshold(55);
        setStageMode('single');
        setFocusPt({ x: Math.floor(srcImg.width / 2), y: Math.floor(srcImg.height / 2) });
      }}
      toolbarExtra={
        <SamplePicker
          samples={SAMPLES}
          selectedId={selectedSample.id}
          onSelect={setSelectedSample}
          onUploadDataUrl={(url, label) => setSelectedSample({ id: 'custom', url, label })}
        />
      }
      stageSlot={
        <CompareStage
          beforeImageData={step === 0 ? undefined : grayImageData}
          afterImageData={stepImageData}
          beforeLabel="灰度原图"
          afterLabel={step === 0 ? '灰度亮度场' : `${preset.name} 结果`}
          mode={step === 0 ? 'single' : stageMode}
          onModeChange={setStageMode}
          overlayAlpha={overlayAlpha}
          onOverlayAlphaChange={setOverlayAlpha}
          singleSlot={
            <CanvasViewport
              width={srcImg.width}
              height={srcImg.height}
              darkSlot={darkSlot}
              onDarkSlotChange={setDarkSlot}
              captionLeft={step === 0
                ? `灰度采样点 (${focusPt.x}, ${focusPt.y}) · 点击画布查看该像素的 RGB 权重贡献`
                : `当前观测窗口中心: (${inspection.cx}, ${inspection.cy}) — 点击画布任意位置可暂停并定点解剖局部矩阵`}
              captionRight={step === 0 ? `灰度 ${grayValue} / 255` : `${preset.name} · 边缘占比 ${edgePixelRatio}%`}
            >
              <div className="flex flex-wrap items-start justify-center gap-3">
                <canvas
                  ref={canvasRef}
                  aria-label={step === 0 ? '灰度亮度场采样画布' : activeStep.title}
                  onClick={handleCanvasClick}
                  className="max-h-[340px] max-w-full cursor-crosshair rounded-lg shadow-md"
                />
                {/* 独立侧槽像素放大镜：不遮挡主图与右下角像素探针 */}
                <div className="hidden sm:block">
                  <PixelLoupe
                    imageData={grayImageData}
                    centerX={inspection.cx}
                    centerY={inspection.cy}
                    gridSize={step !== 0 && preset.size === 5 ? 7 : 5}
                    cellOverlay={step === 0 ? undefined : loupeOverlay}
                    vectorAngleRad={loupeAngleRad}
                    size={136}
                  />
                </div>
              </div>
            </CanvasViewport>
          }
        />
      }
      stageFooterSlot={
        <ProcessFlowStrip
          title="卷积显微镜分镜胶片带"
          compact
          currentStep={step}
          onStepSelect={(i) => setStep(i)}
          nodes={[
            {
              id: 'gray',
              title: '灰度输入',
              inputLabel: `RGB ${srcImg.width}×${srcImg.height}`,
              outputLabel: '亮度场 I',
              thumbnailUrl: flowThumbs.gray,
            },
            {
              id: 'window',
              title: '滑窗滤波响应',
              inputLabel: `${preset.size}×${preset.size} 邻域`,
              outputLabel: `Σ(I·K)=${inspection.rawSum}`,
              metricLabel: preset.name,
              thumbnailUrl: flowThumbs.response,
            },
            {
              id: 'grad',
              title: `有符号梯度 ${gradView.toUpperCase()}`,
              inputLabel: `K(${gradOp})`,
              outputLabel: `${gradView.toUpperCase()}=${focusGradVal >= 0 ? '+' : ''}${focusGradVal}`,
              thumbnailUrl: flowThumbs.grad,
            },
            {
              id: 'mag',
              title: '阈值二值边缘',
              inputLabel: `T=${edgeThreshold}`,
              outputLabel: `边缘 ${edgePixelRatio}%`,
              thumbnailUrl: flowThumbs.edge,
            },
          ]}
        />
      }
      controlsSlot={
        <>
          {step === 0 ? (
            <div className="spectral-panel space-y-3 p-3.5 text-xs">
              <div className="flex flex-wrap justify-between gap-x-2 font-bold" style={{ color: 'var(--text-primary)' }}>
                <span>RGB → 灰度亮度场采样分解</span>
                <span className="mono" style={{ color: 'var(--accent-primary)' }}>({focusPt.x}, {focusPt.y})</span>
              </div>
              <div className="space-y-2">
                {GRAY_CHANNELS.map(({ label, weight, color }, index) => (
                  <div key={label}>
                    <div className="mono mb-0.5 flex flex-wrap justify-between gap-x-1">
                      <span>{label} · {weight} × {grayContributions[index].rgb}</span>
                      <span className="font-semibold">{grayContributions[index].value.toFixed(2)}</span>
                    </div>
                    <div className="h-1.5 rounded" style={{ background: 'var(--bg-surface-alt)' }}>
                      <div className="h-full rounded" style={{ width: `${grayContributions[index].value / 255 * 100}%`, background: color }} />
                    </div>
                  </div>
                ))}
                <div className="mono font-bold" style={{ color: 'var(--accent-primary)' }}>
                  Gray({focusPt.x}, {focusPt.y}) = {grayValue} / 255
                </div>
              </div>
              <div>
                <div className="mb-1 font-semibold">灰度亮度分布</div>
                <svg role="img" aria-label="16 桶灰度直方图" viewBox="0 0 280 84"
                  className="h-21 w-full rounded-md" style={{ background: 'var(--bg-surface-alt)' }}>
                  <path d="M4 77H276" stroke="var(--border-strong)" />
                  {grayDistribution.bins.map((count, bin) => {
                    const barHeight = count * 68 / grayDistribution.peak;
                    const active = bin === (grayValue >> 4);
                    return (
                      <rect key={bin} x={5 + bin * 17} y={77 - barHeight} width="14" height={barHeight} rx="2"
                        fill={active ? 'var(--accent-primary)' : 'var(--accent-secondary)'} opacity={active ? 1 : 0.5}>
                        <title>{bin * 16}–{bin * 16 + 15}：{count} 像素{active ? '（当前采样）' : ''}</title>
                      </rect>
                    );
                  })}
                </svg>
                <div className="mono mt-1 flex flex-wrap justify-between gap-x-2" style={{ color: 'var(--text-muted)' }}>
                  <span>全图亮度均值 {grayDistribution.mean.toFixed(1)}</span>
                  <span>标准差 {grayDistribution.standardDeviation.toFixed(1)}</span>
                </div>
              </div>
            </div>
          ) : (
          <div className="spectral-panel space-y-2.5 p-3.5 text-xs">
            <div className="flex items-center justify-between font-bold" style={{ color: 'var(--text-secondary)' }}>
              <span>{step === 1 ? '空间卷积核选择（含 3×3 与 5×5）' : '梯度边缘算子切换'}</span>
              {step === 1 && (
                <span className="mono text-[11px]" style={{ color: 'var(--accent-primary)' }}>
                  {preset.size}×{preset.size}
                </span>
              )}
            </div>

            {step === 1 ? (
              <div className="flex flex-wrap gap-1.5">
                {Object.values(KERNEL_PRESETS).map((k) => (
                  <button
                    key={k.id}
                    type="button"
                    onClick={() => setKernelId(k.id)}
                    className="cursor-pointer rounded-full border px-2.5 py-1 text-[11.5px] font-semibold transition-all"
                    style={
                      kernelId === k.id
                        ? {
                            borderColor: 'var(--accent-primary)',
                            background: 'var(--accent-primary-soft)',
                            color: 'var(--accent-primary)',
                          }
                        : {
                            borderColor: 'var(--border-subtle)',
                            background: 'var(--bg-surface)',
                            color: 'var(--text-secondary)',
                          }
                    }
                  >
                    {k.name}
                  </button>
                ))}
              </div>
            ) : (
              <div className="space-y-2.5">
                <div className="flex flex-wrap gap-1.5">
                  {(
                    [
                      ['roberts', 'Roberts 算子'],
                      ['prewitt', 'Prewitt 算子'],
                      ['sobel', 'Sobel 算子'],
                    ] as const
                  ).map(([id, label]) => (
                    <button
                      key={id}
                      type="button"
                      onClick={() => {
                        setGradOp(id);
                        setKernelId(id);
                      }}
                      className="cursor-pointer rounded-full border px-3 py-1 text-xs font-semibold"
                      style={
                        gradOp === id
                          ? {
                              borderColor: 'var(--accent-primary)',
                              background: 'var(--accent-primary-soft)',
                              color: 'var(--accent-primary)',
                            }
                          : {
                              borderColor: 'var(--border-subtle)',
                              background: 'var(--bg-surface)',
                              color: 'var(--text-secondary)',
                            }
                      }
                    >
                      {label}
                    </button>
                  ))}
                </div>

                {step === 2 && (
                  <div className="flex gap-2">
                    <button
                      type="button"
                      onClick={() => setGradView('gx')}
                      className="flex-1 cursor-pointer rounded-lg border py-1.5 font-semibold"
                      style={
                        gradView === 'gx'
                          ? { background: 'var(--accent-primary)', color: '#fff', borderColor: 'transparent' }
                          : { background: '#fff', borderColor: 'var(--border-subtle)' }
                      }
                    >
                      水平梯度 Gx
                    </button>
                    <button
                      type="button"
                      onClick={() => setGradView('gy')}
                      className="flex-1 cursor-pointer rounded-lg border py-1.5 font-semibold"
                      style={
                        gradView === 'gy'
                          ? { background: 'var(--accent-primary)', color: '#fff', borderColor: 'transparent' }
                          : { background: '#fff', borderColor: 'var(--border-subtle)' }
                      }
                    >
                      垂直梯度 Gy
                    </button>
                  </div>
                )}

                {step === 3 && (
                  <div>
                    <div className="mb-1 flex justify-between">
                      <span>边缘响应阈值 T</span>
                      <span className="mono font-bold" style={{ color: 'var(--accent-primary)' }}>
                        {edgeThreshold}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={10}
                      max={160}
                      value={edgeThreshold}
                      onChange={(e) => setEdgeThreshold(Number(e.target.value))}
                    />
                  </div>
                )}
              </div>
            )}
          </div>
          )}

          {/* 一键实验预设 */}
          <ScenarioPresetBar
            presets={[
              {
                id: 'sobel-edge',
                label: 'Sobel 边缘锐提取',
                badge: 'Step 4',
                observation:
                  '已切换至 Sobel 强梯度 + 阈值 55：观察到仅保留结构主边缘，纹理弱响应被压除',
                onApply: () => {
                  setStep(3);
                  setGradOp('sobel');
                  setKernelId('sobel');
                  setEdgeThreshold(55);
                },
              },
              {
                id: 'gauss5',
                label: '5×5 高斯强降噪',
                badge: 'Step 2',
                observation:
                  '已切换至 5×5 高斯核（÷256）：观察到噪点被显著平滑，图像整体更柔但边缘略有扩散',
                onApply: () => {
                  setStep(1);
                  setKernelId('gaussian5');
                },
              },
              {
                id: 'laplacian-sharp',
                label: 'Laplacian 细节锐化',
                badge: 'Step 2',
                observation: '已切换至拉普拉斯锐化核：观察到边缘两侧出现亮暗过冲，细节对比增强',
                onApply: () => {
                  setStep(1);
                  setKernelId('sharpen');
                },
              },
            ]}
          />

          {/* 单步逐格扫描回放控制（仅滑窗步骤） */}
          {step === 1 && (
            <SubStepScrubber
              title="滑窗逐格扫描推演"
              unitLabel="格"
              current={scanIndex}
              total={scanTotal}
              onChange={setScanFromIndex}
              isPlaying={isPlaying}
              onTogglePlay={() => setIsPlaying((p) => !p)}
              onReset={() => setScanFromIndex(0)}
              autoPlayIntervalMs={140}
              stepSummary={`行优先逐格扫描，第 ${scanIndex + 1}/${scanTotal} 格 · 中心 (${inspection.cx}, ${inspection.cy})`}
            />
          )}
        </>
      }
      analysisSlot={
        step === 0 ? undefined : (
        /* 局部窗口 × 核权重 = 输出值 显微镜展开 */
        <div className="spectral-panel space-y-2 p-3.5 text-xs">
            <div className="flex items-center justify-between font-bold">
              <span style={{ color: 'var(--text-secondary)' }}>
                局部邻域 × 核权重（中心 {inspection.cx}, {inspection.cy}）
              </span>
              <span className="mono" style={{ color: 'var(--accent-secondary)' }}>
                OUT = {inspection.clampedOutput}
              </span>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div>
                <div className="mb-1 text-[10.5px]" style={{ color: 'var(--text-muted)' }}>
                  输入像素块 I ({preset.size}×{preset.size})
                </div>
                <div
                  className="mono grid gap-1 text-center text-[10.5px]"
                  style={{ gridTemplateColumns: `repeat(${preset.size}, minmax(0, 1fr))` }}
                >
                  {inspection.patch.map((row, ky) =>
                    row.map((v, kx) => {
                      const centerIdx = Math.floor((preset.size * preset.size) / 2);
                      const flatIdx = ky * preset.size + kx;
                      const virtual = isVirtualCell(kx, ky);
                      const sx = inspection.cx + kx - half;
                      const sy = inspection.cy + ky - half;
                      const isCenter = flatIdx === centerIdx;
                      return (
                        <div
                          key={flatIdx}
                          className="rounded border py-0.5 font-semibold"
                          title={
                            virtual
                              ? `虚拟像素：源 (${sx}, ${sy}) 越界，复制边界至 (${Math.max(
                                  0,
                                  Math.min(srcImg.width - 1, sx),
                                )}, ${Math.max(0, Math.min(srcImg.height - 1, sy))})`
                              : `源 (${sx}, ${sy})`
                          }
                          style={{
                            borderColor: isCenter
                              ? 'var(--accent-primary)'
                              : virtual
                                ? 'var(--sem-anchor)'
                                : 'var(--border-subtle)',
                            borderStyle: virtual ? 'dashed' : 'solid',
                            background: virtual
                              ? 'repeating-linear-gradient(45deg, rgba(217,119,6,0.12) 0 4px, rgba(255,255,255,0.9) 4px 8px)'
                              : '#FFFFFF',
                            color: isCenter
                              ? 'var(--accent-primary)'
                              : virtual
                                ? 'var(--sem-anchor)'
                                : 'var(--text-primary)',
                          }}
                        >
                          {v}
                        </div>
                      );
                    }),
                  )}
                </div>
                <div
                  className="mt-1 flex flex-wrap gap-x-3 gap-y-0.5 text-[9.5px]"
                  style={{ color: 'var(--text-muted)' }}
                >
                  <span className="flex items-center gap-1">
                    <span
                      className="inline-block h-2 w-2 rounded-sm border border-dashed"
                      style={{ borderColor: 'var(--sem-anchor)' }}
                    />
                    斜纹=复制边界虚拟像素
                  </span>
                  <span className="flex items-center gap-1">
                    <span
                      className="inline-block h-2 w-2 rounded-sm border"
                      style={{ borderColor: 'var(--accent-primary)' }}
                    />
                    高亮=核中心
                  </span>
                </div>
              </div>

              <div>
                <div className="mb-1 text-[10.5px]" style={{ color: 'var(--text-muted)' }}>
                  算子核 K {preset.divisor !== 1 ? `(÷${preset.divisor})` : ''}
                </div>
                <div
                  className="mono grid gap-1 text-center text-[10.5px]"
                  style={{ gridTemplateColumns: `repeat(${preset.size}, minmax(0, 1fr))` }}
                >
                  {inspection.weights.flat().map((w, idx) => (
                    <div
                      key={idx}
                      className="rounded border bg-white py-0.5 font-semibold"
                      style={{
                        borderColor: 'var(--border-subtle)',
                        color:
                          w > 0
                            ? 'var(--sem-inlier)'
                            : w < 0
                              ? 'var(--sem-outlier)'
                              : 'var(--text-muted)',
                      }}
                    >
                      {w}
                    </div>
                  ))}
                </div>
              </div>
            </div>

            {/* 逐元素乘积阵 P = I ⊙ K，随后累加求和与截断 */}
            <div>
              <div className="mb-1 text-[10.5px]" style={{ color: 'var(--text-muted)' }}>
                逐元素乘积阵 P = I ⊙ K ({preset.size}×{preset.size}) → Σ → Clamp
              </div>
              <div
                className="mono grid gap-1 text-center text-[10px]"
                style={{ gridTemplateColumns: `repeat(${preset.size}, minmax(0, 1fr))` }}
              >
                {inspection.products.map((row, ky) =>
                  row.map((p, kx) => {
                    const virtual = isVirtualCell(kx, ky);
                    return (
                      <div
                        key={ky * preset.size + kx}
                        className="rounded border py-0.5 font-semibold"
                        style={{
                          borderColor: 'var(--border-subtle)',
                          background: virtual
                            ? 'repeating-linear-gradient(45deg, rgba(217,119,6,0.10) 0 4px, rgba(241,245,255,0.9) 4px 8px)'
                            : 'var(--bg-surface)',
                          color:
                            p > 0
                              ? 'var(--sem-inlier)'
                              : p < 0
                                ? 'var(--sem-outlier)'
                                : 'var(--text-muted)',
                        }}
                      >
                        {p}
                      </div>
                    );
                  }),
                )}
              </div>
            </div>

            <div
              className="mono rounded-lg border bg-white/85 px-2.5 py-1.5 text-[11px]"
              style={{ borderColor: 'var(--border-subtle)' }}
            >
              Σ(I · K) = <strong>{inspection.rawSum}</strong>
              {preset.divisor !== 1 ? ` ÷ ${preset.divisor} = ${inspection.normalizedValue}` : ''} →{' '}
              <span style={{ color: 'var(--accent-primary)', fontWeight: 700 }}>
                Clamp[0,255] = {inspection.clampedOutput}
              </span>
            </div>
          </div>
        )
      }
      formulaSlot={
        <FormulaCodeCard
          title={activeStep.formulaTitle ?? activeStep.title}
          description={activeStep.summary}
          formula={step === 1 ? preset.formula : (activeStep.formulaLatex ?? '')}
          pseudoCode={activeStep.pseudoCode}
          highlightLines={activeStep.highlightLines}
          liveSubstitution={step === 0 ? {
            label: `采样点 (${focusPt.x}, ${focusPt.y}) · RGB → 灰度实时代入`,
            expression: `Gray = round(${GRAY_CHANNELS.map(({ weight }, index) => `${weight} × ${grayContributions[index].rgb}`).join(' + ')})`,
            result: `Gray(${focusPt.x}, ${focusPt.y}) = ${grayValue} / 255`,
          } : {
            label: `窗口中心 (${inspection.cx}, ${inspection.cy}) · ${preset.name} 实时代入`,
            expression: `Σ(I·K) = ${inspection.rawSum}${
              preset.divisor !== 1
                ? ` ÷ ${preset.divisor} = ${inspection.normalizedValue}`
                : ` = ${inspection.normalizedValue}`
            }`,
            result: `Clamp[0,255] = ${inspection.clampedOutput}`,
            verdict:
              preset.category === 'edge'
                ? Math.abs(inspection.normalizedValue) >= edgeThreshold
                  ? '判定：响应超阈值 → 强边缘'
                  : '判定：响应低于阈值 → 弱/无边缘'
                : '判定：邻域平滑 / 锐化重构像素',
            verdictTone:
              preset.category === 'edge'
                ? Math.abs(inspection.normalizedValue) >= edgeThreshold
                  ? 'success'
                  : 'neutral'
                : 'neutral',
          }}
        />
      }
      insightSlot={
        <div className="spectral-panel space-y-2.5 p-3.5 text-xs leading-relaxed">
          <div className="font-bold" style={{ color: 'var(--text-primary)' }}>
            平滑 / 锐化 / 边缘算子对比
          </div>
          <div style={{ color: 'var(--text-secondary)' }}>
            <span style={{ color: 'var(--sem-inlier)', fontWeight: 700 }}>平滑核</span>
            （均值 / 高斯）：权重全正且归一，输出为邻域加权平均，用于降噪，代价是边缘变钝。
          </div>
          <div style={{ color: 'var(--text-secondary)' }}>
            <span style={{ color: 'var(--accent-secondary)', fontWeight: 700 }}>锐化核</span>
            （拉普拉斯锐化）：中心正、四周负，等价于原图叠加二阶差分，增强边缘对比过冲。
          </div>
          <div style={{ color: 'var(--text-secondary)' }}>
            <span style={{ color: 'var(--sem-outlier)', fontWeight: 700 }}>边缘核</span>
            （Roberts / Prewitt / Sobel）：正负权重相消，输出在灰度突变处达到峰值，直接给出梯度响应。
          </div>
          <div
            className="mono rounded-md px-2 py-1.5 text-[11px]"
            style={{ background: 'var(--bg-surface-alt)', color: 'var(--text-muted)' }}
          >
            当前算子 {preset.name} · 类别 {preset.category} · 核尺寸 {preset.size}×{preset.size}
          </div>
        </div>
      }
    />
  );
};

export default ConvolutionMicroscopeLab;
