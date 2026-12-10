import React, { useEffect, useMemo, useRef, useState } from 'react';
import { AlgorithmFlowchartPanel } from '../../components/workbench/AlgorithmFlowchartPanel';
import { AlgorithmWorkbench } from '../../components/workbench/AlgorithmWorkbench';
import { CanvasViewport } from '../../components/workbench/CanvasViewport';
import { CompareStage, type StageViewMode } from '../../components/workbench/CompareStage';
import { FormulaCodeCard } from '../../components/workbench/FormulaCodeCard';
import { ProcessFlowStrip } from '../../components/workbench/ProcessFlowStrip';
import { SamplePicker } from '../../components/workbench/SamplePicker';
import { ScenarioPresetBar } from '../../components/workbench/ScenarioPresetBar';
import { SplitCompare } from '../../components/workbench/SplitCompare';
import {
  applyChannelAndGamma,
  blendImagesRgba,
  buildAffineMatrix2x3,
  warpAffineRgba,
  rgbaToGrayscale,
  traceAffineBackwardPixel,
  type ChannelMode,
} from '../../core/algorithms/imageOps';
import { imageDataToThumbDataUrl, rgbaToThumbDataUrl } from '../../core/thumbUtils';
import {
  createSyntheticCalibrationImageData,
  loadImageAsImageData,
} from '../../core/assetLoader';
import type { AlgorithmLabProps, PipelineStep, SampleImageItem } from '../../core/types';
import { AFFINE_FLOWCHART, AFFINE_TRANSFORM_FLOWCHART, RGB_GAMMA_FLOWCHART } from './flowcharts';
import { buildRgbGammaNodeVisuals } from './rgbGammaVisuals';

const SAMPLES: SampleImageItem[] = [
  { id: 'lena', label: 'Lena 标准图', url: 'data/samples/lena.png' },
  { id: 'cat', label: '猫咪纹理', url: 'data/samples/cat.png' },
  { id: 'fusion1', label: '融合源图 A', url: 'data/samples/fusion1.png' },
  { id: 'eiffel1', label: '埃菲尔铁塔', url: 'data/samples/Eiffel_1.jpg' },
];

const STEPS: PipelineStep[] = [
  {
    id: 'raw-sample',
    title: '原图采样与像素张量',
    summary: '将光学成像离散化为 H×W×3 的 uint8 像素张量，点击画布任意像素可实时探查 RGB 三通道分量与 3×3 局部采样邻域',
    formulaTitle: '三维离散图像张量与像素采样',
    formulaLatex: 'I \\in \\{0, 1, \\dots, 255\\}^{H \\times W \\times 3} , \\quad I(x, y) = [R, G, B]^\\top',
    pseudoCode: [
      'tensor = decodeRgbaImage(src)  // Shape: H × W × 3',
      '[R, G, B] = tensor[y][x]       // uint8 ∈ [0, 255]',
      'norm = [R/255, G/255, B/255]   // 归一化浮点分量',
      'Y = 0.299*R + 0.587*G + 0.114*B // 感知亮度',
    ],
    highlightLines: [0, 1],
  },
  {
    id: 'channel-gamma',
    title: '通道拆解与伽马映射',
    summary: '分离 RGB 单通道或亮度分量，并通过幂律伽马变换调节暗部/亮部动态范围',
    formulaTitle: '幂律伽马校正与加权亮度公式',
    formulaLatex: 'I_out = 255 · (I_in / 255)^γ ,  Gray = 0.299R + 0.587G + 0.114B',
    pseudoCode: [
      'for v in 0..255: lut[v] = clamp(round(255 * pow(v / 255, gamma)))',
      'gray = round(0.299 * R + 0.587 * G + 0.114 * B)',
      'dstPixel = applyChannelMask(lut[R], lut[G], lut[B], mode)',
    ],
    highlightLines: [0, 1],
  },
  {
    id: 'affine-2x3',
    title: '2×3 仿射矩阵联动',
    summary: '实时组合平移、旋转、缩放与水平错切，采用逆向双线性插值消除重采样空洞',
    formulaTitle: '二维齐次仿射变换与逆向重采样',
    formulaLatex: "[x', y']ᵀ = M_{2×3} · [x, y, 1]ᵀ ,  I'(x',y') = Bilinear(I, M⁻¹·[x',y',1]ᵀ)",
    pseudoCode: [
      'M = T(cx+tx, cy+ty) · R(θ) · S(s) · Shear(kx) · T(-cx, -cy)',
      'invM = invertAffine2x3(M)  // 逆向映射避免目标图像素空洞',
      '(sx, sy) = invM * [x, y, 1]^T',
      'dst(x, y) = bilinearInterpolate(src, sx, sy)',
    ],
    highlightLines: [0, 1, 3],
  },
  {
    id: 'alpha-blend',
    title: '双图加权线性融合',
    summary: '对两幅图像进行空间对齐与 Alpha 线性凸组合，支持卷帘对比融合前后细节',
    formulaTitle: 'Alpha 凸组合融合方程',
    formulaLatex: 'I_blend(x, y) = α · I_A(x, y) + (1 - α) · I_B(x, y) ,  α ∈ [0, 1]',
    pseudoCode: [
      'for (x, y) in viewport:',
      '  pixelB = resampleNearestOrBilinear(imgB, x, y)',
      '  out(x, y) = clamp(alpha * imgA(x, y) + (1 - alpha) * pixelB)',
    ],
    highlightLines: [2],
  },
];

const CHANNEL_OPTIONS: Array<{ id: ChannelMode; label: string }> = [
  { id: 'rgb', label: 'RGB 彩色' },
  { id: 'r', label: 'R 红通道' },
  { id: 'g', label: 'G 绿通道' },
  { id: 'b', label: 'B 蓝通道' },
  { id: 'gray', label: 'Gray 灰度' },
];

const RGB_CHANNELS = [
  { label: 'R', color: 'var(--sem-outlier)' },
  { label: 'G', color: 'var(--sem-inlier)' },
  { label: 'B', color: 'var(--accent-primary)' },
];
const RGB_BINS = 24;

function imageCenter({ width, height }: ImageData) {
  return { x: Math.floor(width / 2), y: Math.floor(height / 2) };
}

function sampleRgb({ data, width }: ImageData, x: number, y: number): [number, number, number] {
  const offset = (y * width + x) * 4;
  return [data[offset], data[offset + 1], data[offset + 2]];
}

function luminance(r: number, g: number, b: number) {
  return 0.299 * r + 0.587 * g + 0.114 * b;
}

function summarizeRgb({ data, width, height }: ImageData) {
  const count = width * height;
  const histograms = RGB_CHANNELS.map(() => new Uint32Array(RGB_BINS));
  const sums = [0, 0, 0];
  let darkest = { index: 0, value: Infinity };
  let brightest = { index: 0, value: -Infinity };
  for (let index = 0; index < count; index++) {
    const offset = index * 4;
    for (let channel = 0; channel < RGB_CHANNELS.length; channel++) {
      const value = data[offset + channel];
      sums[channel] += value;
      histograms[channel][Math.floor(value * RGB_BINS / 256)]++;
    }
    const value = luminance(data[offset], data[offset + 1], data[offset + 2]);
    if (value < darkest.value) darkest = { index, value };
    if (value > brightest.value) brightest = { index, value };
  }
  const peak = Math.max(1, ...histograms.flatMap((bins) => Array.from(bins)));
  const paths = histograms.map((bins) =>
    Array.from(bins, (count, bin) => `${6 + (bin + 0.5) * 268 / RGB_BINS},${88 - count * 80 / peak}`).join(' '),
  );
  return {
    means: sums.map((sum) => sum / count),
    paths,
    darkest: { x: darkest.index % width, y: Math.floor(darkest.index / width) },
    brightest: { x: brightest.index % width, y: Math.floor(brightest.index / width) },
  };
}

function drawSampleOverlay(
  ctx: CanvasRenderingContext2D,
  { x, y }: { x: number; y: number },
  rgb: readonly number[],
  darkSlot: boolean,
) {
  const { width, height } = ctx.canvas;
  const ink = darkSlot ? '#06B6D4' : '#4F46E5';
  const cx = x + 0.5;
  const cy = y + 0.5;
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(cx - 13, cy);
  ctx.lineTo(cx - 3, cy);
  ctx.moveTo(cx + 3, cy);
  ctx.lineTo(cx + 13, cy);
  ctx.moveTo(cx, cy - 13);
  ctx.lineTo(cx, cy - 3);
  ctx.moveTo(cx, cy + 3);
  ctx.lineTo(cx, cy + 13);
  ctx.rect(x - 1, y - 1, 3, 3);
  ctx.strokeStyle = darkSlot ? '#0F172A' : '#FFFFFF';
  ctx.lineWidth = 2.5;
  ctx.stroke();
  ctx.strokeStyle = ink;
  ctx.lineWidth = 1;
  ctx.stroke();

  const label = `(${x},${y}) RGB(${rgb.join(',')})`;
  ctx.font = '11px monospace';
  ctx.textBaseline = 'middle';
  const labelWidth = Math.min(width, Math.ceil(ctx.measureText(label).width) + 12);
  const labelX = Math.max(0, Math.min(width - labelWidth, x + 16 + labelWidth <= width ? x + 16 : x - 16 - labelWidth));
  const labelY = Math.max(0, Math.min(height - 20, y >= 27 ? y - 26 : y + 8));
  ctx.fillStyle = 'rgba(15, 23, 42, 0.88)';
  ctx.fillRect(labelX, labelY, labelWidth, 20);
  ctx.fillStyle = darkSlot ? ink : '#FFFFFF';
  ctx.fillText(label, labelX + 6, labelY + 10, Math.max(1, labelWidth - 12));
  ctx.restore();
}

export const AffinePixelLab: React.FC<AlgorithmLabProps> = ({ initialView, focusMode }) => {
  const isGammaFocus = focusMode === 'rgb-gamma';
  const isAffineFocus = focusMode === 'affine-2x3';
  const stepOffset = isAffineFocus ? 2 : 0;
  const stepEnd = isGammaFocus ? 2 : STEPS.length;
  const visibleSteps = STEPS.slice(stepOffset, stepEnd);
  const [rawStep, setRawStep] = useState(() => {
    if (isGammaFocus) return 1;
    if (isAffineFocus) return stepOffset;
    return Math.max(0, STEPS.findIndex(({ id }) => id === initialView));
  });
  const step = Math.max(stepOffset, Math.min(rawStep, stepEnd - 1));
  const localStep = step - stepOffset;
  const [selectedSample, setSelectedSample] = useState(SAMPLES[0]);
  const [srcImg, setSrcImg] = useState<ImageData>(() =>
    createSyntheticCalibrationImageData(380, 280),
  );
  const [sampleProbe, setSampleProbe] = useState(() => imageCenter(srcImg));
  const [fusionImgB, setFusionImgB] = useState<ImageData>(() =>
    createSyntheticCalibrationImageData(380, 280),
  );

  const [channelMode, setChannelMode] = useState<ChannelMode>('rgb');
  const [gamma, setGamma] = useState(1.0);

  const [tx, setTx] = useState(0);
  const [ty, setTy] = useState(0);
  const [angleDeg, setAngleDeg] = useState(-12);
  const [scale, setScale] = useState(1.05);
  const [shearX, setShearX] = useState(0.12);

  const [alpha, setAlpha] = useState(0.55);
  const [useSplitCompare, setUseSplitCompare] = useState(false);

  const [isPlaying, setIsPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [darkSlot, setDarkSlot] = useState(false);
  // 舞台前后对比模式与叠层透明度
  const [stageMode, setStageMode] = useState<StageViewMode>('single');
  const [overlayAlpha, setOverlayAlpha] = useState(0.5);
  // 仿射步骤中被点击选中的输出像素（逆向映射取点）
  const [probePixel, setProbePixel] = useState<{ x: number; y: number } | null>(null);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    let cancelled = false;
    loadImageAsImageData(selectedSample.url, 380).then((data) => {
      if (cancelled) return;
      setSrcImg(data);
      setSampleProbe(imageCenter(data));
      setProbePixel(null);
    });
    return () => {
      cancelled = true;
    };
  }, [selectedSample]);

  useEffect(() => {
    let cancelled = false;
    loadImageAsImageData('data/samples/fusion2.png', 380).then((data) => {
      if (!cancelled) setFusionImgB(data);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  // 播放动画：随当前步骤驱动对应参数平滑扫描
  useEffect(() => {
    if (!isPlaying) return;
    let t = 0;
    const id = window.setInterval(() => {
      t += 0.06 * speed;
      if (step === 0) {
        setSampleProbe({
          x: Math.round((srcImg.width - 1) * (0.5 + Math.sin(t) * 0.42)),
          y: Math.round((srcImg.height - 1) * (0.5 + Math.sin(t * 0.7) * 0.31)),
        });
      } else if (step === 1) {
        setGamma(Number((1.15 + Math.sin(t) * 0.75).toFixed(2)));
      } else if (step === 2) {
        setAngleDeg(Math.round(Math.sin(t) * 28));
        setScale(Number((1.0 + Math.cos(t * 0.8) * 0.22).toFixed(2)));
      } else if (step === 3) {
        setAlpha(Number((0.5 + Math.sin(t) * 0.45).toFixed(2)));
      }
    }, 45);
    return () => window.clearInterval(id);
  }, [isPlaying, step, speed, srcImg.width, srcImg.height]);

  const rgbSummary = useMemo(() => summarizeRgb(srcImg), [srcImg]);
  const probeRgb = useMemo(() => sampleRgb(srcImg, sampleProbe.x, sampleProbe.y), [srcImg, sampleProbe]);
  const probeLuminance = luminance(...probeRgb);

  const affineMatrix = useMemo(
    () =>
      buildAffineMatrix2x3({
        tx,
        ty,
        angleDeg,
        scale,
        shearX,
        cx: srcImg.width / 2,
        cy: srcImg.height / 2,
      }),
    [tx, ty, angleDeg, scale, shearX, srcImg.width, srcImg.height],
  );

  // 原图灰度，供双线性逆映射演算与实时代入
  const srcGray = useMemo(
    () => rgbaToGrayscale(srcImg.data, srcImg.width, srcImg.height),
    [srcImg],
  );

  const affineTrace = useMemo(() => {
    if (step !== 2 || !probePixel) return null;
    return traceAffineBackwardPixel(
      probePixel.x,
      probePixel.y,
      affineMatrix,
      srcGray,
      srcImg.width,
      srcImg.height,
    );
  }, [step, probePixel, affineMatrix, srcGray, srcImg.width, srcImg.height]);

  const outputImageData = useMemo(() => {
    const { width, height, data } = srcImg;
    if (step === 0) return srcImg;
    if (step === 1) {
      const outArr = applyChannelAndGamma(data, width, height, channelMode, gamma);
      return new ImageData(new Uint8ClampedArray(outArr), width, height);
    }
    if (step === 2) {
      const bg: [number, number, number, number] = darkSlot
        ? [17, 22, 43, 255]
        : [243, 246, 252, 255];
      const outArr = warpAffineRgba(data, width, height, affineMatrix, bg);
      return new ImageData(new Uint8ClampedArray(outArr), width, height);
    }
    const blended = blendImagesRgba(
      data,
      width,
      height,
      fusionImgB.data,
      fusionImgB.width,
      fusionImgB.height,
      alpha,
    );
    return new ImageData(new Uint8ClampedArray(blended), width, height);
  }, [srcImg, fusionImgB, step, channelMode, gamma, affineMatrix, alpha, darkSlot]);

  // 四步真实缩略图：原图采样 → 通道/伽马 → 仿射逆映射 → Alpha 融合
  const flowThumbs = useMemo(() => {
    const { width, height, data } = srcImg;
    const bg: [number, number, number, number] = darkSlot
      ? [17, 22, 43, 255]
      : [243, 246, 252, 255];
    return {
      sample: imageDataToThumbDataUrl(srcImg, 96),
      channel: rgbaToThumbDataUrl(
        applyChannelAndGamma(data, width, height, channelMode, gamma),
        width,
        height,
        96,
      ),
      affine: rgbaToThumbDataUrl(
        warpAffineRgba(data, width, height, affineMatrix, bg),
        width,
        height,
        96,
      ),
      blend: rgbaToThumbDataUrl(
        blendImagesRgba(
          data,
          width,
          height,
          fusionImgB.data,
          fusionImgB.width,
          fusionImgB.height,
          alpha,
        ),
        width,
        height,
        96,
      ),
    };
  }, [srcImg, fusionImgB, channelMode, gamma, affineMatrix, alpha, darkSlot]);

  useEffect(() => {
    const c = canvasRef.current;
    if (!c) return;
    c.width = outputImageData.width;
    c.height = outputImageData.height;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    ctx.putImageData(outputImageData, 0, 0);

    if (step === 0) drawSampleOverlay(ctx, sampleProbe, probeRgb, darkSlot);

    // 仿射步骤：在主画布叠加逆向映射指示点、2×2 邻域角与偏移信息
    if (step === 2 && affineTrace) {
      const t = affineTrace;
      ctx.save();
      ctx.lineWidth = 1;
      ctx.font = '9px "JetBrains Mono", monospace';
      ctx.textBaseline = 'bottom';
      const inkColor = darkSlot ? '#22D3EE' : '#4F46E5';
      const amber = '#F59E0B';

      // 2×2 邻域角：小方框 + 角点权重
      for (const n of t.neighbors) {
        if (n.x < 0 || n.y < 0 || n.x >= outputImageData.width || n.y >= outputImageData.height) {
          continue;
        }
        ctx.strokeStyle = 'rgba(226, 232, 240, 0.9)';
        ctx.fillStyle = 'rgba(15, 23, 42, 0.55)';
        ctx.fillRect(n.x - 3, n.y - 3, 6, 6);
        ctx.strokeRect(n.x - 3, n.y - 3, 6, 6);
        ctx.fillStyle = amber;
        ctx.fillText(n.weight.toFixed(2), n.x + 4, n.y - 2);
      }

      // 源浮点落点（琥珀空心圈）
      if (!t.outOfBounds) {
        ctx.strokeStyle = amber;
        ctx.beginPath();
        ctx.arc(t.srcX, t.srcY, 4, 0, Math.PI * 2);
        ctx.stroke();
      }

      // 目标点击像素（青色实心）
      ctx.strokeStyle = '#FFFFFF';
      ctx.fillStyle = inkColor;
      ctx.fillRect(t.dstX - 3, t.dstY - 3, 6, 6);
      ctx.strokeRect(t.dstX - 3, t.dstY - 3, 6, 6);

      // dst → src 反向映射虚线
      ctx.setLineDash([3, 2]);
      ctx.strokeStyle = inkColor;
      ctx.beginPath();
      ctx.moveTo(t.dstX, t.dstY);
      ctx.lineTo(t.srcX, t.srcY);
      ctx.stroke();
      ctx.setLineDash([]);

      // 偏移信息
      ctx.fillStyle = inkColor;
      ctx.font = '10px "JetBrains Mono", monospace';
      ctx.fillText(
        `Δ(${(t.srcX - t.dstX).toFixed(1)}, ${(t.srcY - t.dstY).toFixed(1)}) → ${t.interpolated.toFixed(1)}`,
        Math.min(t.dstX + 8, outputImageData.width - 130),
        Math.max(11, t.dstY - 8),
      );
      ctx.restore();
    }
  }, [outputImageData, step, affineTrace, darkSlot, sampleProbe, probeRgb, stageMode, useSplitCompare]);

  const handleStepChange = (localIndex: number) => {
    if (localIndex < 0 || localIndex >= visibleSteps.length) return;
    const nextStep = localIndex + stepOffset;
    setRawStep(nextStep);
    if (nextStep !== 2) setProbePixel(null);
  };

  const selectSamplePoint = (point: { x: number; y: number }) => {
    setIsPlaying(false);
    setSampleProbe(point);
  };

  const handleReset = () => {
    setIsPlaying(false);
    setChannelMode('rgb');
    setGamma(1.0);
    setTx(0);
    setTy(0);
    setAngleDeg(0);
    setScale(1.0);
    setShearX(0);
    setAlpha(0.5);
    setStageMode('single');
    setProbePixel(null);
    setSampleProbe(imageCenter(srcImg));
  };

  // 点击画布时按当前步骤记录原图采样点或仿射逆映射取点
  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const target = e.currentTarget;
    const rect = target.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const x = Math.max(
      0,
      Math.min(target.width - 1, Math.floor(((e.clientX - rect.left) / rect.width) * target.width)),
    );
    const y = Math.max(
      0,
      Math.min(target.height - 1, Math.floor(((e.clientY - rect.top) / rect.height) * target.height)),
    );
    if (step === 0) selectSamplePoint({ x, y });
    if (step === 2) setProbePixel({ x, y });
  };

  const activeStep = STEPS[step] ?? STEPS[0];
  const rgbGammaNodeVisuals = useMemo(
    () => (isGammaFocus ? buildRgbGammaNodeVisuals({ channelMode, gamma }) : undefined),
    [isGammaFocus, channelMode, gamma],
  );
  const flowchart = isGammaFocus ? RGB_GAMMA_FLOWCHART : isAffineFocus ? AFFINE_TRANSFORM_FLOWCHART : AFFINE_FLOWCHART;
  const title = isGammaFocus
    ? '灰度与 RGB 通道映射（像素探针 + 伽马 LUT）'
    : isAffineFocus ? '2×3 仿射变换与双图加权融合沙盒' : '像素探针与仿射变换沙盒';
  const subtitle = isGammaFocus
    ? '用像素探针检查 RGB 和亮度分量，再调节伽马查找表观察暗部与高光。'
    : isAffineFocus
      ? '拖动仿射矩阵参数观察逆向重采样，切换到双图融合比较不同 Alpha 权重。'
      : '从 RGB 传感器像素张量、幂律伽马变换到 2×3 齐次仿射矩阵与双图融合';
  const stripTitle = isGammaFocus
    ? '像素采样与伽马映射'
    : isAffineFocus ? '仿射变换与 Alpha 融合' : '像素探针与仿射分镜胶片带';

  return (
    <AlgorithmWorkbench
      title={title}
      subtitle={subtitle}
      engine="L1"
      steps={visibleSteps}
      currentStep={localStep}
      onStepChange={handleStepChange}
      flowchartSlot={
        <AlgorithmFlowchartPanel
          spec={flowchart}
          nodeVisuals={rgbGammaNodeVisuals}
          currentStep={localStep}
          onStepChange={handleStepChange}
          liveMetrics={{
            gamma: `γ=${gamma.toFixed(2)}`,
            lut: `γ=${gamma.toFixed(2)}`,
            build: `θ=${angleDeg}°`,
            blend: `α=${alpha.toFixed(2)}`,
          }}
        />
      }
      isPlaying={isPlaying}
      onTogglePlay={() => setIsPlaying((p) => !p)}
      speed={speed}
      onSpeedChange={setSpeed}
      onReset={handleReset}
      enableMacroTour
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
          beforeImageData={step === 0 ? undefined : srcImg}
          afterImageData={outputImageData}
          beforeLabel={step === 0 ? '原图 RGB' : '原图'}
          afterLabel={step === 0 ? '原图采样探针' : `${activeStep.title} 结果`}
          mode={step === 0 ? 'single' : stageMode}
          onModeChange={setStageMode}
          overlayAlpha={overlayAlpha}
          onOverlayAlphaChange={setOverlayAlpha}
          singleSlot={
            <CanvasViewport
              width={outputImageData.width}
              height={outputImageData.height}
              darkSlot={darkSlot}
              onDarkSlotChange={setDarkSlot}
              topRightExtra={
                step === 3 ? (
                  <button
                    type="button"
                    onClick={() => setUseSplitCompare((v) => !v)}
                    className="cursor-pointer rounded-full border px-2.5 py-1 text-xs font-semibold"
                    style={{
                      background: useSplitCompare ? 'var(--accent-primary-soft)' : 'var(--bg-surface)',
                      borderColor: useSplitCompare ? 'var(--accent-primary)' : 'var(--border-subtle)',
                      color: useSplitCompare ? 'var(--accent-primary)' : 'var(--text-secondary)',
                    }}
                  >
                    {useSplitCompare ? '退出卷帘对比' : '开启卷帘对比'}
                  </button>
                ) : null
              }
              captionLeft={step === 0
                ? '点击原图选取像素，查看 RGB 分量与 3×3 局部邻域。'
                : '移动鼠标通过右下角探针实时读取像素坐标与通道响应；支持本地上传自定义图片验证。'}
              captionRight={`${outputImageData.width} × ${outputImageData.height} · REALTIME`}
            >
              {step === 3 && useSplitCompare ? (
                <SplitCompare
                  leftImageData={srcImg}
                  rightImageData={outputImageData}
                  leftLabel="原图 A (α=1.0)"
                  rightLabel={`融合结果 (α=${alpha.toFixed(2)})`}
                  maxWidth={440}
                />
              ) : (
                <canvas
                  ref={canvasRef}
                  aria-label={step === 0 ? '原图采样探针' : `${activeStep.title} 结果`}
                  onClick={handleCanvasClick}
                  className="max-h-[340px] max-w-full cursor-crosshair rounded-lg shadow-sm"
                />
              )}
            </CanvasViewport>
          }
        />
      }
      controlsSlot={
        <>
          {step === 0 && (
            <div className="spectral-panel space-y-3 p-3.5 text-xs">
              <div className="font-bold" style={{ color: 'var(--text-primary)' }}>图像张量与像素采样</div>
              <dl className="grid grid-cols-2 gap-1.5 sm:grid-cols-3">
                {[
                  ['张量维度 H×W×3', `${srcImg.height}×${srcImg.width}×3`],
                  ['总像素数', (srcImg.width * srcImg.height).toLocaleString('zh-CN')],
                  ['通道位深', 'uint8 (0–255)'],
                ].map(([label, value]) => (
                  <div key={label} className="rounded-md px-2 py-1.5" style={{ background: 'var(--bg-surface-alt)' }}>
                    <dt style={{ color: 'var(--text-muted)' }}>{label}</dt>
                    <dd className="mono font-bold" style={{ color: 'var(--text-primary)' }}>{value}</dd>
                  </div>
                ))}
              </dl>

              <div>
                <div className="mb-1 font-semibold">RGB 三通道亮度分布</div>
                <svg role="img" aria-label="RGB 三通道亮度分布直方图与当前采样标记" viewBox="0 0 280 96"
                  className="h-24 w-full rounded-md" style={{ background: 'var(--bg-surface-alt)' }}>
                  <path d="M6 88H274" stroke="var(--border-strong)" />
                  {RGB_CHANNELS.map(({ label, color }, index) => (
                    <polyline key={label} points={rgbSummary.paths[index]} fill="none" stroke={color} strokeWidth="1.7" opacity="0.68" />
                  ))}
                  {RGB_CHANNELS.map(({ label, color }, index) => (
                    <line key={label} x1={6 + probeRgb[index] * 268 / 255} x2={6 + probeRgb[index] * 268 / 255}
                      y1={7 + index * 5} y2="88" stroke={color} strokeWidth="1.5" strokeDasharray={`${index + 2} 3`}>
                      <title>{label} = {probeRgb[index]}</title>
                    </line>
                  ))}
                </svg>
                <dl className="mt-1 grid grid-cols-3 gap-2">
                  {RGB_CHANNELS.map(({ label, color }, index) => (
                    <div key={label}>
                      <div className="flex flex-wrap justify-between gap-x-1">
                        <dt style={{ color: 'var(--text-muted)' }}>{label} 均值</dt>
                        <dd className="mono font-semibold">{rgbSummary.means[index].toFixed(1)}</dd>
                      </div>
                      <div className="mt-1 h-0.5 rounded" style={{ background: 'var(--bg-surface-alt)' }}>
                        <div className="h-full rounded" style={{ width: `${rgbSummary.means[index] / 255 * 100}%`, background: color }} />
                      </div>
                    </div>
                  ))}
                </dl>
              </div>

              <div>
                <div className="mb-1.5 flex flex-wrap justify-between gap-x-2 font-semibold">
                  <span>3×3 局部像素矩阵</span>
                  <span className="mono" style={{ color: 'var(--accent-primary)' }}>({sampleProbe.x}, {sampleProbe.y})</span>
                </div>
                <div className="grid grid-cols-[6rem_minmax(0,1fr)] gap-3">
                  <div className="grid grid-cols-3 gap-1" aria-label="3×3 原图像素色块，边界使用最近像素">
                    {Array.from({ length: 9 }, (_, index) => {
                      const x = Math.max(0, Math.min(srcImg.width - 1, sampleProbe.x + index % 3 - 1));
                      const y = Math.max(0, Math.min(srcImg.height - 1, sampleProbe.y + Math.floor(index / 3) - 1));
                      const color = `rgb(${sampleRgb(srcImg, x, y).join(', ')})`;
                      return (
                        <div key={index} title={`(${x}, ${y}) ${color}`} className="aspect-square rounded border"
                          style={{
                            background: color,
                            borderColor: index === 4 ? 'var(--accent-primary)' : 'var(--border-subtle)',
                            boxShadow: index === 4 ? 'inset 0 0 0 1px var(--bg-surface-solid)' : undefined,
                          }} />
                      );
                    })}
                  </div>
                  <div className="min-w-0 space-y-1">
                    {RGB_CHANNELS.map(({ label, color }, index) => (
                      <div key={label}>
                        <div className="mono flex flex-wrap justify-between gap-x-1">
                          <span>{label} {probeRgb[index]}</span>
                          <span style={{ color: 'var(--text-muted)' }}>{(probeRgb[index] / 255).toFixed(3)}</span>
                        </div>
                        <div className="h-1 rounded" style={{ background: 'var(--bg-surface-alt)' }}>
                          <div className="h-full rounded" style={{ width: `${probeRgb[index] / 255 * 100}%`, background: color }} />
                        </div>
                      </div>
                    ))}
                    <div className="mono font-semibold">感知亮度 Y = {probeLuminance.toFixed(1)}</div>
                  </div>
                </div>
              </div>

              <div className="flex flex-wrap gap-1.5">
                {[
                  { label: '采样中心点', point: imageCenter(srcImg) },
                  { label: '采样最亮像素', point: rgbSummary.brightest },
                  { label: '采样最暗像素', point: rgbSummary.darkest },
                ].map(({ label, point }) => (
                  <button key={label} type="button" onClick={() => selectSamplePoint(point)}
                    className="cursor-pointer rounded-full border px-2.5 py-1 font-semibold hover:border-indigo-400"
                    style={{ borderColor: 'var(--border-subtle)', background: 'var(--bg-surface-solid)', color: 'var(--accent-primary)' }}>
                    {label}
                  </button>
                ))}
              </div>
            </div>
          )}

          {step === 1 && (
            <div className="spectral-panel space-y-3 p-3.5 text-xs">
              <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                通道分离与伽马非线性校正
              </div>
              <div className="flex flex-wrap gap-1.5">
                {CHANNEL_OPTIONS.map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => setChannelMode(opt.id)}
                    className="cursor-pointer rounded-full border px-2.5 py-1 text-xs font-semibold"
                    style={
                      channelMode === opt.id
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
                    {opt.label}
                  </button>
                ))}
              </div>

              <div>
                <div className="mb-1 flex justify-between font-medium">
                  <span>伽马指数 γ（&lt;1 提亮暗部，&gt;1 压暗高光）</span>
                  <span className="mono font-bold" style={{ color: 'var(--accent-primary)' }}>
                    {gamma.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0.25}
                  max={2.8}
                  step={0.05}
                  value={gamma}
                  onChange={(e) => setGamma(Number(e.target.value))}
                />
              </div>

              {/* 伽马映射曲线微型可视化 */}
              <div className="flex items-center gap-3 rounded-lg border bg-white/75 p-2.5" style={{ borderColor: 'var(--border-subtle)' }}>
                <svg width="72" height="72" viewBox="0 0 72 72" className="shrink-0 rounded border border-slate-200 bg-slate-50">
                  <line x1="0" y1="72" x2="72" y2="0" stroke="#CBD5E1" strokeDasharray="3 3" />
                  <polyline
                    fill="none"
                    stroke="#4F46E5"
                    strokeWidth="2"
                    points={Array.from({ length: 25 }, (_, i) => {
                      const x = i / 24;
                      const y = Math.pow(x, gamma);
                      return `${(x * 72).toFixed(1)},${((1 - y) * 72).toFixed(1)}`;
                    }).join(' ')}
                  />
                </svg>
                <div className="text-[11px] leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                  <div>中灰输入 <span className="mono font-semibold">128</span> 映射输出：</div>
                  <div className="mono mt-0.5 text-sm font-bold" style={{ color: 'var(--accent-primary)' }}>
                    {Math.round(Math.pow(128 / 255, gamma) * 255)} / 255
                  </div>
                </div>
              </div>
            </div>
          )}

          {step === 2 && (
            <div className="spectral-panel space-y-2.5 p-3.5 text-xs">
              <div className="flex items-center justify-between font-bold" style={{ color: 'var(--text-secondary)' }}>
                <span>2×3 仿射参数控制</span>
                <span className="mono text-[11px]" style={{ color: 'var(--accent-primary)' }}>
                  逆向双线性重采样
                </span>
              </div>

              {[
                { label: '旋转角 θ (°)', val: angleDeg, set: setAngleDeg, min: -90, max: 90, step: 1, fmt: `${angleDeg}°` },
                { label: '缩放尺度 s', val: scale, set: setScale, min: 0.4, max: 1.8, step: 0.05, fmt: `${scale.toFixed(2)}x` },
                { label: '水平错切 kx', val: shearX, set: setShearX, min: -0.6, max: 0.6, step: 0.02, fmt: shearX.toFixed(2) },
                { label: '水平平移 tx (px)', val: tx, set: setTx, min: -120, max: 120, step: 2, fmt: `${tx}px` },
                { label: '垂直平移 ty (px)', val: ty, set: setTy, min: -90, max: 90, step: 2, fmt: `${ty}px` },
              ].map((ctrl) => (
                <div key={ctrl.label}>
                  <div className="mb-0.5 flex justify-between">
                    <span>{ctrl.label}</span>
                    <span className="mono font-semibold">{ctrl.fmt}</span>
                  </div>
                  <input
                    type="range"
                    min={ctrl.min}
                    max={ctrl.max}
                    step={ctrl.step}
                    value={ctrl.val}
                    onChange={(e) => ctrl.set(Number(e.target.value))}
                  />
                </div>
              ))}

              {/* 实时 2x3 矩阵显示 */}
              <div className="pt-1">
                <div className="mb-1 text-[11px] font-semibold" style={{ color: 'var(--text-muted)' }}>
                  当前齐次仿射矩阵 M (2×3)：
                </div>
                <div className="mono grid grid-cols-3 gap-1.5 text-center text-[11.5px]">
                  {affineMatrix.flat().map((v, idx) => (
                    <div
                      key={idx}
                      className="rounded border bg-white px-2 py-1 font-semibold"
                      style={{
                        borderColor: idx % 3 === 2 ? 'var(--accent-secondary)' : 'var(--border-subtle)',
                        color: idx % 3 === 2 ? 'var(--accent-secondary)' : 'var(--accent-primary)',
                      }}
                    >
                      {v.toFixed(3)}
                    </div>
                  ))}
                </div>
              </div>

              {/* 逆向映射 2×2 双线性权重网格（点击画布后出现） */}
              {affineTrace && (
                <div
                  className="mt-1 rounded-lg border p-2.5"
                  style={{ borderColor: 'var(--border-subtle)', background: 'rgba(255,255,255,0.6)' }}
                >
                  <div className="mb-1.5 flex items-center justify-between">
                    <span className="font-semibold" style={{ color: 'var(--text-secondary)' }}>
                      点击像素 ({affineTrace.dstX}, {affineTrace.dstY}) 的逆映射
                    </span>
                    <span
                      className="mono text-[10.5px]"
                      style={{ color: affineTrace.outOfBounds ? 'var(--sem-outlier)' : 'var(--sem-inlier)' }}
                    >
                      {affineTrace.outOfBounds ? '源坐标越界' : `源 (${affineTrace.srcX.toFixed(2)}, ${affineTrace.srcY.toFixed(2)})`}
                    </span>
                  </div>
                  <div className="grid grid-cols-2 gap-1.5">
                    {affineTrace.neighbors.map((n, idx) => (
                      <div
                        key={idx}
                        className="mono rounded border px-2 py-1 text-[10.5px]"
                        style={{
                          borderColor: 'var(--border-subtle)',
                          background: 'var(--bg-surface)',
                          color: 'var(--text-secondary)',
                        }}
                      >
                        <div className="flex justify-between">
                          <span style={{ color: 'var(--text-muted)' }}>
                            ({n.x},{n.y})
                          </span>
                          <span style={{ color: 'var(--accent-primary)' }}>w={n.weight.toFixed(3)}</span>
                        </div>
                        <div className="font-semibold" style={{ color: 'var(--text-primary)' }}>
                          px={Number.isInteger(n.value) ? n.value : Math.round(n.value)}
                        </div>
                      </div>
                    ))}
                  </div>
                  <div className="mt-1.5 text-[10.5px]" style={{ color: 'var(--text-muted)' }}>
                    可分离权重 wx=({affineTrace.weights.wx0.toFixed(2)},{affineTrace.weights.wx1.toFixed(2)}) ·
                    wy=({affineTrace.weights.wy0.toFixed(2)},{affineTrace.weights.wy1.toFixed(2)}) ·
                    插值=<span className="font-bold" style={{ color: 'var(--accent-primary)' }}>{affineTrace.interpolated.toFixed(2)}</span>
                  </div>
                </div>
              )}
            </div>
          )}

          {step === 3 && (
            <div className="spectral-panel space-y-3 p-3.5 text-xs">
              <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                双图 Alpha 融合比例控制
              </div>
              <div>
                <div className="mb-1 flex justify-between">
                  <span>源图 A 权重 α</span>
                  <span className="mono font-bold" style={{ color: 'var(--accent-primary)' }}>
                    α = {alpha.toFixed(2)} / (1-α) = {(1 - alpha).toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.02}
                  value={alpha}
                  onChange={(e) => setAlpha(Number(e.target.value))}
                />
              </div>
              <div className="grid grid-cols-2 gap-2">
                {[
                  { label: '仅源图 A', val: 1.0 },
                  { label: '等权融合 0.5', val: 0.5 },
                  { label: '偏重图 B 0.25', val: 0.25 },
                  { label: '仅目标图 B', val: 0.0 },
                ].map((preset) => (
                  <button
                    key={preset.label}
                    type="button"
                    onClick={() => setAlpha(preset.val)}
                    className="cursor-pointer rounded-lg border bg-white px-2.5 py-1.5 font-semibold transition-colors hover:border-indigo-400"
                    style={{ borderColor: 'var(--border-subtle)' }}
                  >
                    {preset.label}
                  </button>
                ))}
              </div>
            </div>
          )}

          {step === 2 && (
            <ScenarioPresetBar
              presets={[
                {
                  id: 'rotate',
                  label: '纯旋转 −25°',
                  badge: 'θ',
                  observation: '已载入纯旋转：观察 2×3 矩阵的 cos/sin 项落位，图像绕中心旋转，四角外区域回填背景色',
                  onApply: () => {
                    setAngleDeg(-25);
                    setScale(1.0);
                    setShearX(0);
                    setTx(0);
                    setTy(0);
                  },
                },
                {
                  id: 'shear',
                  label: '水平错切对比',
                  badge: 'kx',
                  observation: '已载入纯错切 kx=0.35：第一行第二列出现非零项，竖直边被推成斜面，用于对比仿射中的剪切分量',
                  onApply: () => {
                    setAngleDeg(0);
                    setScale(1.0);
                    setShearX(0.35);
                    setTx(0);
                    setTy(0);
                  },
                },
                {
                  id: 'combo',
                  label: '旋转+缩放+错切',
                  badge: '复合',
                  observation: '已载入三参数复合并叠加平移：观察多个分量在同一次矩阵乘法中同时生效，逆向映射保采样完整',
                  onApply: () => {
                    setAngleDeg(-12);
                    setScale(1.05);
                    setShearX(0.12);
                    setTx(30);
                    setTy(-20);
                  },
                },
              ]}
            />
          )}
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
            step === 0
              ? {
                  label: `采样像素 (${sampleProbe.x}, ${sampleProbe.y}) 实时张量读数`,
                  expression: `I(${sampleProbe.x}, ${sampleProbe.y}) = [${probeRgb.join(', ')}] → norm [${probeRgb.map((value) => (value / 255).toFixed(3)).join(', ')}]`,
                  result: `亮度 Y = ${probeLuminance.toFixed(1)} / 255`,
                  verdict: probeLuminance < 85 ? '偏暗区域' : probeLuminance >= 170 ? '高光区域' : '中间调',
                }
              : affineTrace
              ? {
                  label: `输出像素 (${affineTrace.dstX}, ${affineTrace.dstY}) 逆向映射实时代入`,
                  expression: `M⁻¹·[${affineTrace.dstX}, ${affineTrace.dstY}, 1]ᵀ = (${affineTrace.srcX.toFixed(
                    2,
                  )}, ${affineTrace.srcY.toFixed(2)})`,
                  result: `I = Σ vᵢ·wᵢ = ${affineTrace.interpolated.toFixed(2)}`,
                  verdict: affineTrace.outOfBounds
                    ? '判定：源坐标越界，回填背景色'
                    : '判定：落于有效 2×2 邻域，双线性插值成立',
                  verdictTone: affineTrace.outOfBounds ? 'danger' : 'success',
                }
              : undefined
          }
        />
      }
      insightSlot={
        <div className="spectral-panel space-y-2.5 p-3.5 text-xs leading-relaxed">
          <div className="font-bold" style={{ color: 'var(--text-primary)' }}>
            {isGammaFocus ? '像素采样与伽马观察要点' : isAffineFocus ? '仿射重采样与融合观察要点' : '像素探针与仿射观察要点'}
          </div>
          {!isAffineFocus && (
            <div style={{ color: 'var(--text-secondary)' }}>
              伽马变换是幂律非线性映射：γ&lt;1 提亮暗部、γ&gt;1 压暗高光，常用于显示器校正与动态范围调整。
            </div>
          )}
          {!isGammaFocus && (
            <>
              <div style={{ color: 'var(--text-secondary)' }}>
                仿射变换用 2×3 齐次矩阵组合平移/旋转/缩放/错切；采用「逆向映射 + 双线性插值」避免目标图像出现采样空洞。
              </div>
              <div style={{ color: 'var(--text-secondary)' }}>
                Alpha 融合是逐像素凸组合 α·A + (1-α)·B，α 在 0~1 间线性过渡两幅图。
              </div>
            </>
          )}
          <div
            className="mono rounded-md px-2 py-1.5 text-[11px]"
            style={{ background: 'var(--bg-surface-alt)', color: 'var(--text-muted)' }}
          >
            {!isAffineFocus && `通道 ${channelMode.toUpperCase()} · γ=${gamma.toFixed(2)}`}
            {!isAffineFocus && !isGammaFocus && ' · '}
            {!isGammaFocus && `α=${alpha.toFixed(2)}`}
          </div>
        </div>
      }
      stageFooterSlot={
        <ProcessFlowStrip
          title={stripTitle}
          compact
          currentStep={localStep}
          onStepSelect={handleStepChange}
          nodes={[
            {
              id: 'sample',
              title: '原图采样',
              inputLabel: 'RGB',
              outputLabel: `${srcImg.width}×${srcImg.height}`,
              thumbnailUrl: flowThumbs.sample,
            },
            {
              id: 'channel',
              title: '通道/伽马',
              inputLabel: 'γ 幂律',
              outputLabel: channelMode.toUpperCase(),
              thumbnailUrl: flowThumbs.channel,
            },
            {
              id: 'affine',
              title: '仿射逆映射',
              inputLabel: 'M⁻¹',
              outputLabel: '双线性',
              thumbnailUrl: flowThumbs.affine,
            },
            {
              id: 'blend',
              title: 'Alpha 融合',
              inputLabel: 'A⊕B',
              outputLabel: `α=${alpha.toFixed(2)}`,
              thumbnailUrl: flowThumbs.blend,
            },
          ].slice(stepOffset, stepEnd)}
        />
      }
    />
  );
};

export default AffinePixelLab;
