import React, { useEffect, useMemo, useRef, useState } from 'react';
import { AlgorithmWorkbench } from '../../components/workbench/AlgorithmWorkbench';
import { AlgorithmFlowchartPanel } from '../../components/workbench/AlgorithmFlowchartPanel';
import { MEANSHIFT_FLOWCHART } from './flowcharts';
import { CanvasViewport } from '../../components/workbench/CanvasViewport';
import { FormulaCodeCard, type LiveSubstitutionBlock } from '../../components/workbench/FormulaCodeCard';
import { ProcessFlowStrip } from '../../components/workbench/ProcessFlowStrip';
import { ScenarioPresetBar } from '../../components/workbench/ScenarioPresetBar';
import { SamplePicker } from '../../components/workbench/SamplePicker';
import { SplitCompare } from '../../components/workbench/SplitCompare';
import { SubStepScrubber } from '../../components/workbench/SubStepScrubber';
import { runMeanShift2D, type Point2D } from '../../core/algorithms/clustering';
import { runMeanShiftInWorker } from '../../core/workers/cvWorkerClient';
import { imageDataToThumbDataUrl } from '../../core/thumbUtils';
import {
  createSyntheticCalibrationImageData,
  loadImageAsImageData,
} from '../../core/assetLoader';
import type { PipelineStep, SampleImageItem } from '../../core/types';

const SAMPLES: SampleImageItem[] = [
  { id: 'cat', label: '猫咪色彩图', url: 'data/samples/cat.png' },
  { id: 'lena', label: 'Lena 标准图', url: 'data/samples/lena.png' },
  { id: 'eiffel1', label: '埃菲尔铁塔', url: 'data/samples/Eiffel_1.jpg' },
];

const CLUSTER_COLORS = [
  '#4F46E5',
  '#059669',
  '#E11D48',
  '#D97706',
  '#06B6D4',
  '#7C3AED',
  '#EC4899',
  '#2563EB',
];

function generateInitialPoints(): Point2D[] {
  const hubs = [
    { cx: 125, cy: 105, spread: 42, count: 22 },
    { cx: 345, cy: 95, spread: 38, count: 20 },
    { cx: 245, cy: 215, spread: 44, count: 24 },
  ];
  const pts: Point2D[] = [];
  let s = 1337;
  const rand = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
  for (const h of hubs) {
    for (let i = 0; i < h.count; i++) {
      const angle = rand() * Math.PI * 2;
      const rad = Math.sqrt(rand()) * h.spread;
      pts.push({
        x: Math.round(h.cx + Math.cos(angle) * rad),
        y: Math.round(h.cy + Math.sin(angle) * rad),
      });
    }
  }
  return pts;
}

const STEPS: PipelineStep[] = [
  {
    id: 'ms-scatter-init',
    title: '2D 特征空间采样',
    summary: '无监督密度聚类无需预先指定簇数 K；在画布上点击任意位置可动态追加新样本点',
    formulaTitle: 'Parzen 核密度估计器',
    formulaLatex: 'f_h(x) = (1 / nh^d) · Σ_{i=1}^n K( ‖(x - x_i) / h‖² )',
    pseudoCode: [
      '// 点击画布任意坐标直接向特征空间注入样本点',
      'points.push({ x: clickX, y: clickY })',
    ],
    highlightLines: [1],
  },
  {
    id: 'ms-bandwidth-search',
    title: '带宽搜索与单步漂移',
    summary: '锁定一个种子，用半径 h 查找邻域样本，以高斯权重算出下一位置',
    formulaTitle: '带宽邻域和高斯加权质心',
    formulaLatex: 'N_h(x) = \\{x_i : \\|x_i - x\\|_2 \\le h\\}, \\quad m_h(x) = \\frac{\\sum_{i\\in N_h} w_i x_i}{\\sum_{i\\in N_h} w_i} - x',
  },
  {
    id: 'ms-drift',
    title: '漂移轨迹与密度峰收敛',
    summary: '每个点以带宽 h 为半径搜索邻域样本，沿密度梯度上升方向迭代更新至局部密度峰值',
    formulaTitle: 'Mean Shift 漂移向量公式',
    formulaLatex: 'm_h(x) = [ Σ x_i · g(‖(x - x_i)/h‖²) / Σ g(‖(x - x_i)/h‖²) ] - x',
    pseudoCode: [
      'while shift > eps:',
      '  neighbors = points.filter(q => dist(curr, q) <= bandwidth)',
      '  nextCenter = weightedMean(neighbors, gaussianKernel)',
      '  curr = nextCenter',
    ],
    highlightLines: [1, 2, 3],
  },
  {
    id: 'ms-image-seg',
    title: 'Web Worker 图像色彩分割',
    summary: '将像素映射至 5D 联合空间 (x, y, R, G, B)，异步计算保边平滑与色彩同质区域合并',
    formulaTitle: '空间域 hs × 色彩域 hr 联合核函数',
    formulaLatex: 'K_{hs,hr}(p, q) = k( ‖p_s - q_s‖² / h_s² ) · k( ‖p_r - q_r‖² / h_r² )',
    pseudoCode: [
      '// 在 Web Worker 线程执行 5D (x, y, R, G, B) 漂移收敛',
      'convergedMode = meanShift5D(pixel, spatialRadius, colorRadius)',
      'segmentedImage[x, y] = convergedMode.rgb',
    ],
    highlightLines: [1, 2],
  },
];

function drawDriftArrow(ctx: CanvasRenderingContext2D, from: Point2D, to: Point2D) {
  const angle = Math.atan2(to.y - from.y, to.x - from.x);
  const head = Math.min(6, Math.hypot(to.x - from.x, to.y - from.y));
  ctx.strokeStyle = '#E11D48';
  ctx.fillStyle = '#E11D48';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(from.x, from.y);
  ctx.lineTo(to.x, to.y);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(to.x, to.y);
  ctx.lineTo(to.x - head * Math.cos(angle - 0.4), to.y - head * Math.sin(angle - 0.4));
  ctx.lineTo(to.x - head * Math.cos(angle + 0.4), to.y - head * Math.sin(angle + 0.4));
  ctx.closePath();
  ctx.fill();
}

export const MeanShiftLab: React.FC = () => {
  const [step, setStep] = useState(2);
  const [points, setPoints] = useState<Point2D[]>(generateInitialPoints);
  const [bandwidth, setBandwidth] = useState(68);
  const [animFrame, setAnimFrame] = useState(12);
  const [showSearchCircles, setShowSearchCircles] = useState(true);
  // 带宽搜索和漂移轨迹共享当前选中的种子。
  const [seedIndex, setSelectedSeed] = useState(0);
  const selectedSeed = Math.min(seedIndex, points.length - 1);

  const [selectedSample, setSelectedSample] = useState('cat');
  const [srcImg, setSrcImg] = useState<ImageData>(() =>
    createSyntheticCalibrationImageData(260, 185),
  );
  const [segResult, setSegResult] = useState<{ source: ImageData; image: ImageData } | null>(null);
  const segImg = segResult?.source === srcImg ? segResult.image : null;
  const segmentationThumb = useMemo(() => imageDataToThumbDataUrl(segImg ?? srcImg, 96), [segImg, srcImg]);
  const [spatialRadius, setSpatialRadius] = useState(7);
  const [colorRadius, setColorRadius] = useState(32);
  const [workerStats, setWorkerStats] = useState({ clusters: 0, ms: 0, busy: false });
  const [splitMode, setSplitMode] = useState(true);

  const [isPlaying, setIsPlaying] = useState(true);
  const [speed, setSpeed] = useState(1);
  const [darkSlot, setDarkSlot] = useState(false);

  const scatterCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const imgCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const ms2d = useMemo(() => runMeanShift2D(points, bandwidth, 22), [points, bandwidth]);

  useEffect(() => {
    setAnimFrame(ms2d.maxSteps);
  }, [ms2d.maxSteps]);

  // 单种子逐轮漂移由 SubStepScrubber 播放驱动（isPlaying 透传）

  // 单个选中种子的逐轮漂移微观状态
  const selectedPath = ms2d.trajectories[selectedSeed];
  const scrubberTotal = ms2d.maxSteps;
  const scrubberCurrent = Math.min(animFrame, Math.max(0, scrubberTotal - 1));

  const seedDrift = useMemo(() => {
    if (!selectedPath) return null;
    const t = step === 1 ? 0 : Math.min(animFrame, selectedPath.length - 1);
    const cur = selectedPath[t];
    const nxt = selectedPath[Math.min(t + 1, selectedPath.length - 1)];
    const shift = Math.hypot(nxt.x - cur.x, nxt.y - cur.y);
    const converged = t >= selectedPath.length - 1 || shift < 0.35;
    const neighborIdx: number[] = [];
    for (let i = 0; i < points.length; i++) {
      if (Math.hypot(points[i].x - cur.x, points[i].y - cur.y) <= bandwidth) neighborIdx.push(i);
    }
    return { t, cur, nxt, shift, converged, neighborIdx, len: selectedPath.length };
  }, [selectedPath, animFrame, bandwidth, points, step]);

  // 绘制 2D 密度漂移轨迹画布
  useEffect(() => {
    if (step === 3) return;
    const c = scatterCanvasRef.current;
    if (!c) return;
    const W = 480;
    const H = 300;
    c.width = W;
    c.height = H;
    const ctx = c.getContext('2d');
    if (!ctx) return;

    ctx.fillStyle = darkSlot ? '#11162B' : '#F8FAFC';
    ctx.fillRect(0, 0, W, H);

    // 细网格线
    ctx.strokeStyle = darkSlot ? 'rgba(148,163,184,0.12)' : 'rgba(148,163,184,0.22)';
    ctx.lineWidth = 1;
    for (let x = 0; x <= W; x += 48) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, H);
      ctx.stroke();
    }
    for (let y = 0; y <= H; y += 48) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(W, y);
      ctx.stroke();
    }

    if (step === 1 && seedDrift) {
      const { cur, nxt, neighborIdx } = seedDrift;
      const neighbors = new Set(neighborIdx);
      ctx.strokeStyle = '#059669';
      ctx.fillStyle = 'rgba(5,150,105,0.1)';
      ctx.lineWidth = 1.6;
      ctx.setLineDash([5, 3]);
      ctx.beginPath();
      ctx.arc(cur.x, cur.y, bandwidth, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.setLineDash([]);
      points.forEach((point, index) => {
        ctx.fillStyle = neighbors.has(index) ? '#059669' : 'rgba(148,163,184,0.5)';
        ctx.beginPath();
        ctx.arc(point.x, point.y, neighbors.has(index) ? 4 : 3, 0, Math.PI * 2);
        ctx.fill();
      });
      ctx.strokeStyle = darkSlot ? '#FFFFFF' : '#4F46E5';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(cur.x, cur.y, 6, 0, Math.PI * 2);
      ctx.stroke();
      drawDriftArrow(ctx, cur, nxt);
      return;
    }

    const activeIdx = step === 0 ? 0 : Math.min(animFrame, ms2d.maxSteps - 1);

    // 绘制部分代表点的搜索圆（带宽 h）
    if (step === 2 && showSearchCircles) {
      for (let i = 0; i < ms2d.trajectories.length; i += 9) {
        const path = ms2d.trajectories[i];
        const curr = path[Math.min(activeIdx, path.length - 1)];
        const color = CLUSTER_COLORS[ms2d.labels[i] % CLUSTER_COLORS.length];
        ctx.strokeStyle = color + '38';
        ctx.fillStyle = color + '0D';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.arc(curr.x, curr.y, bandwidth, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    }

    // 绘制每个点的漂移轨迹与当前质心位置
    for (let i = 0; i < ms2d.trajectories.length; i++) {
      const path = ms2d.trajectories[i];
      const lbl = ms2d.labels[i];
      const color = step === 2 ? CLUSTER_COLORS[lbl % CLUSTER_COLORS.length] : '#64748B';
      const upto = Math.min(activeIdx, path.length - 1);

      // 原始起点微点
      ctx.fillStyle = darkSlot ? 'rgba(226,232,240,0.45)' : 'rgba(71,85,105,0.42)';
      ctx.beginPath();
      ctx.arc(path[0].x, path[0].y, 2.5, 0, Math.PI * 2);
      ctx.fill();

      if (step === 2 && upto > 0) {
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(path[0].x, path[0].y);
        for (let k = 1; k <= upto; k++) {
          ctx.lineTo(path[k].x, path[k].y);
        }
        ctx.stroke();
      }

      const curr = path[upto];
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(curr.x, curr.y, 4, 0, Math.PI * 2);
      ctx.fill();
    }

    // 绘制最终收敛峰值星标
    if (step === 2) {
      ms2d.centers.forEach((center, ci) => {
        const color = CLUSTER_COLORS[ci % CLUSTER_COLORS.length];
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        for (let tip = 0; tip < 10; tip++) {
          const angle = tip * Math.PI / 5 - Math.PI / 2;
          const radius = tip % 2 === 0 ? 10 : 4.5;
          const x = center.x + Math.cos(angle) * radius;
          const y = center.y + Math.sin(angle) * radius;
          if (tip === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.closePath();
        ctx.stroke();
      });

      // 选中种子：高亮其完整漂移轨迹 + 当前带宽搜索圆 + 邻域加权点 + 漂移向量 m(x)
      if (selectedPath && seedDrift) {
        const lbl = ms2d.labels[selectedSeed];
        const color = CLUSTER_COLORS[(lbl ?? 0) % CLUSTER_COLORS.length];
        const { cur, nxt, neighborIdx, converged } = seedDrift;

        // 加粗选中轨迹
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.6;
        ctx.beginPath();
        ctx.moveTo(selectedPath[0].x, selectedPath[0].y);
        for (let k = 1; k <= seedDrift.t; k++) ctx.lineTo(selectedPath[k].x, selectedPath[k].y);
        ctx.stroke();

        // 带宽搜索圆 h
        ctx.strokeStyle = '#F59E0B';
        ctx.fillStyle = 'rgba(245, 158, 11, 0.08)';
        ctx.lineWidth = 1.4;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.arc(cur.x, cur.y, bandwidth, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.setLineDash([]);

        // 圆内参与加权平均的邻域点
        for (const ni of neighborIdx) {
          const np = points[ni];
          ctx.strokeStyle = 'rgba(34, 211, 238, 0.9)';
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.arc(np.x, np.y, 5, 0, Math.PI * 2);
          ctx.stroke();
        }

        // 当前质心大标记
        ctx.fillStyle = color;
        ctx.strokeStyle = '#FFFFFF';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(cur.x, cur.y, 6, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        // 漂移向量箭头 m(x)
        if (!converged) drawDriftArrow(ctx, cur, nxt);
      }
    }
  }, [step, ms2d, animFrame, bandwidth, showSearchCircles, darkSlot, selectedPath, seedDrift, points, selectedSeed]);

  // 加载图像并在 Worker 中计算色彩空间 Mean Shift
  useEffect(() => {
    let cancelled = false;
    const item = SAMPLES.find((s) => s.id === selectedSample);
    if (item) {
      loadImageAsImageData(item.url, 260).then((img) => {
        if (!cancelled) setSrcImg(img);
      });
    }
    return () => {
      cancelled = true;
    };
  }, [selectedSample]);

  useEffect(() => {
    if (step !== 3) return;
    let cancelled = false;
    setWorkerStats((s) => ({ ...s, busy: true }));
    runMeanShiftInWorker({
      rgba: srcImg.data,
      width: srcImg.width,
      height: srcImg.height,
      spatialRadius,
      colorRadius,
      maxIter: 5,
    }).then((res) => {
      if (cancelled) return;
      const out = new ImageData(new Uint8ClampedArray(res.segmentedRgba), srcImg.width, srcImg.height);
      setSegResult({ source: srcImg, image: out });
      setWorkerStats({ clusters: res.clusterCount, ms: res.elapsedMs, busy: false });
    });
    return () => {
      cancelled = true;
    };
  }, [step, srcImg, spatialRadius, colorRadius]);

  useEffect(() => {
    if (step === 3 && (!splitMode || !segImg) && imgCanvasRef.current) {
      const image = segImg ?? srcImg;
      imgCanvasRef.current.width = image.width;
      imgCanvasRef.current.height = image.height;
      imgCanvasRef.current.getContext('2d')?.putImageData(image, 0, 0);
    }
  }, [step, splitMode, segImg, srcImg]);

  const handleScatterClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const c = scatterCanvasRef.current;
    if (!c) return;
    const rect = c.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const x = Math.max(0, Math.min(c.width - 1, Math.floor((e.clientX - rect.left) / rect.width * c.width)));
    const y = Math.max(0, Math.min(c.height - 1, Math.floor((e.clientY - rect.top) / rect.height * c.height)));
    if (step === 1 || step === 2) {
      // 选择距点击位置最近的样本作为漂移追踪种子
      let bestIdx = 0;
      let bestD = Infinity;
      points.forEach((p, i) => {
        const d = Math.hypot(p.x - x, p.y - y);
        if (d < bestD) {
          bestD = d;
          bestIdx = i;
        }
      });
      setIsPlaying(false);
      setSelectedSeed(bestIdx);
      if (step === 2) setAnimFrame(0);
      return;
    }
    setSelectedSeed(points.length);
    setPoints((prev) => [...prev, { x, y }]);
  };

  const activeStep = STEPS[step] ?? STEPS[0];

  // 各步骤真实数值实时代入块
  let msLive: LiveSubstitutionBlock | undefined;
  if ((step === 1 || step === 2) && seedDrift) {
    msLive = {
      label: step === 1
        ? `种子 #${selectedSeed} · 带宽内 ${seedDrift.neighborIdx.length}/${points.length} 点 · 单步代入`
        : `种子 #${selectedSeed} · 第 ${seedDrift.t}/${seedDrift.len - 1} 步漂移实时代入`,
      expression: `m_h(x) = [Σ xᵢ·g(‖(x−xᵢ)/h‖²) / Σ g(·)] − x ,  h=${bandwidth}`,
      result: `当前质心 (${seedDrift.cur.x.toFixed(1)}, ${seedDrift.cur.y.toFixed(
        1,
      )}) → 下一步 (${seedDrift.nxt.x.toFixed(1)}, ${seedDrift.nxt.y.toFixed(1)}) · ‖m(x)‖=${seedDrift.shift.toFixed(
        2,
      )}`,
      verdict: seedDrift.converged
        ? '‖m(x)‖ < ε → 已收敛至局部密度峰'
        : `沿密度梯度爬坡中 · 带宽内 ${seedDrift.neighborIdx.length} 点参与加权`,
      verdictTone: seedDrift.converged ? 'success' : 'neutral',
    };
  } else if (step === 3) {
    msLive = {
      label: '5D 空间-色彩联合漂移（Worker）',
      expression: `K(p,q)=k(‖p_s−q_s‖²/${spatialRadius}²)·k(‖p_c−q_c‖²/${colorRadius}²)`,
      result: `量化色块 ${workerStats.clusters} · 耗时 ${workerStats.ms} ms`,
      verdict: workerStats.busy ? 'Worker 计算中…' : `hs=${spatialRadius} · hr=${colorRadius}`,
      verdictTone: workerStats.busy ? 'neutral' : 'success',
    };
  } else if (step === 0) {
    msLive = {
      label: '核密度估计采样集',
      expression: `f_h(x) = (1/nh^d)·Σ K(‖(x−xᵢ)/h‖²) ,  n=${points.length}`,
      result: `带宽 h=${bandwidth} → 自动收敛 ${ms2d.centers.length} 个密度簇`,
      verdict: '无需预设簇数 K，峰值数由 h 决定',
      verdictTone: 'neutral',
    };
  }

  return (
    <AlgorithmWorkbench
      title="Mean Shift 核密度漂移实验室"
      subtitle="从二维特征空间无参数峰值寻优轨迹，到 5D 空间-色彩联合域保边平滑分割"
      engine="L1"
      steps={STEPS}
      currentStep={step}
      onStepChange={setStep}
      flowchartSlot={
        <AlgorithmFlowchartPanel
          spec={MEANSHIFT_FLOWCHART}
          currentStep={step}
          onStepChange={setStep}
          liveMetrics={{ nb: `h=${bandwidth}`, merge: `${ms2d.centers.length}簇`, out: segImg ? `${workerStats.clusters}色簇` : undefined }}
        />
      }
      isPlaying={step === 2 ? isPlaying : undefined}
      onTogglePlay={step === 2 ? () => setIsPlaying((p) => !p) : undefined}
      speed={speed}
      onSpeedChange={setSpeed}
      onReset={() => {
        setPoints(generateInitialPoints());
        setSelectedSeed(0);
        setBandwidth(68);
        setSpatialRadius(7);
        setColorRadius(32);
      }}
      enableMacroTour
      toolbarExtra={
        step === 3 ? (
          <SamplePicker
            samples={SAMPLES}
            selectedId={selectedSample}
            onSelect={(item) => setSelectedSample(item.id)}
            onUploadDataUrl={(url) => {
              setSelectedSample('custom');
              loadImageAsImageData(url, 260).then(setSrcImg);
            }}
          />
        ) : undefined
      }
      stageSlot={
        <CanvasViewport
          width={step === 3 ? srcImg.width : 480}
          height={step === 3 ? srcImg.height : 300}
          darkSlot={darkSlot}
          onDarkSlotChange={setDarkSlot}
          topRightExtra={
            step === 3 ? (
              <button
                type="button"
                onClick={() => setSplitMode((v) => !v)}
                className="cursor-pointer rounded-full border px-2.5 py-1 text-xs font-semibold"
                style={{
                  background: splitMode ? 'var(--accent-primary-soft)' : 'var(--bg-surface)',
                  borderColor: splitMode ? 'var(--accent-primary)' : 'var(--border-subtle)',
                  color: splitMode ? 'var(--accent-primary)' : 'var(--text-secondary)',
                }}
              >
                {splitMode ? '卷帘对比中' : '单图全览'}
              </button>
            ) : null
          }
          captionLeft={
            step === 0
              ? '提示：直接在画布任意空白处点击即可新增样本点，实时观察核窗口半径 h 对聚类簇数量的影响'
              : step === 1
                ? '点击选择最近种子。翠绿点位于带宽圆内，红色箭头指向一步加权质心。'
                : step === 2
                  ? '播放所有样本的漂移轨迹，星标为密度峰。点击画布可跟踪一个种子。'
                  : '提示：由 Web Worker 在后台异步完成像素色彩漂移，避免主线程卡顿'
          }
          captionRight={
            step < 3
              ? `${points.length} 样本点 → 自动收敛为 ${ms2d.centers.length} 个密度簇`
              : `${workerStats.busy ? 'Worker 计算中…' : `耗时 ${workerStats.ms} ms · 量化色块 ${workerStats.clusters}`}`
          }
        >
          {step < 3 ? (
            <canvas
              ref={scatterCanvasRef}
              aria-label={activeStep.title}
              onClick={handleScatterClick}
              className={`max-w-full rounded-lg border shadow-sm ${step === 0 ? 'cursor-copy' : 'cursor-crosshair'}`}
              style={{ borderColor: 'var(--border-subtle)' }}
            />
          ) : splitMode && segImg ? (
            <SplitCompare
              leftImageData={srcImg}
              rightImageData={segImg}
              leftLabel="原始彩色图像"
              rightLabel={`Mean Shift 分割 (hr=${colorRadius})`}
              maxWidth={460}
            />
          ) : (
            <canvas ref={imgCanvasRef} className="max-h-[320px] max-w-full rounded-lg shadow-md" />
          )}
        </CanvasViewport>
      }
      controlsSlot={
        <>
          {step < 3 ? (
            <div className="spectral-panel space-y-3 p-3.5 text-xs">
              <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                2D 核密度带宽与轨迹控制
              </div>

              <div>
                <div className="mb-1 flex justify-between">
                  <span>核搜索窗口半径 h (Bandwidth)</span>
                  <span className="mono font-bold" style={{ color: 'var(--accent-primary)' }}>
                    {bandwidth} px → {ms2d.centers.length} 簇
                  </span>
                </div>
                <input
                  type="range"
                  min={22}
                  max={145}
                  step={2}
                  value={bandwidth}
                  onChange={(e) => setBandwidth(Number(e.target.value))}
                />
              </div>

              {step === 1 && seedDrift && (
                <div className="space-y-1.5 rounded-lg border p-2.5" style={{ borderColor: 'var(--border-subtle)' }}>
                  <div className="flex flex-wrap justify-between gap-x-2 font-semibold">
                    <span>种子 #{selectedSeed} · 圆内命中</span>
                    <span className="mono">{seedDrift.neighborIdx.length} / {points.length}</span>
                  </div>
                  <div className="h-1.5 overflow-hidden rounded-full" style={{ background: 'var(--bg-surface-alt)' }}>
                    <div className="h-full rounded-full"
                      style={{ width: `${seedDrift.neighborIdx.length * 100 / points.length}%`, background: 'var(--sem-inlier)' }} />
                  </div>
                  <div className="mono">
                    ({seedDrift.cur.x.toFixed(1)}, {seedDrift.cur.y.toFixed(1)}) → ({seedDrift.nxt.x.toFixed(1)}, {seedDrift.nxt.y.toFixed(1)})
                  </div>
                  <div className="mono" style={{ color: 'var(--sem-outlier)' }}>单步漂移 ‖mₕ(x)‖ = {seedDrift.shift.toFixed(2)} px</div>
                </div>
              )}

              {step === 2 && (
                <SubStepScrubber
                  title={`种子 #${selectedSeed} 逐轮漂移推演`}
                  unitLabel="步"
                  current={scrubberCurrent}
                  total={scrubberTotal}
                  onChange={setAnimFrame}
                  isPlaying={isPlaying}
                  onTogglePlay={() => setIsPlaying((p) => !p)}
                  onReset={() => setAnimFrame(0)}
                  autoPlayIntervalMs={Math.max(90, Math.round(300 / speed))}
                  stepSummary={
                    seedDrift
                      ? `t=${seedDrift.t}/${seedDrift.len - 1} · 当前 (${seedDrift.cur.x.toFixed(
                          1,
                        )}, ${seedDrift.cur.y.toFixed(1)}) · ‖m(x)‖=${seedDrift.shift.toFixed(
                          2,
                        )} · 带宽内 ${seedDrift.neighborIdx.length} 邻域点`
                      : '点击画布选择漂移追踪种子'
                  }
                />
              )}

              {step === 2 && <label className="flex cursor-pointer items-center gap-2 pt-1">
                <input
                  type="checkbox"
                  checked={showSearchCircles}
                  onChange={(e) => setShowSearchCircles(e.target.checked)}
                />
                <span>显示局部样本搜索圆 (Radius = {bandwidth}px)</span>
              </label>}

              <div className="flex gap-2 pt-1">
                <button
                  type="button"
                  onClick={() => {
                    setPoints(generateInitialPoints());
                    setSelectedSeed(0);
                  }}
                  className="flex-1 cursor-pointer rounded-lg border bg-white py-1.5 font-semibold"
                  style={{ borderColor: 'var(--border-subtle)' }}
                >
                  重置三峰分布
                </button>
                <button
                  type="button"
                  onClick={() => setPoints((prev) => prev.slice(0, Math.max(6, prev.length - 10)))}
                  className="flex-1 cursor-pointer rounded-lg border bg-white py-1.5 font-semibold"
                  style={{ borderColor: 'var(--border-subtle)' }}
                >
                  随机删减点集
                </button>
              </div>
            </div>
          ) : (
            <div className="spectral-panel space-y-3 p-3.5 text-xs">
              <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                图像空间-色彩双带宽控制 (Web Worker)
              </div>

              <div>
                <div className="mb-1 flex justify-between">
                  <span>空间邻域带宽 hs</span>
                  <span className="mono font-bold" style={{ color: 'var(--accent-primary)' }}>
                    {spatialRadius} px
                  </span>
                </div>
                <input
                  type="range"
                  min={3}
                  max={14}
                  step={1}
                  value={spatialRadius}
                  onChange={(e) => setSpatialRadius(Number(e.target.value))}
                />
              </div>

              <div>
                <div className="mb-1 flex justify-between">
                  <span>色彩相似带宽 hr（越大区域合并越强）</span>
                  <span className="mono font-bold" style={{ color: 'var(--accent-secondary)' }}>
                    {colorRadius}
                  </span>
                </div>
                <input
                  type="range"
                  min={12}
                  max={72}
                  step={2}
                  value={colorRadius}
                  onChange={(e) => setColorRadius(Number(e.target.value))}
                />
              </div>
            </div>
          )}

          {/* 一键实验预设：2D 带宽三档 */}
          {step < 3 && <ScenarioPresetBar
            presets={[
              {
                id: 'small-bw',
                label: '小带宽过分割',
                badge: 'h=30',
                observation: '已切至小带宽 h=30：观察到密度簇数量增多，原本同一峰被拆成多个碎片（过分割）',
                onApply: () => setBandwidth(30),
              },
              {
                id: 'balanced-bw',
                label: '均衡带宽',
                badge: 'h=68',
                observation: '已恢复均衡带宽 h=68：三峰结构被稳定识别，簇数量与形态最自然',
                onApply: () => setBandwidth(68),
              },
              {
                id: 'large-bw',
                label: '大带宽合并',
                badge: 'h=130',
                observation: '已切至大带宽 h=130：观察到邻近峰被合并，过粗的窗口导致簇数量明显减少（欠分割）',
                onApply: () => setBandwidth(130),
              },
            ]}
          />}
        </>
      }
      formulaSlot={
        <FormulaCodeCard
          title={activeStep.formulaTitle ?? activeStep.title}
          description={activeStep.summary}
          formula={activeStep.formulaLatex ?? ''}
          pseudoCode={activeStep.pseudoCode}
          highlightLines={activeStep.highlightLines}
          liveSubstitution={msLive}
        />
      }
      insightSlot={
        <div className="spectral-panel space-y-2.5 p-3.5 text-xs leading-relaxed">
          <div className="font-bold" style={{ color: 'var(--text-primary)' }}>
            Mean Shift 核密度观察要点
          </div>
          <div style={{ color: 'var(--text-secondary)' }}>
            Mean Shift 沿核密度梯度方向反复把种子点推向局部密度峰，无需预设簇数：
            带宽 h 越大，邻域越宽、峰越少越易合并；h 越小，峰越多越易过分割。
          </div>
          <div style={{ color: 'var(--text-secondary)' }}>
            第 3 步把 2D 点集扩展到 5D 空间-色彩联合域（hs 空间带宽 + hr 色彩带宽）做保边平滑分割，
            由 Web Worker 后台异步完成避免主线程卡顿。
          </div>
          <div
            className="mono rounded-md px-2 py-1.5 text-[11px]"
            style={{ background: 'var(--bg-surface-alt)', color: 'var(--text-muted)' }}
          >
            {step < 3
              ? `${points.length} 样本点 → ${ms2d.centers.length} 密度簇 · h=${bandwidth}`
              : `hs=${spatialRadius} · hr=${colorRadius} · ${workerStats.busy ? '计算中' : `${workerStats.ms} ms`}`}
          </div>
        </div>
      }
      stageFooterSlot={
        <ProcessFlowStrip
          title="Mean Shift 分镜胶片带"
          compact
          currentStep={step}
          onStepSelect={setStep}
          nodes={[
            {
              id: 'sample',
              title: '2D 采样',
              inputLabel: '点集',
              outputLabel: `${points.length} 样本`,
              previewNode: (
                <div className="grid h-full w-full grid-cols-4 gap-0.5 p-0.5" style={{ background: 'var(--bg-stage-light)' }}>
                  {points.slice(0, 8).map((p, i) => (
                    <span
                      key={i}
                      className="rounded-full"
                      style={{ background: `hsl(${(p.x * 3) % 360}, 70%, 60%)`, width: 6, height: 6, margin: 'auto' }}
                    />
                  ))}
                </div>
              ),
            },
            {
              id: 'search',
              title: '带宽搜索',
              inputLabel: `h=${bandwidth}`,
              outputLabel: step === 1 && seedDrift ? `邻域 ${seedDrift.neighborIdx.length}` : '静态搜索圆',
              previewNode: (
                <div className="grid h-full w-full place-items-center">
                  <span className="rounded-full border-2" style={{ width: 22, height: 22, borderColor: 'var(--accent-primary)' }} />
                </div>
              ),
            },
            {
              id: 'drift',
              title: '漂移收敛',
              inputLabel: 'x←x+m(x)',
              outputLabel: `${ms2d.centers.length} 个密度峰`,
              previewNode: (
                <div className="grid h-full w-full place-items-center text-[10px] font-bold" style={{ color: 'var(--sem-outlier)' }}>
                  →
                </div>
              ),
            },
            {
              id: 'image-seg',
              title: '5D 图像分割',
              inputLabel: '(x, y, R, G, B)',
              outputLabel: segImg ? `${workerStats.clusters} 个量化色块` : '空间 × 色彩',
              thumbnailUrl: segmentationThumb,
            },
          ]}
        />
      }
    />
  );
};

export default MeanShiftLab;
