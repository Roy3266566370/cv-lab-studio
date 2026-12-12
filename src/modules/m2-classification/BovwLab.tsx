import { useLabJson } from '../../components/workbench/useLabResource';
import React, { useEffect, useMemo, useRef, useState } from 'react';
import { AlgorithmFlowchartPanel } from '../../components/workbench/AlgorithmFlowchartPanel';
import { AlgorithmWorkbench } from '../../components/workbench/AlgorithmWorkbench';
import { CanvasViewport } from '../../components/workbench/CanvasViewport';
import { FormulaCodeCard, type LiveSubstitutionBlock } from '../../components/workbench/FormulaCodeCard';
import { ProcessFlowStrip } from '../../components/workbench/ProcessFlowStrip';
import { SubStepScrubber } from '../../components/workbench/SubStepScrubber';
import { MatrixHeatmap } from '../../components/charts/MatrixHeatmap';
import { MetricChart } from '../../components/charts/MetricChart';
import { runKMeans2DTrace, type Point2D } from '../../core/algorithms/clustering';
import type { PipelineStep } from '../../core/types';
import { BOVW_FLOWCHART } from './flowcharts';

interface BovwComparisonRow {
  name: string;
  dimensions: string;
  correct_count: string;
  test_count: string;
  accuracy: string;
  macro_f1: string;
  extraction_seconds: string;
}

interface BovwAsset {
  classes: string[];
  trainCount: number;
  testCount: number;
  comparison: BovwComparisonRow[];
  confusions: Record<'sift50' | 'kaze50' | 'fusion100' | 'sift100' | 'kaze100', number[][]>;
}

const WORD_PALETTE = [
  '#4F46E5',
  '#06B6D4',
  '#059669',
  '#D97706',
  '#E11D48',
  '#7C3AED',
  '#EC4899',
  '#2563EB',
  '#14B8A6',
  '#F97316',
];

function generateDescriptorCloud(): Point2D[] {
  const anchors = [
    [95, 78],
    [215, 68],
    [355, 86],
    [135, 195],
    [275, 182],
    [385, 205],
  ];
  const pts: Point2D[] = [];
  let s = 202610;
  const rand = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
  for (const [ax, ay] of anchors) {
    for (let i = 0; i < 16; i++) {
      const ang = rand() * Math.PI * 2;
      const rad = Math.sqrt(rand()) * 42;
      pts.push({
        x: Math.max(24, Math.min(456, Math.round(ax + Math.cos(ang) * rad))),
        y: Math.max(24, Math.min(256, Math.round(ay + Math.sin(ang) * rad))),
      });
    }
  }
  return pts;
}

const STEPS: PipelineStep[] = [
  {
    id: 'local-desc',
    title: '局部特征采样',
    summary: '从 7 类自然场景图像中密集提取局部不变描述子（SIFT 128D / KAZE 64D），投射至特征空间',
    formulaTitle: '无序局部描述子集合提取',
    formulaLatex: 'X_img = { d₁, d₂, …, d_m } ,   d_i ∈ ℝ^{128} (SIFT) ∪ ℝ^{64} (KAZE)',
  },
  {
    id: 'kmeans-vocab',
    title: 'K-Means 视觉词典聚类',
    summary: '在训练集描述子上迭代 K-Means，将连续高维空间划分为 K 个 Voronoi 视觉单词（Visual Words）',
    formulaTitle: 'K-Means 词典质心最小化目标',
    formulaLatex: 'min_{μ_1..μ_K} Σ_{i=1}^N min_{k ∈ {1..K}} ‖ d_i - μ_k ‖₂²',
    pseudoCode: [
      'centers = initRandomDescriptors(trainPool, K)',
      'for iter in 1..maxIter:',
      '  labels[i] = argmin_k || desc[i] - centers[k] ||_2',
      '  centers[k] = mean(desc[labels == k])',
    ],
    highlightLines: [2, 3],
  },
  {
    id: 'hist-binning',
    title: '特征量化落桶（词频直方图）',
    summary: '将单张图像的每个特征点归入最近的视觉单词桶并做 L1 归一化，编码为定长 K 维向量',
    formulaTitle: '软/硬分配词频统计与 L1 归一化',
    formulaLatex: 'h_k = |{ d_i ∈ I : NN(d_i) = μ_k }| ,   ĥ = h / (‖h‖₁ + ε)',
  },
  {
    id: 'svm-ablation',
    title: 'SVM 分类与多特征消融',
    summary: '训练线性核平衡权重 SVM，对比 SIFT50 / KAZE50 / SIFT50+KAZE50 融合词袋的准确率差异',
    formulaTitle: '多特征词袋拼接融合与线性一对多 SVM',
    formulaLatex: 'z_fusion = StandardScaler([ ĥ_SIFT50 ∥ ĥ_KAZE50 ]) ∈ ℝ^{100} ,  ŷ = argmax_c (w_cᵀ z + b_c)',
  },
];

const CONF_TABS: Array<{
  key: 'fusion100' | 'sift50' | 'kaze50' | 'sift100' | 'kaze100';
  name: string;
}> = [
  { key: 'fusion100', name: 'SIFT50+KAZE50 融合' },
  { key: 'sift50', name: 'SIFT-50' },
  { key: 'kaze50', name: 'KAZE-50' },
  { key: 'sift100', name: 'SIFT-100' },
  { key: 'kaze100', name: 'KAZE-100' },
];

export const BovwLab: React.FC = () => {
  const [step, setStep] = useState(1);
  const [vocabK, setVocabK] = useState(6);
  // 子步索引：每轮迭代拆为「A 拍=归属分配」「B 拍=质心移动」两拍，kmSub = iter*2 + beat
  const [kmSub, setKmSub] = useState(1);
  const [binProgress, setBinProgress] = useState(96);

  const [bovwAsset, setBovwAsset] = useState<BovwAsset | null>(null);
  const [activeConfKey, setActiveConfKey] =
    useState<'fusion100' | 'sift50' | 'kaze50' | 'sift100' | 'kaze100'>('fusion100');
  const [selectedCell, setSelectedCell] = useState<[number, number] | null>([0, 0]);

  const [isPlaying, setIsPlaying] = useState(true);
  const [speed, setSpeed] = useState(1);
  const [darkSlot, setDarkSlot] = useState(false);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const points = useMemo(generateDescriptorCloud, []);

  const assetNotice = useLabJson<BovwAsset>('data/m2-classify/bovw.json', setBovwAsset);

  const kmeansHistory = useMemo(
    () => runKMeans2DTrace(points, vocabK, 10, 42),
    [points, vocabK],
  );

  useEffect(() => {
    setKmSub(Math.max(1, (kmeansHistory.length - 1) * 2));
  }, [kmeansHistory.length]);

  const kmIterIdx = Math.min(kmeansHistory.length - 1, Math.floor(kmSub / 2));
  const kmBeat = kmSub % 2;
  const kmTotal = Math.max(2, kmeansHistory.length * 2);

  useEffect(() => {
    if (!isPlaying) return;
    const id = window.setInterval(() => {
      if (step === 1 && kmeansHistory.length > 0) {
        setKmSub((prev) => (prev + 1) % (kmeansHistory.length * 2));
      } else if (step === 2) {
        setBinProgress((prev) => (prev >= points.length ? 4 : Math.min(points.length, prev + 1)));
      }
    }, Math.max(120, Math.round(320 / speed)));
    return () => window.clearInterval(id);
  }, [isPlaying, step, speed, kmeansHistory.length, points.length]);

  const activeKmState =
    kmeansHistory[Math.min(kmIterIdx, Math.max(0, kmeansHistory.length - 1))];

  // B 拍：当前分配下各簇均值即质心将移动到的新位置（用于位移虚线箭头）
  const kmUpdatedCenters = useMemo(() => {
    if (!activeKmState) return null;
    const sx = new Float64Array(vocabK);
    const sy = new Float64Array(vocabK);
    const cnt = new Int32Array(vocabK);
    for (let i = 0; i < points.length; i++) {
      const c = activeKmState.labels[i];
      if (c < 0 || c >= vocabK) continue;
      sx[c] += points[i].x;
      sy[c] += points[i].y;
      cnt[c] += 1;
    }
    return activeKmState.centers.map((ctr, c) =>
      cnt[c] > 0 ? { x: sx[c] / cnt[c], y: sy[c] / cnt[c] } : ctr,
    );
  }, [activeKmState, points, vocabK]);

  // 代表性样本点：本轮距所属质心最远者，展示其到最近与次近质心的 L2 距离对比
  const repDist = useMemo(() => {
    if (!activeKmState) return null;
    let worstIdx = 0;
    let worstD = -1;
    for (let i = 0; i < points.length; i++) {
      const ctr = activeKmState.centers[activeKmState.labels[i]];
      if (!ctr) continue;
      const d = Math.hypot(points[i].x - ctr.x, points[i].y - ctr.y);
      if (d > worstD) {
        worstD = d;
        worstIdx = i;
      }
    }
    const p = points[worstIdx];
    const dists = activeKmState.centers
      .map((ctr, k) => ({ k, d: Math.hypot(p.x - ctr.x, p.y - ctr.y) }))
      .sort((a, b) => a.d - b.d);
    return {
      idx: worstIdx,
      nearestK: dists[0].k,
      nearestD: dists[0].d,
      secondK: dists[1]?.k ?? -1,
      secondD: dists[1]?.d ?? 0,
    };
  }, [activeKmState, points]);

  // 绘制特征空间聚类与逐点量化落桶直方图动画
  useEffect(() => {
    if (step === 3) return;
    const c = canvasRef.current;
    if (!c) return;
    const W = 480;
    const H = 290;
    c.width = W;
    c.height = H;
    const ctx = c.getContext('2d');
    if (!ctx) return;

    ctx.fillStyle = darkSlot ? '#11162B' : '#F8FAFC';
    ctx.fillRect(0, 0, W, H);

    if (step === 0 || step === 1) {
      for (let i = 0; i < points.length; i++) {
        const p = points[i];
        const lbl = activeKmState ? activeKmState.labels[i] : 0;
        const col =
          step === 0
            ? darkSlot
              ? '#94A3B8'
              : '#64748B'
            : WORD_PALETTE[lbl % WORD_PALETTE.length];

        if (step === 1 && activeKmState) {
          const center = activeKmState.centers[lbl];
          ctx.strokeStyle = col + '2E';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(p.x, p.y);
          ctx.lineTo(center.x, center.y);
          ctx.stroke();
        }

        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.arc(p.x, p.y, 3.3, 0, Math.PI * 2);
        ctx.fill();
      }

      if (step === 1 && activeKmState) {
        activeKmState.centers.forEach((ctr, k) => {
          const col = WORD_PALETTE[k % WORD_PALETTE.length];
          ctx.fillStyle = col;
          ctx.strokeStyle = '#FFFFFF';
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(ctr.x, ctr.y, 8, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();

          ctx.fillStyle = '#FFFFFF';
          ctx.font = 'bold 9px sans-serif';
          ctx.textAlign = 'center';
          ctx.fillText(`W${k + 1}`, ctr.x, ctr.y + 3);
        });

        // B 拍：质心从当前位置移动到各簇均值新坐标，绘制位移虚线箭头
        if (kmBeat === 1 && kmUpdatedCenters) {
          ctx.save();
          ctx.setLineDash([4, 3]);
          activeKmState.centers.forEach((oldC, k) => {
            const newC = kmUpdatedCenters[k];
            const col = WORD_PALETTE[k % WORD_PALETTE.length];
            ctx.strokeStyle = col;
            ctx.lineWidth = 1.8;
            ctx.beginPath();
            ctx.moveTo(oldC.x, oldC.y);
            ctx.lineTo(newC.x, newC.y);
            ctx.stroke();
            // 新质心空心环
            ctx.setLineDash([]);
            ctx.strokeStyle = col;
            ctx.lineWidth = 1.4;
            ctx.beginPath();
            ctx.arc(newC.x, newC.y, 6, 0, Math.PI * 2);
            ctx.stroke();
            ctx.setLineDash([4, 3]);
          });
          ctx.restore();
        }
      }
      return;
    }

    // Step 2: 上半区特征点逐点扫描 + 下半区视觉词频直方图增长动画
    const finalKm = kmeansHistory[kmeansHistory.length - 1];
    if (!finalKm) return;
    const counts = new Array<number>(vocabK).fill(0);
    const limit = Math.min(binProgress, points.length);

    for (let i = 0; i < points.length; i++) {
      const p = points[i];
      const lbl = finalKm.labels[i];
      const counted = i < limit;
      if (counted) counts[lbl]++;

      ctx.fillStyle = counted
        ? WORD_PALETTE[lbl % WORD_PALETTE.length]
        : 'rgba(148, 163, 184, 0.25)';
      ctx.beginPath();
      ctx.arc(p.x, p.y * 0.52, counted ? 3.5 : 2.5, 0, Math.PI * 2);
      ctx.fill();
    }

    // 视觉词质心（上半区，y*0.52 缩放）小环标注，供落桶连线
    const centroidPt = (k: number) => {
      const c = finalKm.centers[k];
      return c ? { x: c.x, y: c.y * 0.52 } : null;
    };
    finalKm.centers.forEach((c, k) => {
      const col = WORD_PALETTE[k % WORD_PALETTE.length];
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(c.x, c.y * 0.52, 6, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = col;
      ctx.font = 'bold 8px sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(`W${k + 1}`, c.x, c.y * 0.52 - 8);
    });

    // 当前正在落桶的样本点：连线至最近视觉词并高亮该柱
    const curIdx = limit - 1;
    let curLabel = -1;
    if (curIdx >= 0 && curIdx < points.length) {
      const p = points[curIdx];
      const lbl = finalKm.labels[curIdx];
      curLabel = lbl;
      const cen = centroidPt(lbl);
      if (cen) {
        ctx.save();
        ctx.strokeStyle = WORD_PALETTE[lbl % WORD_PALETTE.length];
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(p.x, p.y * 0.52);
        ctx.lineTo(cen.x, cen.y);
        ctx.stroke();
        ctx.restore();
      }
      ctx.strokeStyle = '#FDE047';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(p.x, p.y * 0.52, 5.5, 0, Math.PI * 2);
      ctx.stroke();
    }

    // 绘制下半部直方图柱子
    const baseY = H - 28;
    const maxBarH = 105;
    const barSlotW = (W - 60) / vocabK;
    const maxCnt = Math.max(12, ...counts);

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.45)';
    ctx.beginPath();
    ctx.moveTo(24, baseY);
    ctx.lineTo(W - 24, baseY);
    ctx.stroke();

    for (let k = 0; k < vocabK; k++) {
      const bh = (counts[k] / maxCnt) * maxBarH;
      const bx = 30 + k * barSlotW + barSlotW * 0.16;
      const bw = barSlotW * 0.68;
      const col = WORD_PALETTE[k % WORD_PALETTE.length];

      ctx.fillStyle = col;
      ctx.fillRect(bx, baseY - bh, bw, bh);

      // 当前落桶词柱体发光边框（+1 动态高亮）
      if (k === curLabel) {
        ctx.save();
        ctx.strokeStyle = '#FDE047';
        ctx.lineWidth = 2;
        ctx.shadowColor = '#FDE047';
        ctx.shadowBlur = 8;
        ctx.strokeRect(bx - 1, baseY - bh - 1, bw + 2, bh + 2);
        ctx.restore();
      }

      ctx.fillStyle = darkSlot ? '#E2E8F0' : '#1E293B';
      ctx.font = 'bold 10px monospace';
      ctx.textAlign = 'center';
      ctx.fillText(String(counts[k]), bx + bw / 2, baseY - bh - 5);
      ctx.fillStyle = darkSlot ? '#94A3B8' : '#64748B';
      ctx.fillText(`W${k + 1}`, bx + bw / 2, baseY + 14);
    }
  }, [step, points, activeKmState, kmeansHistory, vocabK, binProgress, darkSlot, kmBeat, kmUpdatedCenters]);

  const ablationChartOption = useMemo(() => {
    const rows = bovwAsset?.comparison ?? [];
    return {
      tooltip: { trigger: 'axis' },
      grid: { left: 48, right: 24, top: 28, bottom: 32 },
      xAxis: {
        type: 'category',
        data: rows.map((r) => r.name),
        axisLabel: { fontSize: 11 },
      },
      yAxis: { type: 'value', name: '准确率 (%)', min: 0, max: 100 },
      series: [
        {
          name: '测试集准确率 (%)',
          type: 'bar',
          barWidth: 32,
          data: rows.map((r) => ({
            value: Number(( Number(r.accuracy) * 100 ).toFixed(2)),
            itemStyle: {
              color: r.name.includes('+') ? '#4F46E5' : '#06B6D4',
              borderRadius: [6, 6, 0, 0],
            },
          })),
        },
      ],
    };
  }, [bovwAsset]);

  const accuracyFor = (name: string) => {
    const row = bovwAsset?.comparison.find(item => item.name === name);
    return row ? `${(Number(row.accuracy) * 100).toFixed(2)}%` : '—';
  };
  const fusionAccuracy = accuracyFor('SIFT50+KAZE50');
  const activeMatrix = bovwAsset?.confusions?.[activeConfKey] ?? [];
  const activeComparisonName = activeConfKey === 'fusion100' ? 'SIFT50+KAZE50' : activeConfKey.toUpperCase();
  const activeComparison = bovwAsset?.comparison.find((row) => row.name === activeComparisonName);
  const activeStep = STEPS[step];
  const finalKm = kmeansHistory[kmeansHistory.length - 1];

  // 各步骤「真实数值实时代入」块
  let bovwLive: LiveSubstitutionBlock | undefined;
  if (step === 1 && repDist && activeKmState) {
    bovwLive = {
      label: `样本特征 #${repDist.idx} 的最近质心 L2 距离对比`,
      expression: `‖d−W${repDist.nearestK + 1}‖₂=${repDist.nearestD.toFixed(1)}  vs  ‖d−W${
        repDist.secondK + 1
      }‖₂=${repDist.secondD.toFixed(1)}`,
      result: `argmin_k → W${repDist.nearestK + 1}（领先 ${Math.max(
        0,
        repDist.secondD - repDist.nearestD,
      ).toFixed(1)}）`,
      verdict: `K=${vocabK} · 本轮惯量 SSE=${activeKmState.inertia}`,
      verdictTone: 'neutral',
    };
  } else if (step === 2 && finalKm) {
    const curIdx = Math.min(binProgress, points.length) - 1;
    if (curIdx >= 0 && curIdx < points.length) {
      const lbl = finalKm.labels[curIdx];
      bovwLive = {
        label: `特征点 #${curIdx} 硬分配落桶实时代入`,
        expression: `NN(d_${curIdx}) = argmin_k ‖d_${curIdx} − μ_k‖₂ = W${lbl + 1}`,
        result: `词桶计数 h[${lbl + 1}] += 1`,
        verdict: `已编码 ${Math.min(binProgress, points.length)}/${points.length} 个特征点`,
        verdictTone: 'neutral',
      };
    }
  } else if (step === 0) {
    bovwLive = {
      label: '局部描述子集合（当前可视化样本）',
      expression: `X_img = { d₁, d₂, …, d_${points.length} }`,
      result: 'SIFT 128D ∪ KAZE 64D，降维投射至 2D',
      verdict: `${points.length} 个特征点已投射`,
      verdictTone: 'neutral',
    };
  } else if (step === 3) {
    bovwLive = {
      label: '多特征词袋拼接 + 线性一对多 SVM',
      expression: 'z = StandardScaler([ ĥ_SIFT50 ∥ ĥ_KAZE50 ]) ∈ ℝ¹⁰⁰',
      result: 'ŷ = argmax_c ( w_cᵀz + b_c )',
      verdict: `SIFT50+KAZE50 融合准确率 ${fusionAccuracy}`,
      verdictTone: 'success',
    };
  }

  const handleStepChange = (index: number) => {
    setStep(index);
    if (index === 2) setBinProgress(12);
  };

  return (
    <AlgorithmWorkbench
      resourceNotice={assetNotice}
      title="BoVW 视觉词袋分类流水线"
      subtitle="从无序局部特征集 K-Means 词典构建、直方图量化落桶，到上机 3 真实 7 类场景 SIFT+KAZE 融合消融"
      engine="L1+L3"
      steps={STEPS}
      currentStep={step}
      onStepChange={handleStepChange}
      flowchartSlot={
        <AlgorithmFlowchartPanel
          spec={BOVW_FLOWCHART}
          currentStep={step}
          onStepChange={handleStepChange}
          liveMetrics={{
            km: `K=${vocabK}`,
            hist: 'L1 归一化',
            svm: activeComparison ? `${(Number(activeComparison.accuracy) * 100).toFixed(2)}%` : undefined,
          }}
        />
      }
      isPlaying={step === 1 || step === 2 ? isPlaying : undefined}
      onTogglePlay={step === 1 || step === 2 ? () => setIsPlaying((p) => !p) : undefined}
      speed={speed}
      onSpeedChange={setSpeed}
      onReset={() => {
        setVocabK(6);
        setBinProgress(points.length);
      }}
      enableMacroTour
      stageSlot={
        <CanvasViewport
          width={480}
          height={290}
          darkSlot={darkSlot}
          onDarkSlotChange={setDarkSlot}
          enableAutoCanvasProbe={false}
          captionLeft={
            step === 3
              ? '点击混淆矩阵任意单元格可查看对应场景类别对的真实样本分类与误判数量'
              : '彩色大圆点代表 K-Means 学得的视觉单词质心 (Visual Words)，柱高代表图像落入各单词桶的频次'
          }
          captionRight={
            step === 1 && activeKmState
              ? `K=${vocabK} · Iter ${activeKmState.iter}/${kmeansHistory.length} · SSE=${activeKmState.inertia}`
              : `训练集 ${bovwAsset?.trainCount ?? '—'} 张 / 测试集 ${bovwAsset?.testCount ?? '—'} 张 (${bovwAsset?.classes.length ?? '—'} 类场景)`
          }
        >
          {step === 3 && bovwAsset ? (
            <div className="w-full rounded-xl bg-white/90 p-3">
              <MatrixHeatmap
                labels={bovwAsset.classes}
                matrix={activeMatrix}
                mode="confusion"
                selectedCell={selectedCell}
                onSelectCell={(r, c) => setSelectedCell([r, c])}
              />
            </div>
          ) : (
            <canvas ref={canvasRef} className="max-w-full rounded-lg border shadow-sm" style={{ borderColor: 'var(--border-subtle)' }} />
          )}
        </CanvasViewport>
      }
      controlsSlot={
        <>
          <div className="spectral-panel space-y-3 p-3.5 text-xs">
            <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
              视觉词典与消融模型控制
            </div>

            {step < 3 ? (
              <>
                <div>
                  <div className="mb-1 flex justify-between">
                    <span>视觉词典大小 K (Visual Words)</span>
                    <span className="mono font-bold" style={{ color: 'var(--accent-primary)' }}>
                      K = {vocabK}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={3}
                    max={10}
                    step={1}
                    value={vocabK}
                    onChange={(e) => setVocabK(Number(e.target.value))}
                  />
                </div>

                {step === 1 && (
                  <SubStepScrubber
                    title="K-Means 双拍子步推演"
                    unitLabel="拍"
                    current={Math.min(kmTotal - 1, kmSub)}
                    total={kmTotal}
                    onChange={(i) => {
                      setIsPlaying(false);
                      setKmSub(i);
                    }}
                    isPlaying={isPlaying}
                    onTogglePlay={() => setIsPlaying((p) => !p)}
                    onReset={() => setKmSub(0)}
                    autoPlayIntervalMs={320}
                    stepSummary={
                      activeKmState
                        ? `第 ${activeKmState.iter} 轮 · ${
                            kmBeat === 0
                              ? 'A 拍：特征点连线归属最近质心'
                              : 'B 拍：质心移动至本簇均值（虚线箭头）'
                          }`
                        : undefined
                    }
                  />
                )}

                {step === 2 && (
                  <SubStepScrubber
                    title="特征点逐点落桶推演"
                    unitLabel="个"
                    current={Math.max(0, Math.min(points.length, binProgress) - 1)}
                    total={points.length}
                    onChange={(i) => {
                      setIsPlaying(false);
                      setBinProgress(i + 1);
                    }}
                    isPlaying={isPlaying}
                    onTogglePlay={() => setIsPlaying((p) => !p)}
                    onReset={() => setBinProgress(1)}
                    autoPlayIntervalMs={120}
                    stepSummary={`已落桶 ${Math.min(binProgress, points.length)}/${points.length} 个特征点，黄色高亮点连线至最近视觉词并令对应柱 +1`}
                  />
                )}
              </>
            ) : (
              <div className="space-y-2.5">
                <div className="flex flex-wrap gap-1.5">
                  {CONF_TABS.map((t) => (
                    <button
                      key={t.key}
                      type="button"
                      onClick={() => setActiveConfKey(t.key)}
                      className="cursor-pointer rounded-full border px-2.5 py-1 text-[11.5px] font-semibold"
                      style={
                        activeConfKey === t.key
                          ? {
                              background: 'var(--accent-primary)',
                              color: '#fff',
                              borderColor: 'transparent',
                            }
                          : { background: '#fff', borderColor: 'var(--border-subtle)' }
                      }
                    >
                      {t.name}
                    </button>
                  ))}
                </div>

                {selectedCell && bovwAsset && activeMatrix.length > 0 && (
                  <div className="rounded-lg border bg-white p-2.5 text-[11.5px]" style={{ borderColor: 'var(--border-subtle)' }}>
                    真实类别 <strong className="mono">{bovwAsset.classes[selectedCell[0]]}</strong> 被预测为{' '}
                    <strong className="mono">{bovwAsset.classes[selectedCell[1]]}</strong>：
                    <span
                      className="mono ml-1.5 font-bold"
                      style={{
                        color:
                          selectedCell[0] === selectedCell[1]
                            ? 'var(--sem-inlier)'
                            : 'var(--sem-outlier)',
                      }}
                    >
                      {activeMatrix[selectedCell[0]]?.[selectedCell[1]] ?? 0} 张测试图
                    </span>
                  </div>
                )}
              </div>
            )}
          </div>
        </>
      }
      analysisSlot={
        <div className="spectral-panel space-y-2.5 p-3.5 text-xs">
          <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
            K-Means 归属明细与词频直方图
          </div>
          {step === 1 && activeKmState && (
            <>
              <div className="mono flex justify-between text-[11px]" style={{ color: 'var(--text-muted)' }}>
                <span>Iter {activeKmState.iter} · {kmBeat === 0 ? 'A 拍：分配' : 'B 拍：质心移动'}</span>
                <span>SSE={activeKmState.inertia}</span>
              </div>
              <div className="space-y-1">
                {Array.from({ length: vocabK }, (_, k) => {
                  const cnt = activeKmState.labels.filter((l) => l === k).length;
                  return (
                    <div key={k} className="flex items-center gap-2">
                      <span className="w-10 mono text-right text-[11px]" style={{ color: WORD_PALETTE[k % WORD_PALETTE.length] }}>
                        W{k + 1}
                      </span>
                      <div className="h-2.5 flex-1 overflow-hidden rounded-full" style={{ background: 'var(--border-subtle)' }}>
                        <div
                          className="h-full rounded-full"
                          style={{ width: `${(cnt / Math.max(1, points.length)) * 100}%`, background: WORD_PALETTE[k % WORD_PALETTE.length] }}
                        />
                      </div>
                      <span className="mono w-8 text-right text-[11px]">{cnt}</span>
                    </div>
                  );
                })}
              </div>
              {repDist && (
                <div className="mono text-[11px]" style={{ color: 'var(--text-muted)' }}>
                  代表点 #{repDist.idx}：最近 W{repDist.nearestK + 1}(d={repDist.nearestD.toFixed(1)}) vs 次近 W
                  {repDist.secondK + 1}(d={repDist.secondD.toFixed(1)})
                </div>
              )}
            </>
          )}
          {step === 2 && finalKm && (() => {
            const counts = new Array<number>(vocabK).fill(0);
            const limit = Math.min(binProgress, points.length);
            for (let i = 0; i < limit; i++) {
              const lbl = finalKm.labels[i];
              if (lbl >= 0 && lbl < vocabK) counts[lbl]++;
            }
            const maxCnt = Math.max(1, ...counts);
            return (
              <>
                <div className="mono text-[11px]" style={{ color: 'var(--text-muted)' }}>
                  已落桶 {limit}/{points.length} · 每点并入最近视觉词
                </div>
                <div className="flex items-end gap-1.5" style={{ height: 96 }}>
                  {counts.map((c, k) => (
                    <div key={k} className="flex flex-1 flex-col items-center justify-end">
                      <span className="mono text-[9px]" style={{ color: 'var(--text-muted)' }}>{c}</span>
                      <div
                        className="w-full rounded-t"
                        style={{ height: `${(c / maxCnt) * 70}px`, background: WORD_PALETTE[k % WORD_PALETTE.length], minHeight: 2 }}
                      />
                    </div>
                  ))}
                </div>
              </>
            );
          })()}
          {step !== 1 && step !== 2 && (
            <div className="rounded-lg px-2 py-3 text-center text-[11px]" style={{ background: 'var(--bg-surface-alt)', color: 'var(--text-muted)' }}>
              进入 Step 2（K-Means 分配）或 Step 3（逐点落桶）可查看本 Tab 的归属明细与词频柱状图。
            </div>
          )}
        </div>
      }
      formulaSlot={
        <FormulaCodeCard
          title={activeStep.formulaTitle ?? activeStep.title}
          description={activeStep.summary}
          formula={activeStep.formulaLatex ?? ''}
          pseudoCode={activeStep.pseudoCode}
          highlightLines={activeStep.highlightLines}
          liveSubstitution={bovwLive}
        />
      }      insightSlot={
        <div className="spectral-panel space-y-2.5 p-3.5 text-xs leading-relaxed">
          <div className="font-bold" style={{ color: 'var(--text-primary)' }}>
            BoVW 词袋原理与观察要点
          </div>
          <div style={{ color: 'var(--text-secondary)' }}>
            BoVW 借鉴文本词袋：先用 K-Means 在大量局部描述子上学出「视觉单词」词典，再把每张图的描述子
            量化到最近的单词、统计直方图，最后用分类器识别场景类别。
          </div>
          <div style={{ color: 'var(--text-secondary)' }}>
            K-Means 两拍：A 拍把特征点归属最近质心，B 拍把质心移向簇均值；迭代至收敛。
            K 越大词典越细但越易过拟合，本实验融合 SIFT+KAZE 双特征的准确率为 {fusionAccuracy}。
          </div>
          <div
            className="mono rounded-md px-2 py-1.5 text-[11px]"
            style={{ background: 'var(--bg-surface-alt)', color: 'var(--text-muted)' }}
          >
            K={vocabK} · 描述子 {points.length} · 已落桶 {Math.min(binProgress, points.length)}/{points.length}
          </div>
        </div>
      }
      stageFooterSlot={
        <ProcessFlowStrip
          title="BoVW 词袋分镜胶片带"
          compact
          currentStep={step}
          onStepSelect={(i) => {
            setStep(i);
            if (i === 2) setBinProgress(12);
          }}
          nodes={[
            {
              id: 'desc',
              title: '局部特征',
              inputLabel: '7 类场景',
              outputLabel: `${points.length} 描述子`,
              previewNode: (
                <div className="grid h-full w-full grid-cols-4 gap-0.5 p-0.5" style={{ background: 'var(--bg-stage-light)' }}>
                  {Array.from({ length: 8 }).map((_, i) => (
                    <span key={i} className="rounded-sm" style={{ background: `hsl(${i * 40}, 60%, 60%)` }} />
                  ))}
                </div>
              ),
            },
            {
              id: 'kmeans',
              title: 'K-Means 词典',
              inputLabel: '聚类',
              outputLabel: `${vocabK} 视觉词`,
              previewNode: (
                <div className="grid h-full w-full place-items-center text-[11px] font-bold" style={{ color: 'var(--accent-primary)' }}>
                  K={vocabK}
                </div>
              ),
            },
            {
              id: 'hist',
              title: '量化落桶',
              inputLabel: '直方图',
              outputLabel: `${vocabK} 维`,
              previewNode: (
                <div className="flex h-full w-full items-end gap-0.5 p-0.5">
                  {Array.from({ length: vocabK }).map((_, i) => (
                    <span
                      key={i}
                      className="flex-1 rounded-t-sm"
                      style={{ height: `${30 + ((i * 37) % 70)}%`, background: 'var(--accent-secondary)' }}
                    />
                  ))}
                </div>
              ),
            },
            {
              id: 'svm',
              title: 'SVM 分类',
              inputLabel: 'ℝ¹⁰⁰',
              outputLabel: `${bovwAsset?.classes.length ?? '—'} 类预测`,
              previewNode: (
                <div className="grid h-full w-full place-items-center text-[10px] font-bold" style={{ color: 'var(--sem-inlier)' }}>
                  {fusionAccuracy}
                </div>
              ),
            },
          ]}
        />
      }
      bottomSlot={
        bovwAsset ? (
          <div className="spectral-card p-5">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <div className="text-sm font-bold">
                上机 3 实测消融结果：SIFT / KAZE / 双特征融合 (Fusion-100) 准确率对比
              </div>
              <span className="mono text-xs font-semibold" style={{ color: 'var(--sem-inlier)' }}>
                SIFT50 ({accuracyFor('SIFT50')}) + KAZE50 ({accuracyFor('KAZE50')}) → 融合 {fusionAccuracy}
              </span>
            </div>
            <MetricChart option={ablationChartOption} height={220} />
          </div>
        ) : null
      }
    />
  );
};

export default BovwLab;
