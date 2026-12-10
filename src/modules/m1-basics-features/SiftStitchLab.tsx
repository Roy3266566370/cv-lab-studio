import React, { useEffect, useMemo, useRef, useState } from 'react';
import { AlgorithmWorkbench } from '../../components/workbench/AlgorithmWorkbench';
import { AlgorithmFlowchartPanel } from '../../components/workbench/AlgorithmFlowchartPanel';
import { AuditFilterPanel, type AuditFilterItem } from '../../components/workbench/AuditFilterPanel';
import { CanvasViewport } from '../../components/workbench/CanvasViewport';
import { FormulaCodeCard, type LiveSubstitutionBlock } from '../../components/workbench/FormulaCodeCard';
import { ProcessFlowStrip } from '../../components/workbench/ProcessFlowStrip';
import { ScenarioPresetBar } from '../../components/workbench/ScenarioPresetBar';
import { SplitCompare } from '../../components/workbench/SplitCompare';
import { SubStepScrubber, type SubStepMarker } from '../../components/workbench/SubStepScrubber';
import { gaussianBlurSeparable } from '../../core/algorithms/canny';
import { rgbaToGrayscale, clampByte } from '../../core/algorithms/imageOps';
import {
  projectPointHomography,
  runRansacHomography,
  type Homography3x3,
  type MatchPair2D,
} from '../../core/algorithms/ransac';
import {
  createSyntheticCalibrationImageData,
  loadImageAsImageData,
  loadJsonAsset,
  resolveAssetUrl,
} from '../../core/assetLoader';
import type { AlgorithmLabProps, PipelineStep } from '../../core/types';
import { SIFT_FEATURES_FLOWCHART } from './flowcharts';
import { SIFT_STITCH_FLOWCHART } from './siftStitchFlowchart';

interface StitchTraceAsset {
  img1: { url: string; width: number; height: number };
  img2: { url: string; width: number; height: number };
  directStitchUrl: string;
  featherStitchUrl: string;
  homography: Homography3x3;
  keypoints1: Array<{ x: number; y: number; size: number; angle: number }>;
  keypoints2: Array<{ x: number; y: number; size: number; angle: number }>;
  matches: MatchPair2D[];
}

const STEPS: PipelineStep[] = [
  {
    id: 'dog-scale',
    title: 'DoG 尺度空间极值',
    summary: '相邻高斯模糊尺度相减构造高斯差分金字塔 D(x,y,σ)，近似尺度归一化拉普拉斯算子',
    formulaTitle: '高斯差分 (Difference of Gaussians)',
    formulaLatex: 'D(x, y, σ) = [G(x, y, kσ) - G(x, y, σ)] * I(x, y) ≈ (k - 1)σ²∇²G',
    pseudoCode: [
      'blur1 = gaussianBlur(gray, sigma)',
      'blur2 = gaussianBlur(gray, k * sigma)',
      'DoG[y][x] = abs(blur2[y][x] - blur1[y][x])',
    ],
    highlightLines: [2],
  },
  {
    id: 'kp-orient',
    title: '关键点与主方向',
    summary: '提取尺度不变极值点并统计邻域梯度方向直方图，赋予每个关键点特征半径与主方向角',
    formulaTitle: '128 维 SIFT 描述子旋转不变性',
    formulaLatex: 'kp = (x, y, σ_scale, θ_dom) ,  Descriptor ∈ ℝ^{4×4×8 = 128}',
    pseudoCode: [
      'for kp in extremaAfterSubpixelRefinement:',
      '  theta = argmax(orientationHistogram36Bins(kp))',
      '  desc128 = l2Normalize(sampleRotated4x4x8Subregions(kp, theta))',
    ],
    highlightLines: [1, 2],
  },
  {
    id: 'ratio-test',
    title: 'Ratio Test 特征匹配',
    summary: '比较最近邻 d1 与次近邻 d2 的欧氏距离比值，抑制重复纹理导致的歧义匹配',
    formulaTitle: "Lowe's Ratio Test 判据",
    formulaLatex: 'Accept match  iff  d₁ / d₂ < τ_ratio   (通常 τ_ratio ∈ [0.65, 0.80])',
    pseudoCode: [
      '(m1, m2) = knnMatchL2(desc2, desc1, k=2)',
      'if m1.distance / m2.distance < ratioThreshold:',
      '  goodMatches.push(m1)',
    ],
    highlightLines: [1, 2],
  },
  {
    id: 'ransac-h',
    title: 'RANSAC 迭代投票',
    summary: '每轮随机抽取 4 对匹配求解单应矩阵 H，统计重投影误差达标的内点（绿线）并剔除外点（红线）',
    formulaTitle: '单应投影变换与重投影内点准则',
    formulaLatex: 's·[u, v, 1]ᵀ = H_{3×3} · [x, y, 1]ᵀ ,  ‖π(H·p₂) - p₁‖₂ ≤ ε_reproj',
    pseudoCode: [
      'for iter in 1..N:',
      '  sample4 = randomChoice(goodMatches, 4)',
      '  H_cand = solveHomographyDLT(sample4)',
      '  inliers = goodMatches.filter(m => reprojError(H_cand, m) <= eps)',
      '  if inliers.length > bestInliers.length: bestH = H_cand',
    ],
    highlightLines: [1, 2, 3],
  },
  {
    id: 'feather-blend',
    title: '透视对齐与羽化融合',
    summary: '拖动卷帘手柄对比「直接硬覆盖拼接」与「距离变换双线性权重羽化融合」消除曝光接缝的效果',
    formulaTitle: '欧氏距离变换加权羽化融合',
    formulaLatex: 'I_pano = [d₁(x,y)·I₁ + d₂(x,y)·Warp(I₂, H)] / [d₁(x,y) + d₂(x,y)]',
    pseudoCode: [
      'd1 = distanceTransform(mask1, L2); d2 = distanceTransform(mask2, L2)',
      'w1 = d1 / (d1 + d2 + 1e-6)',
      'panorama = w1 * canvas1 + (1 - w1) * warpPerspective(img2, H)',
    ],
    highlightLines: [0, 2],
  },
];

interface RatioCurvePoint {
  tau: number;
  kept: number;
  inlierRate: number;
}

/** Ratio 阈值扫描联动曲线：横轴 τ_ratio，左纵轴保留匹配数（柱），右纵轴 RANSAC 内点率（折线） */
const RatioCurvePanel: React.FC<{ data: RatioCurvePoint[]; tau: number }> = ({ data, tau }) => {
  const W = 300;
  const H = 120;
  const padL = 30;
  const padR = 34;
  const padT = 12;
  const padB = 20;
  const innerW = W - padL - padR;
  const innerH = H - padT - padB;
  const tMin = data[0]?.tau ?? 0.45;
  const tMax = data[data.length - 1]?.tau ?? 0.95;
  const maxKept = Math.max(1, ...data.map((d) => d.kept));
  const x = (t: number) => padL + ((t - tMin) / Math.max(1e-6, tMax - tMin)) * innerW;
  const yKept = (k: number) => padT + innerH - (k / maxKept) * innerH;
  const yRate = (r: number) => padT + innerH - r * innerH;
  const barW = Math.max(3, innerW / data.length - 3);
  const ratePath = data.map((d, i) => `${i === 0 ? 'M' : 'L'} ${x(d.tau)} ${yRate(d.inlierRate)}`).join(' ');

  return (
    <div className="spectral-panel space-y-1.5 p-3 text-xs">
      <div className="flex items-center justify-between font-bold" style={{ color: 'var(--text-secondary)' }}>
        <span>τ_ratio 阈值扫描联动</span>
        <span className="mono text-[11px]" style={{ color: 'var(--accent-secondary)' }}>
          τ={tau.toFixed(2)}
        </span>
      </div>
      <svg width="100%" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Ratio 阈值扫描曲线">
        {/* 坐标轴 */}
        <line x1={padL} y1={padT + innerH} x2={padL + innerW} y2={padT + innerH} stroke="var(--border-subtle)" />
        <line x1={padL + innerW} y1={padT} x2={padL + innerW} y2={padT + innerH} stroke="var(--border-subtle)" />
        {/* 保留匹配数柱 */}
        {data.map((d) => (
          <rect
            key={d.tau}
            x={x(d.tau) - barW / 2}
            y={yKept(d.kept)}
            width={barW}
            height={padT + innerH - yKept(d.kept)}
            rx={1.5}
            fill="rgba(6, 182, 212, 0.55)"
          />
        ))}
        {/* 内点率折线 */}
        <path d={ratePath} fill="none" stroke="var(--sem-inlier)" strokeWidth={2} />
        {/* 当前阈值竖线 */}
        <line
          x1={x(tau)}
          y1={padT}
          x2={x(tau)}
          y2={padT + innerH}
          stroke="var(--sem-anchor)"
          strokeWidth={1.8}
          strokeDasharray="4 3"
        />
        {/* 轴标签 */}
        <text x={padL - 4} y={padT + 4} fontSize={8} textAnchor="end" fill="var(--text-muted)">
          {maxKept}
        </text>
        <text x={padL - 4} y={padT + innerH} fontSize={8} textAnchor="end" fill="var(--text-muted)">
          0
        </text>
        <text x={padL + innerW + 4} y={padT + 4} fontSize={8} fill="var(--sem-inlier)">
          100%
        </text>
        <text x={padL + innerW + 4} y={padT + innerH} fontSize={8} fill="var(--sem-inlier)">
          0%
        </text>
        <text x={padL + innerW / 2} y={H - 4} fontSize={8} textAnchor="middle" fill="var(--text-muted)">
          τ_ratio ∈ [{tMin.toFixed(2)}, {tMax.toFixed(2)}]
        </text>
      </svg>
      <div className="flex justify-between text-[10px]" style={{ color: 'var(--text-muted)' }}>
        <span style={{ color: 'var(--accent-secondary)' }}>柱：保留匹配数</span>
        <span style={{ color: 'var(--sem-inlier)' }}>线：RANSAC 内点率</span>
      </div>
    </div>
  );
};

/** 拼接图接缝锐度：逐列平均绝对水平差分的峰值（硬接缝处会出现尖锐的整列亮度跳变） */
function computeSeamStat(img: ImageData): { peak: number; peakCol: number; meanLum: number } {
  const { width: w, height: h } = img;
  const gray = rgbaToGrayscale(img.data, w, h);
  const colDiff = new Float32Array(w);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x + 1 < w; x++) {
      colDiff[x] += Math.abs(gray[y * w + x + 1] - gray[y * w + x]);
    }
  }
  let peak = 0;
  let peakCol = 0;
  for (let x = 0; x + 1 < w; x++) {
    const v = colDiff[x] / Math.max(1, h);
    if (v > peak) {
      peak = v;
      peakCol = x;
    }
  }
  let sum = 0;
  for (let i = 0; i < gray.length; i++) sum += gray[i];
  return { peak, peakCol, meanLum: sum / Math.max(1, gray.length) };
}

export const SiftStitchLab: React.FC<AlgorithmLabProps> = ({ initialView, focusMode }) => {
  const isFeaturesFocus = focusMode === 'sift-features';
  const visibleSteps = isFeaturesFocus ? STEPS.slice(0, 2) : STEPS;
  const [rawStep, setRawStep] = useState(isFeaturesFocus || initialView === 'dog-scale' ? 0 : 3);
  const step = Math.min(rawStep, visibleSteps.length - 1);
  const handleStepChange = (localIndex: number) => {
    if (localIndex >= 0 && localIndex < visibleSteps.length) setRawStep(localIndex);
  };
  const [trace, setTrace] = useState<StitchTraceAsset | null>(null);
  const [img1Data, setImg1Data] = useState<ImageData>(() =>
    createSyntheticCalibrationImageData(280, 360),
  );
  const [img2Data, setImg2Data] = useState<ImageData>(() =>
    createSyntheticCalibrationImageData(280, 360),
  );

  const [dogSigma, setDogSigma] = useState(1.2);
  const [minKpScale, setMinKpScale] = useState(3.0);
  const [ratioThresh, setRatioThresh] = useState(0.75);
  const [reprojThresh, setReprojThresh] = useState(4.5);
  const [ransacIterIdx, setRansacIterIdx] = useState(0);
  // Ratio 审计面板当前选中匹配对（用于画布红色虚线高亮）
  const [auditSelectedId, setAuditSelectedId] = useState<string | null>(null);

  const [isPlaying, setIsPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [darkSlot, setDarkSlot] = useState(true);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    let cancelled = false;
    loadJsonAsset<StitchTraceAsset>('data/m1-stitch/stitch_trace.json')
      .then(async (t) => {
        if (cancelled) return;
        setTrace(t);
        const [d1, d2] = await Promise.all([
          loadImageAsImageData(t.img1.url, 640),
          loadImageAsImageData(t.img2.url, 640),
        ]);
        if (!cancelled) {
          setImg1Data(d1);
          setImg2Data(d2);
        }
      })
      .catch(() => {
        // 离线兜底保持合成图像
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const ratioFilteredMatches = useMemo(() => {
    if (!trace) return [];
    return trace.matches.filter((m) => m.ratio <= ratioThresh);
  }, [trace, ratioThresh]);

  const ransacResult = useMemo(() => {
    return runRansacHomography(ratioFilteredMatches, {
      iterations: 28,
      reprojThreshold: reprojThresh,
      seed: 2026,
    });
  }, [ratioFilteredMatches, reprojThresh]);

  useEffect(() => {
    setRansacIterIdx(Math.max(0, ransacResult.history.length - 1));
  }, [ransacResult.history.length]);

  // 播放 RANSAC 逐轮迭代或 Ratio 扫描动画
  useEffect(() => {
    if (!isPlaying) return;
    const interval = Math.max(120, Math.round(360 / speed));
    const id = window.setInterval(() => {
      if (step === 2) {
        setRatioThresh((prev) => (prev >= 0.92 ? 0.45 : Number((prev + 0.03).toFixed(2))));
      } else if (step === 0) {
        setDogSigma((prev) => (prev >= 3.2 ? 0.8 : Number((prev + 0.2).toFixed(1))));
      }
    }, interval);
    return () => window.clearInterval(id);
  }, [isPlaying, step, speed, ransacResult.history.length]);

  const currentRansacRecord =
    ransacResult.history[Math.min(ransacIterIdx, Math.max(0, ransacResult.history.length - 1))];

  // RANSAC「内点数刷新历史最佳」的轮次标记，供 SubStepScrubber 彩点跳转
  const ransacMarkers = useMemo<SubStepMarker[]>(() => {
    const out: SubStepMarker[] = [];
    let prevBest = 0;
    ransacResult.history.forEach((rec, idx) => {
      if (rec.bestInlierCountSoFar > prevBest) {
        out.push({
          index: idx,
          label: `第 ${rec.iter} 轮：内点数刷新至 ${rec.bestInlierCountSoFar}`,
          tone: 'success',
        });
        prevBest = rec.bestInlierCountSoFar;
      }
    });
    return out;
  }, [ransacResult.history]);

  // Lowe Ratio 候选审计列表（按 ratio 升序取 Top 若干）
  const ratioAuditItems = useMemo<AuditFilterItem[]>(() => {
    if (!trace) return [];
    return [...trace.matches]
      .sort((a, b) => a.ratio - b.ratio)
      .slice(0, 60)
      .map((m): AuditFilterItem => {
        const kept = m.ratio <= ratioThresh;
        return {
          id: String(m.id),
          label: `匹配 #${m.id}`,
          status: kept ? 'kept' : 'rejected',
          metricText:
            m.dist1 != null && m.dist2 != null
              ? `d₁/d₂=${m.dist1.toFixed(0)}/${m.dist2.toFixed(0)}=${m.ratio.toFixed(2)}`
              : `ratio = ${m.ratio.toFixed(2)}`,
          reason: kept
            ? `比值 ${m.ratio.toFixed(2)} ≤ τ=${ratioThresh.toFixed(2)}，最近邻显著占优，保留`
            : `比值 ${m.ratio.toFixed(2)} > τ=${ratioThresh.toFixed(2)}，次邻歧义过大，剔除`,
        };
      });
  }, [trace, ratioThresh]);

  // 当前轮 RANSAC 用于演示重投影误差的样本匹配（取本轮抽到的 4 点之一）
  const ransacLiveMatch = useMemo<MatchPair2D | null>(() => {
    if (!currentRansacRecord) return null;
    const byId = new Map(ratioFilteredMatches.map((m) => [m.id, m]));
    for (const id of currentRansacRecord.sampledIds) {
      const m = byId.get(id);
      if (m) return m;
    }
    return ratioFilteredMatches[0] ?? null;
  }, [currentRansacRecord, ratioFilteredMatches]);

  // 关键点统计（第 1 步）：尺度过滤前后数量、平均特征尺度与主方向扇区分布
  const kpStats = useMemo(() => {
    if (!trace) return null;
    const keep = (kps: StitchTraceAsset['keypoints1']) =>
      kps.filter((k) => k.size >= minKpScale);
    const k1 = keep(trace.keypoints1);
    const k2 = keep(trace.keypoints2);
    const avg = (kps: StitchTraceAsset['keypoints1']) =>
      kps.length > 0 ? kps.reduce((s, k) => s + k.size, 0) / kps.length : 0;
    const sectors = new Array(8).fill(0) as number[];
    for (const k of [...k1, ...k2]) {
      const a = ((k.angle % 360) + 360) % 360;
      sectors[Math.min(7, Math.floor(a / 45))] += 1;
    }
    const maxCount = Math.max(1, ...sectors);
    const dominant = sectors.indexOf(Math.max(...sectors));
    return {
      n1: k1.length,
      n2: k2.length,
      total1: trace.keypoints1.length,
      total2: trace.keypoints2.length,
      avg1: avg(k1),
      avg2: avg(k2),
      sectors,
      maxCount,
      dominant,
    };
  }, [trace, minKpScale]);

  // RANSAC 当前轮：4 个采样点的重投影误差明细（第 3 步）
  const ransacRoundDetails = useMemo(() => {
    const out: Array<{ id: number; err: number; isInlier: boolean }> = [];
    if (!currentRansacRecord) return out;
    const byId = new Map(ratioFilteredMatches.map((m) => [m.id, m]));
    for (const id of currentRansacRecord.sampledIds) {
      const m = byId.get(id);
      if (!m) continue;
      const proj = projectPointHomography(currentRansacRecord.H, m.pt2);
      const err = proj ? Math.hypot(proj[0] - m.pt1[0], proj[1] - m.pt1[1]) : NaN;
      out.push({ id, err, isInlier: currentRansacRecord.inlierIds.includes(id) });
    }
    return out;
  }, [currentRansacRecord, ratioFilteredMatches]);

  // 羽化对比指标（第 4 步）：直接硬拼接 vs 距离变换羽化的接缝列跳变峰值
  const [featherStats, setFeatherStats] = useState<{
    direct: ReturnType<typeof computeSeamStat>;
    feather: ReturnType<typeof computeSeamStat>;
  } | null>(null);

  useEffect(() => {
    if (step !== 4 || !trace) return;
    let cancelled = false;
    Promise.all([
      loadImageAsImageData(trace.directStitchUrl, 320),
      loadImageAsImageData(trace.featherStitchUrl, 320),
    ]).then(([d, f]) => {
      if (cancelled) return;
      setFeatherStats({ direct: computeSeamStat(d), feather: computeSeamStat(f) });
    });
    return () => {
      cancelled = true;
    };
  }, [step, trace]);

  // DoG 尺度空间响应统计（仅第 0 步）
  const dogStats = useMemo(() => {
    if (step !== 0) return null;
    const w = img1Data.width;
    const h = img1Data.height;
    const gray = rgbaToGrayscale(img1Data.data, w, h);
    const b1 = gaussianBlurSeparable(gray, w, h, dogSigma);
    const b2 = gaussianBlurSeparable(gray, w, h, dogSigma * 1.6);
    let peak = 0;
    let overThreshold = 0;
    for (let i = 0; i < w * h; i++) {
      const d = Math.abs(b2[i] - b1[i]);
      if (d > peak) peak = d;
      if (d > 12) overThreshold += 1;
    }
    return { peak: peak.toFixed(1), overThreshold, total: w * h };
  }, [step, img1Data, dogSigma]);

  // 绘制步骤 1~4 的过程画布
  useEffect(() => {
    if (step === 4) return;
    const c = canvasRef.current;
    if (!c) return;

    if (step === 0) {
      const w = img1Data.width;
      const h = img1Data.height;
      c.width = w;
      c.height = h;
      const ctx = c.getContext('2d');
      if (!ctx) return;

      const gray = rgbaToGrayscale(img1Data.data, w, h);
      const b1 = gaussianBlurSeparable(gray, w, h, dogSigma);
      const b2 = gaussianBlurSeparable(gray, w, h, dogSigma * 1.6);
      const out = new Uint8ClampedArray(w * h * 4);
      for (let i = 0; i < w * h; i++) {
        const diff = clampByte(Math.abs(b2[i] - b1[i]) * 6.5);
        const o = i * 4;
        out[o] = Math.round(diff * 0.35);
        out[o + 1] = Math.round(diff * 0.9);
        out[o + 2] = diff;
        out[o + 3] = 255;
      }
      ctx.putImageData(new ImageData(out, w, h), 0, 0);
      return;
    }

    // 步骤 1, 2, 3：左右并排双图特征与连线视图
    const gap = 16;
    const targetH = 300;
    const s1 = targetH / Math.max(1, img1Data.height);
    const s2 = targetH / Math.max(1, img2Data.height);
    const w1 = Math.round(img1Data.width * s1);
    const w2 = Math.round(img2Data.width * s2);
    const totalW = w1 + gap + w2;

    c.width = totalW;
    c.height = targetH;
    const ctx = c.getContext('2d');
    if (!ctx) return;

    ctx.fillStyle = darkSlot ? '#11162B' : '#F3F6FC';
    ctx.fillRect(0, 0, totalW, targetH);

    const tmp1 = document.createElement('canvas');
    tmp1.width = img1Data.width;
    tmp1.height = img1Data.height;
    tmp1.getContext('2d')?.putImageData(img1Data, 0, 0);

    const tmp2 = document.createElement('canvas');
    tmp2.width = img2Data.width;
    tmp2.height = img2Data.height;
    tmp2.getContext('2d')?.putImageData(img2Data, 0, 0);

    ctx.drawImage(tmp1, 0, 0, w1, targetH);
    ctx.drawImage(tmp2, w1 + gap, 0, w2, targetH);

    const scaleX1 = w1 / Math.max(1, trace?.img1.width ?? img1Data.width);
    const scaleY1 = targetH / Math.max(1, trace?.img1.height ?? img1Data.height);
    const scaleX2 = w2 / Math.max(1, trace?.img2.width ?? img2Data.width);
    const scaleY2 = targetH / Math.max(1, trace?.img2.height ?? img2Data.height);

    if (step === 1 && trace) {
      const drawKps = (
        kps: StitchTraceAsset['keypoints1'],
        ox: number,
        sx: number,
        sy: number,
        color: string,
      ) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.2;
        for (const k of kps) {
          if (k.size < minKpScale) continue;
          const x = ox + k.x * sx;
          const y = k.y * sy;
          const r = Math.max(2.5, Math.min(14, k.size * 0.45));
          ctx.beginPath();
          ctx.arc(x, y, r, 0, Math.PI * 2);
          const rad = (k.angle * Math.PI) / 180;
          ctx.moveTo(x, y);
          ctx.lineTo(x + Math.cos(rad) * r, y + Math.sin(rad) * r);
          ctx.stroke();
        }
      };
      drawKps(trace.keypoints1, 0, scaleX1, scaleY1, '#06B6D4');
      drawKps(trace.keypoints2, w1 + gap, scaleX2, scaleY2, '#A855F7');
    } else if (step === 2) {
      for (const m of ratioFilteredMatches.slice(0, 90)) {
        const x1 = m.pt1[0] * scaleX1;
        const y1 = m.pt1[1] * scaleY1;
        const x2 = w1 + gap + m.pt2[0] * scaleX2;
        const y2 = m.pt2[1] * scaleY2;
        ctx.strokeStyle =
          m.ratio < 0.65 ? 'rgba(5, 150, 105, 0.82)' : 'rgba(217, 119, 6, 0.65)';
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();
      }

      // 审计面板选中项：红色虚线高亮（含被淘汰的歧义匹配）
      if (auditSelectedId != null && trace) {
        const m = trace.matches.find((x) => String(x.id) === auditSelectedId);
        if (m) {
          const x1 = m.pt1[0] * scaleX1;
          const y1 = m.pt1[1] * scaleY1;
          const x2 = w1 + gap + m.pt2[0] * scaleX2;
          const y2 = m.pt2[1] * scaleY2;
          ctx.save();
          ctx.setLineDash([5, 3]);
          ctx.strokeStyle = '#E11D48';
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.fillStyle = '#E11D48';
          ctx.beginPath();
          ctx.arc(x1, y1, 3.2, 0, Math.PI * 2);
          ctx.arc(x2, y2, 3.2, 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();
        }
      }
    } else if (step === 3 && currentRansacRecord) {
      const inlierSet = new Set(currentRansacRecord.inlierIds);
      const sampledSet = new Set(currentRansacRecord.sampledIds);

      for (const m of ratioFilteredMatches) {
        const x1 = m.pt1[0] * scaleX1;
        const y1 = m.pt1[1] * scaleY1;
        const x2 = w1 + gap + m.pt2[0] * scaleX2;
        const y2 = m.pt2[1] * scaleY2;
        const isSampled = sampledSet.has(m.id);
        const isInlier = inlierSet.has(m.id);

        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        if (isSampled) {
          ctx.strokeStyle = 'rgba(245, 158, 11, 0.9)';
          ctx.lineWidth = 2.4;
        } else if (isInlier) {
          ctx.strokeStyle = 'rgba(5, 150, 105, 0.78)';
          ctx.lineWidth = 1.25;
        } else {
          ctx.strokeStyle = 'rgba(225, 29, 72, 0.55)';
          ctx.lineWidth = 1.0;
        }
        ctx.stroke();
      }

      // 醒目金色大圆点 + 序号标出本轮随机抽取的 4 个求解样本
      ctx.save();
      ctx.font = 'bold 11px monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      currentRansacRecord.sampledIds.forEach((sid, order) => {
        const m = ratioFilteredMatches.find((x) => x.id === sid);
        if (!m) return;
        const x1 = m.pt1[0] * scaleX1;
        const y1 = m.pt1[1] * scaleY1;
        const x2 = w1 + gap + m.pt2[0] * scaleX2;
        const y2 = m.pt2[1] * scaleY2;
        for (const [px, py] of [
          [x1, y1],
          [x2, y2],
        ] as const) {
          ctx.fillStyle = '#F59E0B';
          ctx.beginPath();
          ctx.arc(px, py, 8, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = '#78350F';
          ctx.lineWidth = 1.4;
          ctx.stroke();
          ctx.fillStyle = '#1C1917';
          ctx.fillText(String(order + 1), px, py + 0.5);
        }
      });
      ctx.restore();
    }
  }, [
    step,
    img1Data,
    img2Data,
    trace,
    dogSigma,
    minKpScale,
    ratioFilteredMatches,
    currentRansacRecord,
    darkSlot,
    auditSelectedId,
  ]);

  const activeStep = STEPS[step];

  // 真实实验缩略图分镜（与 STEPS 5 步严格一一对齐）
  const flowThumbs = useMemo(() => {
    if (!trace) return { dog: '', kp1: '', good: '', inlier: '', pano: '' };
    return {
      dog: resolveAssetUrl('data/m1-stitch/in1.png'),
      kp1: resolveAssetUrl('data/m1-stitch/sift_kp_img1.png'),
      good: resolveAssetUrl('data/m1-stitch/sift_good_matches.png'),
      inlier: resolveAssetUrl('data/m1-stitch/sift_inlier_matches.png'),
      pano: resolveAssetUrl('data/m1-stitch/sift_panorama.png'),
    };
  }, [trace]);

  // Ratio 阈值扫描曲线：τ ∈ [0.45, 0.95] 下的保留匹配数与 RANSAC 内点率
  const ratioCurve = useMemo(() => {
    if (!trace) return [] as Array<{ tau: number; kept: number; inlierRate: number }>;
    const out: Array<{ tau: number; kept: number; inlierRate: number }> = [];
    const results: Array<{ tau: number; kept: number; inlierRate: number }> = [];
    for (let tau = 0.45; tau <= 0.9501; tau += 0.05) {
      const kept = trace.matches.filter((m) => m.ratio <= tau);
      const r = runRansacHomography(kept, { iterations: 28, reprojThreshold: reprojThresh, seed: 2026 });
      results.push({
        tau: Number(tau.toFixed(2)),
        kept: kept.length,
        inlierRate: kept.length > 0 ? r.bestInlierIds.length / kept.length : 0,
      });
    }
    out.push(...results);
    return out;
  }, [trace, reprojThresh]);

  const displayH = currentRansacRecord?.bestHSoFar ?? trace?.homography ?? [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];

  // 各步骤「真实数值实时代入」块，接入 FormulaCodeCard.liveSubstitution
  let liveSubBlock: LiveSubstitutionBlock | undefined;
  if (step === 0 && dogStats) {
    liveSubBlock = {
      label: `DoG 尺度 σ=${dogSigma.toFixed(1)} 实时代入`,
      expression: `D = |G(kσ)∗I − G(σ)∗I| = |G(${(dogSigma * 1.6).toFixed(2)}) − G(${dogSigma.toFixed(1)})| ∗ I`,
      result: `峰值响应 ≈ ${dogStats.peak} · 强候选 ${dogStats.overThreshold} px`,
      verdict: '经 3×3×3 邻域取极值 → 候选关键点',
      verdictTone: 'neutral',
    };
  } else if (step === 1 && trace) {
    liveSubBlock = {
      label: '关键点主方向与 128D 描述子',
      expression: 'θ = argmax(orientationHist36) ; desc = L2Norm(4×4×8)',
      result: `描述子维度 = 128 · 双图 ${trace.keypoints1.length + trace.keypoints2.length} 个关键点`,
      verdict: `最小尺度过滤 size ≥ ${minKpScale.toFixed(1)}px`,
      verdictTone: 'neutral',
    };
  } else if (step === 2) {
    const shown =
      auditSelectedId != null && trace
        ? trace.matches.find((m) => String(m.id) === auditSelectedId)
        : undefined;
    if (shown) {
      const kept = shown.ratio <= ratioThresh;
      liveSubBlock = {
        label: `匹配 #${shown.id} 的 Lowe Ratio 实时代入`,
        expression:
          shown.dist1 != null && shown.dist2 != null
            ? `d₁/d₂ = ${shown.dist1.toFixed(1)} / ${shown.dist2.toFixed(1)}`
            : `d₁/d₂ = ${shown.ratio.toFixed(2)}`,
        result: `ratio = ${shown.ratio.toFixed(3)}  vs  τ = ${ratioThresh.toFixed(2)}`,
        verdict: kept ? 'ratio ≤ τ → 唯一可靠匹配，保留' : 'ratio > τ → 次邻歧义，剔除',
        verdictTone: kept ? 'success' : 'danger',
      };
    } else {
      liveSubBlock = {
        label: 'Lowe Ratio 判据',
        expression: 'accept  iff  d₁ / d₂ < τ_ratio',
        result: `当前保留 ${ratioFilteredMatches.length} / ${trace?.matches.length ?? 0} 对`,
        verdict: `τ = ${ratioThresh.toFixed(2)}（拖动画布左侧滑块调节）`,
        verdictTone: 'neutral',
      };
    }
  } else if (step === 3 && currentRansacRecord && ransacLiveMatch) {
    const proj = projectPointHomography(currentRansacRecord.H, ransacLiveMatch.pt2);
    const err = proj
      ? Math.hypot(proj[0] - ransacLiveMatch.pt1[0], proj[1] - ransacLiveMatch.pt1[1])
      : NaN;
    const isInlier = currentRansacRecord.inlierIds.includes(ransacLiveMatch.id);
    liveSubBlock = {
      label: `第 ${currentRansacRecord.iter} 轮 · 样本 #${ransacLiveMatch.id} 的 H 重投影误差`,
      expression: `π(H·p₂) = (${proj ? proj[0].toFixed(1) : '—'}, ${
        proj ? proj[1].toFixed(1) : '—'
      })  vs  p₁ = (${ransacLiveMatch.pt1[0].toFixed(0)}, ${ransacLiveMatch.pt1[1].toFixed(0)})`,
      result: `‖e‖₂ = ${Number.isFinite(err) ? err.toFixed(2) : '∞'} px  vs  ε = ${reprojThresh.toFixed(1)} px`,
      verdict: isInlier ? '重投影 ≤ ε → 内点（绿线）' : '重投影 > ε → 外点（红线）',
      verdictTone: isInlier ? 'success' : 'danger',
    };
  } else if (step === 4) {
    liveSubBlock = {
      label: '距离变换加权羽化融合',
      expression: 'I_pano = (d₁·I₁ + d₂·Warp(I₂, H)) / (d₁ + d₂)',
      result: '按最优 H 对齐后 DT 权重融合',
      verdict: '消除重叠区曝光硬接缝',
      verdictTone: 'success',
    };
  }

  const flowchartLiveMetrics = useMemo(
    () => ({
      dog: `σ=${dogSigma.toFixed(1)}`,
      ori: kpStats ? `${kpStats.n1 + kpStats.n2}点` : undefined,
      ratio: `τ=${ratioThresh.toFixed(2)}`,
      drop: trace ? `淘汰${trace.matches.length - ratioFilteredMatches.length}` : undefined,
      vote: `${ransacResult.bestInlierIds.length}内点`,
      iter: `${ransacResult.history.length}轮`,
      blend: featherStats ? `峰值${featherStats.feather.peak.toFixed(1)}` : undefined,
    }),
    [
      dogSigma,
      kpStats,
      ratioThresh,
      trace,
      ratioFilteredMatches.length,
      ransacResult.bestInlierIds.length,
      ransacResult.history.length,
      featherStats,
    ],
  );

  return (
    <AlgorithmWorkbench
      title={isFeaturesFocus ? 'SIFT 尺度空间与 128 维局部特征' : 'SIFT 特征匹配与 RANSAC 全景拼接流水线'}
      flowchartSlot={
        <AlgorithmFlowchartPanel
          spec={isFeaturesFocus ? SIFT_FEATURES_FLOWCHART : SIFT_STITCH_FLOWCHART}
          currentStep={step}
          onStepChange={handleStepChange}
          liveMetrics={flowchartLiveMetrics}
        />
      }
      subtitle={isFeaturesFocus
        ? '用课程样图观察 DoG 尺度空间，再检查关键点的特征尺度与主方向。'
        : '基于课程真实拼接双视图 (in1 / in2)，逐步解剖尺度空间、Lowe Ratio 过滤、RANSAC 4 点采样与距离变换羽化融合'}
      engine="L1+L3"
      steps={visibleSteps}
      currentStep={step}
      onStepChange={handleStepChange}
      isPlaying={isPlaying}
      onTogglePlay={() => setIsPlaying((p) => !p)}
      speed={speed}
      onSpeedChange={setSpeed}
      onReset={() => {
        setIsPlaying(false);
        if (isFeaturesFocus) {
          setDogSigma(1.2);
          setMinKpScale(3.0);
          return;
        }
        setRatioThresh(0.75);
        setReprojThresh(4.5);
        setRansacIterIdx(Math.max(0, ransacResult.history.length - 1));
      }}
      stageSlot={
        <CanvasViewport
          width={560}
          height={320}
          darkSlot={darkSlot}
          onDarkSlotChange={setDarkSlot}
          enableAutoCanvasProbe={step !== 4}
          captionLeft={
            isFeaturesFocus
              ? step === 0
                ? '比较相邻高斯尺度的差分响应'
                : '圆半径表示特征尺度，圆内刻度表示主方向'
              : step === 3
                ? '橙色粗线=当前轮随机抽取的 4 对样本点 · 绿线=符合单应矩阵的内点 · 红线=被剔除的误匹配外点'
                : step === 4
                  ? '左右拖动中央卷帘手柄，观察重叠区域「直接覆盖硬接缝」与「距离变换加权平滑过渡」的差异'
                  : '真实实验图像 SIFT 关键点与描述子匹配解剖视图'
          }
          captionRight={
            isFeaturesFocus
              ? step === 0
                ? `σ=${dogSigma.toFixed(1)} · kσ=${(dogSigma * 1.6).toFixed(2)}`
                : `关键点 ${kpStats ? kpStats.n1 + kpStats.n2 : '—'} · size ≥ ${minKpScale.toFixed(1)} px`
              : step === 3 && currentRansacRecord
                ? `ITER ${currentRansacRecord.iter}/${ransacResult.history.length} · INLIERS ${currentRansacRecord.inlierCount}`
                : `MATCHES ${ratioFilteredMatches.length}`
          }
        >
          {step === 4 && trace ? (
            <SplitCompare
              leftUrl={resolveAssetUrl(trace.directStitchUrl)}
              rightUrl={resolveAssetUrl(trace.featherStitchUrl)}
              leftLabel="直接硬拼接 (明显曝光接缝)"
              rightLabel="距离变换加权羽化融合"
              maxWidth={540}
            />
          ) : (
            <canvas ref={canvasRef} className="max-h-[340px] max-w-full rounded-lg shadow-md" />
          )}
        </CanvasViewport>
      }
      enableMacroTour
      controlsSlot={
        <>
          <div className="spectral-panel space-y-3 p-3.5 text-xs">
            <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
              当前步骤交互参数
            </div>

            {step === 0 && (
              <div>
                <div className="mb-1 flex justify-between">
                  <span>高斯基准尺度 σ</span>
                  <span className="mono font-bold" style={{ color: 'var(--accent-primary)' }}>
                    σ = {dogSigma.toFixed(1)} → kσ = {(dogSigma * 1.6).toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0.6}
                  max={3.4}
                  step={0.1}
                  value={dogSigma}
                  onChange={(e) => setDogSigma(Number(e.target.value))}
                />
              </div>
            )}

            {step === 1 && (
              <div>
                <div className="mb-1 flex justify-between">
                  <span>关键点最小特征尺度过滤</span>
                  <span className="mono font-bold" style={{ color: 'var(--accent-primary)' }}>
                    size ≥ {minKpScale.toFixed(1)} px
                  </span>
                </div>
                <input
                  type="range"
                  min={1.5}
                  max={14}
                  step={0.5}
                  value={minKpScale}
                  onChange={(e) => setMinKpScale(Number(e.target.value))}
                />
              </div>
            )}

            {(step === 2 || step === 3) && (
              <div>
                <div className="mb-1 flex justify-between">
                  <span>Lowe&apos;s Ratio 阈值 (d₁/d₂)</span>
                  <span className="mono font-bold" style={{ color: 'var(--accent-primary)' }}>
                    {ratioThresh.toFixed(2)}（保留 {ratioFilteredMatches.length} 对）
                  </span>
                </div>
                <input
                  type="range"
                  min={0.4}
                  max={0.95}
                  step={0.02}
                  value={ratioThresh}
                  onChange={(e) => setRatioThresh(Number(e.target.value))}
                />
              </div>
            )}

            {step === 3 && (
              <>
                <div>
                  <div className="mb-1 flex justify-between">
                    <span>RANSAC 重投影容差 ε (px)</span>
                    <span className="mono font-bold" style={{ color: 'var(--sem-inlier)' }}>
                      {reprojThresh.toFixed(1)} px
                    </span>
                  </div>
                  <input
                    type="range"
                    min={1.5}
                    max={12.0}
                    step={0.5}
                    value={reprojThresh}
                    onChange={(e) => setReprojThresh(Number(e.target.value))}
                  />
                </div>

                {ransacResult.history.length > 0 && (
                  <SubStepScrubber
                    title="RANSAC 逐轮采样回放"
                    unitLabel="轮"
                    current={Math.min(ransacIterIdx, ransacResult.history.length - 1)}
                    total={ransacResult.history.length}
                    onChange={(i) => {
                      setIsPlaying(false);
                      setRansacIterIdx(i);
                    }}
                    isPlaying={isPlaying}
                    onTogglePlay={() => setIsPlaying((p) => !p)}
                    onReset={() => setRansacIterIdx(0)}
                    autoPlayIntervalMs={260}
                    markers={ransacMarkers}
                    stepSummary={
                      currentRansacRecord
                        ? `第 ${currentRansacRecord.iter} 轮抽 4 点 · 内点 ${currentRansacRecord.inlierCount} · 历史最佳 ${currentRansacRecord.bestInlierCountSoFar}`
                        : undefined
                    }
                  />
                )}
              </>
            )}

          </div>

          <ScenarioPresetBar
            presets={isFeaturesFocus ? [
              {
                id: 'fine-scale',
                label: '细尺度 σ=0.8',
                badge: 'DoG',
                observation: '比较低尺度下的相邻高斯层，观察细纹理附近的响应。',
                onApply: () => {
                  handleStepChange(0);
                  setIsPlaying(false);
                  setDogSigma(0.8);
                },
              },
              {
                id: 'coarse-scale',
                label: '粗尺度 σ=2.4',
                badge: 'DoG',
                observation: '提高高斯尺度，观察细纹理响应减弱，以及较宽轮廓的响应变化。',
                onApply: () => {
                  handleStepChange(0);
                  setIsPlaying(false);
                  setDogSigma(2.4);
                },
              },
              {
                id: 'large-keypoints',
                label: '大尺度关键点 ≥ 8 px',
                badge: '主方向',
                observation: '仅保留特征尺度至少为 8 像素的关键点，观察点数和主方向分布的变化。',
                onApply: () => {
                  handleStepChange(1);
                  setIsPlaying(false);
                  setMinKpScale(8);
                },
              },
            ] : [
              {
                id: 'strict',
                label: '严格筛选 τ=0.55',
                badge: '高纯度少点',
                observation:
                  '已将 Lowe Ratio 收紧到 0.55：观察到保留匹配显著减少，误匹配几乎消失，但拼接可用点也变少',
                onApply: () => {
                  handleStepChange(2);
                  setRatioThresh(0.55);
                },
              },
              {
                id: 'standard',
                label: '经典标准 τ=0.75',
                badge: '平衡推荐',
                observation:
                  '已恢复教科书经典阈值 0.75：保留匹配数与内点率处于平衡，适合大多数场景',
                onApply: () => {
                  handleStepChange(2);
                  setRatioThresh(0.75);
                },
              },
              {
                id: 'loose',
                label: '宽松筛选 τ=0.90',
                badge: '观察误匹配',
                observation:
                  '已将阈值放宽到 0.90：观察到歧义匹配大量涌入，RANSAC 需更多迭代才能剔除外点',
                onApply: () => {
                  handleStepChange(2);
                  setRatioThresh(0.9);
                },
              },
            ]}
          />
        </>
      }
      analysisSlot={
        <>
          {/* 步骤 0：DoG 尺度空间金字塔示意与缩略层级切换 */}
          {step === 0 && (
            <div className="spectral-panel space-y-2 p-3.5 text-xs">
              <div className="flex items-center justify-between font-bold" style={{ color: 'var(--text-secondary)' }}>
                <span>DoG 尺度空间金字塔</span>
                <span className="mono text-[11px]" style={{ color: 'var(--accent-secondary)' }}>
                  σ={dogSigma.toFixed(1)} · kσ={(dogSigma * 1.6).toFixed(2)}
                </span>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {[1.0, 1.6, 2.0, 2.6, 3.2].map((lv) => (
                  <button
                    key={lv}
                    type="button"
                    onClick={() => setDogSigma(lv)}
                    className="mono cursor-pointer rounded-full border px-2.5 py-0.5 text-[11px] font-semibold"
                    style={
                      Math.abs(dogSigma - lv) < 0.05
                        ? {
                            borderColor: 'var(--accent-primary)',
                            background: 'var(--accent-primary-soft)',
                            color: 'var(--accent-primary)',
                          }
                        : { borderColor: 'var(--border-subtle)', background: 'var(--bg-surface)', color: 'var(--text-secondary)' }
                    }
                  >
                    尺度 σ={lv.toFixed(1)}
                  </button>
                ))}
              </div>

              <div className="flex items-center gap-3">
                {/* 尺度空间相邻层相减构造 DoG 示意 */}
                <svg width="150" height="92" viewBox="0 0 150 92" className="shrink-0">
                  {[
                    { x: 8, label: 'G(σ)', blur: 0.6 },
                    { x: 52, label: 'G(kσ)', blur: 1.5 },
                  ].map((g) => (
                    <g key={g.label}>
                      <rect x={g.x} y={10} width={34} height={34} rx={6} fill="#E0E7FF" stroke="#4F46E5" strokeWidth={1} />
                      {[0, 1, 2].map((r) =>
                        [0, 1, 2].map((c) => (
                          <rect
                            key={`${r}-${c}`}
                            x={g.x + 7 + c * 9}
                            y={17 + r * 9}
                            width={7}
                            height={7}
                            rx={1.5}
                            fill={`rgba(79,70,229,${0.7 - g.blur * (0.12 * (r + c))})`}
                          />
                        )),
                      )}
                      <text x={g.x + 17} y={54} textAnchor="middle" fontSize={9} fill="var(--text-muted)">{g.label}</text>
                    </g>
                  ))}
                  <text x={46} y={30} fontSize={14} fill="var(--accent-primary)">−</text>
                  <path d="M92 27 L104 27" stroke="var(--accent-secondary)" strokeWidth={1.5} markerEnd="url(#dogarrow)" />
                  <defs>
                    <marker id="dogarrow" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
                      <path d="M0 0 L6 3 L0 6 z" fill="var(--accent-secondary)" />
                    </marker>
                  </defs>
                  <rect x={108} y={10} width={34} height={34} rx={6} fill="#CFFAFE" stroke="#06B6D4" strokeWidth={1} />
                  {[0, 1, 2].map((r) =>
                    [0, 1, 2].map((c) => (
                      <circle key={`${r}-${c}`} cx={108 + 10 + c * 7} cy={17 + r * 7} r={1.6} fill={r === 1 && c === 1 ? '#E11D48' : 'rgba(6,182,212,0.7)'} />
                    )),
                  )}
                  <text x={125} y={54} textAnchor="middle" fontSize={9} fill="var(--text-muted)">DoG</text>
                  <text x={75} y={78} textAnchor="middle" fontSize={9} fill="var(--text-secondary)">
                    极值点检测：本层 vs 上下相邻尺度
                  </text>
                </svg>

                {/* 3×3×3 邻域极值判定示意 */}
                <div className="flex-1 text-[10.5px] leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                  <div className="mb-1 font-semibold" style={{ color: 'var(--text-primary)' }}>
                    3×3×3 = 26 邻域极值
                  </div>
                  <svg width="110" height="70" viewBox="0 0 110 70">
                    {[0, 1, 2].map((layer) =>
                      [0, 1, 2].map((r) =>
                        [0, 1, 2].map((c) => {
                          const cx = 12 + c * 12 + layer * 10;
                          const cy = 12 + r * 12 - layer * 6;
                          const center = layer === 1 && r === 1 && c === 1;
                          return (
                            <circle
                              key={`${layer}-${r}-${c}`}
                              cx={cx}
                              cy={cy}
                              r={center ? 4 : 2.4}
                              fill={center ? '#E11D48' : 'rgba(99,102,241,0.55)'}
                              stroke={center ? '#111827' : 'none'}
                              strokeWidth={center ? 1 : 0}
                            />
                          );
                        }),
                      ),
                    )}
                  </svg>
                  <div style={{ color: 'var(--text-muted)' }}>
                    红点=候选极值，须同时为当前尺度、上层、下层同位置的极大或极小值。
                  </div>
                  {dogStats && (
                    <div className="mono mt-1" style={{ color: 'var(--accent-primary)' }}>
                      峰值响应≈{dogStats.peak} · 强候选 {dogStats.overThreshold}/{dogStats.total}
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}

          {/* 步骤 1：关键点统计与主方向分布 */}
          {step === 1 && kpStats && (
            <div className="spectral-panel space-y-2 p-3.5 text-xs">
              <div className="flex items-center justify-between font-bold" style={{ color: 'var(--text-secondary)' }}>
                <span>关键点统计（尺度过滤 size ≥ {minKpScale.toFixed(1)}px）</span>
                <span className="mono text-[11px]" style={{ color: 'var(--accent-secondary)' }}>
                  {kpStats.n1 + kpStats.n2} / {kpStats.total1 + kpStats.total2}
                </span>
              </div>
              <div className="mono grid grid-cols-2 gap-1.5 text-center text-[11px]">
                <div className="rounded border p-1.5" style={{ borderColor: 'var(--border-subtle)' }}>
                  <div style={{ color: 'var(--text-muted)' }}>in1 关键点</div>
                  <div className="font-bold" style={{ color: 'var(--accent-secondary)' }}>
                    {kpStats.n1} · 均值 {kpStats.avg1.toFixed(1)}px
                  </div>
                </div>
                <div className="rounded border p-1.5" style={{ borderColor: 'var(--border-subtle)' }}>
                  <div style={{ color: 'var(--text-muted)' }}>in2 关键点</div>
                  <div className="font-bold" style={{ color: '#A855F7' }}>
                    {kpStats.n2} · 均值 {kpStats.avg2.toFixed(1)}px
                  </div>
                </div>
              </div>
              <div className="text-[10.5px]" style={{ color: 'var(--text-muted)' }}>
                主方向角 8 扇区分布（主导扇区 {kpStats.dominant * 45}°–{(kpStats.dominant + 1) * 45}°）
              </div>
              <div className="flex h-12 items-end gap-1">
                {kpStats.sectors.map((cnt, i) => (
                  <div key={i} className="flex flex-1 flex-col items-center gap-0.5">
                    <div
                      className="w-full rounded-t"
                      style={{
                        height: `${Math.max(4, (cnt / kpStats.maxCount) * 40)}px`,
                        background:
                          i === kpStats.dominant ? 'var(--accent-primary)' : 'rgba(6, 182, 212, 0.5)',
                      }}
                    />
                    <span className="mono text-[9px]" style={{ color: 'var(--text-muted)' }}>
                      {i * 45}°
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* 步骤 2：Lowe Ratio 保留 / 淘汰审计面板 */}
          {step === 2 && trace && (
            <AuditFilterPanel
              title="Lowe Ratio 匹配审计（点击在画布高亮）"
              items={ratioAuditItems}
              selectedId={auditSelectedId}
              onSelect={setAuditSelectedId}
              maxHeightClass="max-h-56"
            />
          )}

          {/* 步骤 2：Ratio 阈值扫描联动曲线（保留匹配数 / RANSAC 内点率） */}
          {step === 2 && ratioCurve.length > 0 && <RatioCurvePanel data={ratioCurve} tau={ratioThresh} />}

          {/* 步骤 3：当前轮 RANSAC 重投影误差明细 */}
          {step === 3 && currentRansacRecord && (
            <div className="spectral-panel space-y-2 p-3.5 text-xs">
              <div className="flex items-center justify-between font-bold" style={{ color: 'var(--text-secondary)' }}>
                <span>第 {currentRansacRecord.iter} 轮 · 4 点采样重投影误差</span>
                <span className="mono text-[11px]" style={{ color: 'var(--sem-inlier)' }}>
                  内点 {currentRansacRecord.inlierCount} / {ratioFilteredMatches.length}
                </span>
              </div>
              {ransacRoundDetails.map((d, i) => (
                <div
                  key={d.id}
                  className="mono flex items-center justify-between rounded border px-2 py-1 text-[11px]"
                  style={{ borderColor: 'var(--border-subtle)' }}
                >
                  <span>
                    样本{i + 1} #{d.id}
                  </span>
                  <span style={{ color: d.isInlier ? 'var(--sem-inlier)' : 'var(--sem-outlier)' }}>
                    ‖e‖₂ = {Number.isFinite(d.err) ? d.err.toFixed(2) : '∞'} px ·{' '}
                    {d.isInlier ? '内点' : '外点'}
                  </span>
                </div>
              ))}
              <div className="text-[10.5px] leading-relaxed" style={{ color: 'var(--text-muted)' }}>
                容差 ε={reprojThresh.toFixed(1)}px：误差 ≤ ε 记为内点（绿线），否则为外点（红线）。历史最佳内点数{' '}
                {currentRansacRecord.bestInlierCountSoFar}。
              </div>
            </div>
          )}

          {/* 步骤 3 / 4：最优单应矩阵 H（3×3）与内点统计 */}
          {(step === 3 || step === 4) && (
            <div className="spectral-panel space-y-2 p-3.5 text-xs">
              <div className="flex justify-between text-[11px]" style={{ color: 'var(--text-muted)' }}>
                <span>最优单应矩阵 H (3×3):</span>
                <span className="mono font-semibold" style={{ color: 'var(--sem-inlier)' }}>
                  最优内点数: {ransacResult.bestInlierIds.length} / {ratioFilteredMatches.length}
                </span>
              </div>
              <div className="mono grid grid-cols-3 gap-1 text-center text-[11px]">
                {displayH.flat().map((val, i) => (
                  <div
                    key={i}
                    className="rounded border bg-white px-1.5 py-1 font-semibold"
                    style={{ borderColor: 'var(--border-subtle)', color: 'var(--text-primary)' }}
                  >
                    {Number(val).toFixed(4)}
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* 步骤 4：直接硬拼接 vs 羽化融合的接缝指标对比 */}
          {step === 4 && (
            <div className="spectral-panel space-y-2 p-3.5 text-xs">
              <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                硬拼接 vs 羽化融合 · 接缝列跳变峰值
              </div>
              {featherStats ? (
                <>
                  <div className="mono grid grid-cols-2 gap-1.5 text-center text-[11px]">
                    <div className="rounded border p-1.5" style={{ borderColor: 'var(--border-subtle)' }}>
                      <div style={{ color: 'var(--text-muted)' }}>直接硬拼接</div>
                      <div className="font-bold" style={{ color: 'var(--sem-outlier)' }}>
                        {featherStats.direct.peak.toFixed(2)} @x={featherStats.direct.peakCol}
                      </div>
                      <div className="text-[10px]" style={{ color: 'var(--text-muted)' }}>
                        均值亮度 {featherStats.direct.meanLum.toFixed(1)}
                      </div>
                    </div>
                    <div className="rounded border p-1.5" style={{ borderColor: 'var(--border-subtle)' }}>
                      <div style={{ color: 'var(--text-muted)' }}>距离变换羽化</div>
                      <div className="font-bold" style={{ color: 'var(--sem-inlier)' }}>
                        {featherStats.feather.peak.toFixed(2)} @x={featherStats.feather.peakCol}
                      </div>
                      <div className="text-[10px]" style={{ color: 'var(--text-muted)' }}>
                        均值亮度 {featherStats.feather.meanLum.toFixed(1)}
                      </div>
                    </div>
                  </div>
                  <div className="text-[10.5px] leading-relaxed" style={{ color: 'var(--text-muted)' }}>
                    指标为逐列平均绝对水平差分的最大值：硬拼接在重叠区边界存在整列亮度跳变，羽化融合按距离变换权重平滑过渡，峰值明显更低。
                  </div>
                </>
              ) : (
                <div className="text-[10.5px]" style={{ color: 'var(--text-muted)' }}>
                  正在读取两张拼接结果图并计算接缝指标…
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
          pseudoCode={activeStep.pseudoCode}
          highlightLines={activeStep.highlightLines}
          liveSubstitution={liveSubBlock}
        />
      }
      insightSlot={
        <div className="spectral-panel space-y-2.5 p-3.5 text-xs leading-relaxed">
          <div className="font-bold" style={{ color: 'var(--text-primary)' }}>
            {isFeaturesFocus ? 'SIFT 局部特征观察要点' : '本步解决什么问题'}
          </div>
          <div style={{ color: 'var(--text-secondary)' }}>
            {isFeaturesFocus
              ? 'DoG 在相邻尺度寻找局部极值。观察关键点的圆半径与主方向，理解描述子如何将邻域对齐到该方向，再用 4×4 个子区的梯度直方图构成 128 维向量。'
              : 'DoG 在尺度空间寻找稳定的极值关键点；Best-Bin-First 最近邻 + Lowe Ratio 剔除语义歧义匹配；RANSAC 以少数一致内点投票估计单应矩阵，把误匹配当噪声淘汰；最后用距离变换权重羽化融合，消除拼接曝光硬接缝。'}
          </div>
          <div
            className="mono rounded-md px-2 py-1.5 text-[11px]"
            style={{ background: 'var(--bg-surface-alt)', color: 'var(--text-muted)' }}
          >
            {isFeaturesFocus
              ? `σ=${dogSigma.toFixed(1)} · 特征尺度 ≥ ${minKpScale.toFixed(1)} px`
              : `当前保留 ${ratioFilteredMatches.length} 对 · 最优内点 ${ransacResult.bestInlierIds.length} · 容差 ε=${reprojThresh.toFixed(1)}px`}
          </div>
        </div>
      }
      stageFooterSlot={
        <ProcessFlowStrip
          title={isFeaturesFocus ? 'SIFT 局部特征分镜胶片带' : 'SIFT 拼接分镜胶片带（真实实验截图）'}
          compact
          currentStep={step}
          onStepSelect={handleStepChange}
          nodes={[
            {
              id: 'dog',
              title: 'DoG 尺度极值',
              inputLabel: `σ=${dogSigma.toFixed(1)}`,
              outputLabel: `${dogStats?.overThreshold ?? '—'} 强候选`,
              thumbnailUrl: flowThumbs.dog,
            },
            {
              id: 'kp',
              title: '关键点与主方向',
              inputLabel: `size ≥ ${minKpScale.toFixed(1)}px`,
              outputLabel: `${kpStats ? kpStats.n1 + kpStats.n2 : '—'} 关键点`,
              thumbnailUrl: flowThumbs.kp1,
            },
            {
              id: 'ratio',
              title: 'Ratio 过滤',
              inputLabel: `τ=${ratioThresh.toFixed(2)}`,
              outputLabel: `${ratioFilteredMatches.length} / ${trace?.matches.length ?? '—'} 对`,
              thumbnailUrl: flowThumbs.good,
            },
            {
              id: 'inlier',
              title: 'RANSAC 内点',
              inputLabel: '4 点投票',
              outputLabel: `${ransacResult.bestInlierIds.length} 内点`,
              thumbnailUrl: flowThumbs.inlier,
            },
            {
              id: 'feather',
              title: '羽化融合',
              inputLabel: 'DT 距离权重',
              outputLabel: '全景图',
              thumbnailUrl: flowThumbs.pano,
            },
          ].slice(0, visibleSteps.length)}
        />
      }
    />
  );
};

export default SiftStitchLab;
