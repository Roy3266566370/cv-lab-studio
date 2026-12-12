import { useLabJson } from '../../components/workbench/useLabResource';
import React, { useEffect, useMemo, useRef, useState } from 'react';
import { AlgorithmWorkbench } from '../../components/workbench/AlgorithmWorkbench';
import { AlgorithmFlowchartPanel } from '../../components/workbench/AlgorithmFlowchartPanel';
import { AuditFilterPanel, type AuditFilterItem } from '../../components/workbench/AuditFilterPanel';
import { CanvasViewport } from '../../components/workbench/CanvasViewport';
import { FormulaCodeCard, type LiveSubstitutionBlock } from '../../components/workbench/FormulaCodeCard';
import { MatrixHeatmap } from '../../components/charts/MatrixHeatmap';
import { ProcessFlowStrip } from '../../components/workbench/ProcessFlowStrip';
import { ScenarioPresetBar } from '../../components/workbench/ScenarioPresetBar';
import { SubStepScrubber } from '../../components/workbench/SubStepScrubber';
import {
  computeMotAssociation,
  predictNextBoxesConstantVelocity,
  type MotBox,
  type MotDetection,
  type MotFrameBox,
} from '../../core/algorithms/motAssociation';
import { resolveAssetUrl } from '../../core/assetLoader';
import type { PipelineStep } from '../../core/types';
import { DEEPSORT_FLOWCHART } from './flowcharts';

interface TrackSummary {
  trackId: number;
  startFrame: number;
  endFrame: number;
  frameCount: number;
  avgSpeedPx: number;
}

interface MotAsset {
  note: string;
  width: number;
  height: number;
  fps: number;
  totalFrames: number;
  videoUrl: string | null;
  videoMode: string;
  frameSequenceUrls: string[];
  keyframeUrls: Array<{ frame: number; url: string; width: number; height: number }>;
  frames: Record<string, Array<[number, number, number, number, number]>>;
  tracksSummary: TrackSummary[];
}

const STEPS: PipelineStep[] = [
  {
    id: 'mot-detect',
    title: 'YOLOv5 逐帧行人检测',
    summary: '在视频帧上绘制当前帧全部检测框，框数随行人进出画面而变化',
    formulaTitle: '逐帧检测输出',
    formulaLatex: 'D_k = { (x_1, y_1, x_2, y_2, s) }_{i=1}^{N_k}',
    takeaway: '检测框是逐帧独立的，没有身份信息；同一行人每帧都会被重新检测一次',
  },
  {
    id: 'mot-predict',
    title: '卡尔曼运动预测框',
    summary: '同时绘制实线检测框与青色虚线卡尔曼预测框，连线标出帧间位移速度矢量',
    formulaTitle: '常速度外推（卡尔曼 Predict）',
    formulaLatex: '\\hat{b}_{k} = b_{k-1} + (b_{k-1} - b_{k-2})',
    takeaway: '预测框让轨迹在检测漏检时仍能延续，也是后续代价矩阵的输入',
  },
  {
    id: 'mot-match',
    title: '联合代价矩阵与匈牙利匹配',
    summary:
      '前端实时计算「已跟踪轨迹 × 新检测框」联合代价矩阵，绿色格 = 可匹配，红色格 = 超门控拒配',
    formulaTitle: '联合代价与门控',
    formulaLatex: 'C_{ij} = λ (1 - IoU_{ij}) + (1 - λ) d_{app}(i, j) ,  C_{ij} > τ_{gate} ⇒ reject',
    pseudoCode: [
      'cost[i][j] = λ·(1 - IoU(track_i, det_j)) + (1-λ)·d_app(i, j)',
      'gate: cost[i][j] > τ_gate → 禁止该配对',
      'assign = KuhnMunkres(cost)   // 最小总代价 1-to-1 指派',
      'unmatchedTracks → 丢失保活；unmatchedDetections → 新 ID',
    ],
    highlightLines: [1, 2, 3],
    takeaway: '调低门控阈值会看到原本匹配的轨迹被拒配（断链），调高则可能把不同行人错误关联',
  },
  {
    id: 'mot-trail',
    title: '多目标 ID 尾迹与生命周期审计',
    summary: '画布绘制每个 Track ID 的彩色历史尾迹，支持调节尾迹长度 10~80 帧；点击审计条目聚焦该轨迹',
    formulaTitle: '轨迹生命周期',
    formulaLatex: 'Track_i = { (k, b_k) | k ∈ [k_{start}, k_{end}] }',
    takeaway: '尾迹越长越能看出全局路径；ID 切换处往往对应遮挡或检测漏检',
  },
];

const trackColor = (trackId: number) => `hsl(${(trackId * 47) % 360}, 85%, 60%)`;

export const DeepSortMotLab: React.FC = () => {
  const [step, setStep] = useState(2);
  const [asset, setAsset] = useState<MotAsset | null>(null);
  const [frameIdx, setFrameIdx] = useState(200);
  const [playing, setPlaying] = useState(false);
  const [iouWeight, setIouWeight] = useState(0.7);
  const [gateThreshold, setGateThreshold] = useState(0.7);
  const [trailLen, setTrailLen] = useState(40);
  const [selectedTrackId, setSelectedTrackId] = useState<number | null>(null);
  const [selectedCell, setSelectedCell] = useState<[number, number] | null>(null);
  const [videoReady, setVideoReady] = useState(false);
  const [drawTick, setDrawTick] = useState(0);
  const [speed, setSpeed] = useState(1);
  const [darkSlot, setDarkSlot] = useState(true);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);

  const assetNotice = useLabJson<MotAsset>('data/m6-video/deepsort_tracks.json', setAsset);

  useEffect(() => {
    // 视频地址变化时重置就绪状态，避免沿用上一个视频的就绪标记
    setVideoReady(false);
    const v = videoRef.current;
    if (!v) return;
    const onLoaded = () => setVideoReady(true);
    const onSeeked = () => setDrawTick((t) => t + 1);
    v.addEventListener('loadeddata', onLoaded);
    v.addEventListener('seeked', onSeeked);
    // 视频已命中浏览器缓存或切 Tab 回来时 loadeddata 不会再次触发，需立即检查就绪状态
    if (v.readyState >= 2) setVideoReady(true);
    return () => {
      v.removeEventListener('loadeddata', onLoaded);
      v.removeEventListener('seeked', onSeeked);
    };
  }, [asset?.videoUrl]);

  const totalFrames = asset?.totalFrames ?? 0;
  const safeFrame = Math.max(0, Math.min(frameIdx, Math.max(0, totalFrames - 1)));

  useEffect(() => {
    const v = videoRef.current;
    if (!v || !videoReady || !asset) return;
    v.currentTime = (safeFrame + 0.5) / Math.max(1, asset.fps);
  }, [safeFrame, videoReady, asset]);

  const boxesAt = useMemo(() => {
    return (idx: number): MotFrameBox[] => {
      if (!asset) return [];
      return (asset.frames[String(idx)] as MotFrameBox[] | undefined) ?? [];
    };
  }, [asset]);

  const currentBoxes = useMemo(() => boxesAt(safeFrame), [boxesAt, safeFrame]);
  const prevBoxes = useMemo(() => boxesAt(safeFrame - 1), [boxesAt, safeFrame]);
  const prevPrevBoxes = useMemo(() => boxesAt(safeFrame - 2), [boxesAt, safeFrame]);

  const predicted = useMemo(
    () => predictNextBoxesConstantVelocity(prevBoxes, prevPrevBoxes),
    [prevBoxes, prevPrevBoxes],
  );

  const detections = useMemo<MotDetection[]>(
    () => currentBoxes.map((row) => ({ box: [row[1], row[2], row[3], row[4]] as MotBox })),
    [currentBoxes],
  );

  const association = useMemo(
    () =>
      computeMotAssociation(predicted, detections, {
        iouWeight,
        appearanceWeight: 1 - iouWeight,
        gateThreshold,
      }),
    [predicted, detections, iouWeight, gateThreshold],
  );

  const matchedTrackIds = useMemo(
    () => new Set(association.matches.map((m) => m.trackId)),
    [association],
  );

  // 已匹配的「当前帧检测框索引」，用于判定检测框是否成功延续旧 ID
  const matchedDetIndices = useMemo(
    () => new Set(association.matches.map((m) => m.detIdx)),
    [association],
  );

  // 行人数量最多的「拥挤交汇帧」
  const crowdedFrame = useMemo(() => {
    if (!asset) return 0;
    let best = 0;
    let bestCount = -1;
    for (const key of Object.keys(asset.frames)) {
      const n = asset.frames[key].length;
      if (n > bestCount) {
        bestCount = n;
        best = Number(key);
      }
    }
    return best;
  }, [asset]);

  const selectedSummary = useMemo(
    () => asset?.tracksSummary.find((t) => t.trackId === selectedTrackId) ?? null,
    [asset, selectedTrackId],
  );

  // ------------------------------------------------------------------
  // 画布绘制：视频帧（或深色网格兜底）+ 检测框 / 预测框 / 匹配连线 / 尾迹
  // ------------------------------------------------------------------
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !asset) return;
    const W = asset.width;
    const H = asset.height;
    canvas.width = W;
    canvas.height = H;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;
    ctx.clearRect(0, 0, W, H);

    const video = videoRef.current;
    if (video && videoReady && video.videoWidth > 0) {
      ctx.drawImage(video, 0, 0, W, H);
    } else {
      // 视频未就绪时的兜底：深色坐标系网格
      ctx.fillStyle = '#0F172A';
      ctx.fillRect(0, 0, W, H);
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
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
    }

    const drawBox = (
      box: MotBox,
      color: string,
      opts: { dashed?: boolean; lineWidth?: number; label?: string } = {},
    ) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = opts.lineWidth ?? 2;
      if (opts.dashed) ctx.setLineDash([6, 4]);
      ctx.strokeRect(box[0], box[1], box[2] - box[0], box[3] - box[1]);
      ctx.setLineDash([]);
      if (opts.label) {
        ctx.font = 'bold 11px monospace';
        const tw = ctx.measureText(opts.label).width + 8;
        ctx.fillStyle = 'rgba(15, 23, 42, 0.86)';
        ctx.fillRect(box[0], Math.max(0, box[1] - 15), tw, 15);
        ctx.fillStyle = color;
        ctx.fillText(opts.label, box[0] + 4, Math.max(11, box[1] - 4));
      }
      ctx.restore();
    };

    // 步骤 4：ID 尾迹（先画，避免压住框）
    if (step === 3) {
      const from = Math.max(0, safeFrame - trailLen);
      for (const summary of asset.tracksSummary) {
        const isSelected = summary.trackId === selectedTrackId;
        if (!isSelected && (summary.endFrame < from || summary.startFrame > safeFrame)) continue;
        const start = isSelected ? summary.startFrame : from;
        const pts: Array<[number, number]> = [];
        for (let f = start; f <= safeFrame; f++) {
          const row = (asset.frames[String(f)] ?? []).find((r) => r[0] === summary.trackId);
          if (!row) continue;
          pts.push([(row[1] + row[3]) / 2, (row[2] + row[4]) / 2]);
        }
        if (pts.length < 2) continue;
        ctx.save();
        ctx.strokeStyle = trackColor(summary.trackId);
        ctx.globalAlpha = isSelected ? 1 : 0.75;
        ctx.lineWidth = isSelected ? 3 : 1.8;
        ctx.beginPath();
        pts.forEach(([x, y], i) => {
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
        ctx.restore();
      }
    }

    // 步骤 2/3：卡尔曼预测框（青色虚线）与速度矢量
    if (step === 1 || step === 2) {
      for (const track of predicted) {
        drawBox(track.box, '#22D3EE', { dashed: true, lineWidth: 1.6 });
        if (track.hasVelocity) {
          const px = (track.prevBox[0] + track.prevBox[2]) / 2;
          const py = (track.prevBox[1] + track.prevBox[3]) / 2;
          const qx = (track.box[0] + track.box[2]) / 2;
          const qy = (track.box[1] + track.box[3]) / 2;
          ctx.save();
          ctx.strokeStyle = '#22D3EE';
          ctx.fillStyle = '#22D3EE';
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.moveTo(px, py);
          ctx.lineTo(qx, qy);
          ctx.stroke();
          const ang = Math.atan2(qy - py, qx - px);
          ctx.beginPath();
          ctx.moveTo(qx, qy);
          ctx.lineTo(qx - Math.cos(ang - 0.5) * 6, qy - Math.sin(ang - 0.5) * 6);
          ctx.lineTo(qx - Math.cos(ang + 0.5) * 6, qy - Math.sin(ang + 0.5) * 6);
          ctx.closePath();
          ctx.fill();
          ctx.restore();
        }
      }
    }

    // 当前帧检测框
    currentBoxes.forEach((row, detIdx) => {
      const box: MotBox = [row[1], row[2], row[3], row[4]];
      const color = trackColor(row[0]);
      const isMatched = step === 2 ? matchedDetIndices.has(detIdx) : true;
      drawBox(box, isMatched ? color : '#F59E0B', {
        lineWidth: step === 0 ? 2 : 2.2,
        label: `ID ${row[0]}`,
      });

      // 步骤 3：匹配连线（轨迹预测中心 → 检测中心）
      if (step === 2) {
        const match = association.matches.find((m) => m.detIdx === detIdx);
        if (match) {
          const track = predicted.find((t) => t.trackId === match.trackId);
          if (track) {
            const tx = (track.box[0] + track.box[2]) / 2;
            const ty = (track.box[1] + track.box[3]) / 2;
            const dx = (box[0] + box[2]) / 2;
            const dy = (box[1] + box[3]) / 2;
            ctx.save();
            ctx.strokeStyle = '#22C55E';
            ctx.lineWidth = 1.8;
            ctx.beginPath();
            ctx.moveTo(tx, ty);
            ctx.lineTo(dx, dy);
            ctx.stroke();
            ctx.restore();
          }
        }
      }
    });

    // 步骤 3：未匹配轨迹标红框（丢失保活）
    if (step === 2) {
      for (const track of predicted) {
        if (matchedTrackIds.has(track.trackId)) continue;
        drawBox(track.box, '#E11D48', { lineWidth: 2, label: `ID ${track.trackId} 丢失` });
      }
    }

    // 步骤 4：选中轨迹高亮当前框
    if (step === 3 && selectedTrackId !== null) {
      const row = currentBoxes.find((r) => r[0] === selectedTrackId);
      if (row) {
        drawBox([row[1], row[2], row[3], row[4]], '#FFFFFF', { lineWidth: 3 });
      }
    }
  }, [
    asset,
    safeFrame,
    step,
    currentBoxes,
    predicted,
    association,
    matchedTrackIds,
    matchedDetIndices,
    trailLen,
    selectedTrackId,
    videoReady,
    drawTick,
  ]);

  const auditItems = useMemo<AuditFilterItem[]>(() => {
    if (!asset) return [];
    const activeIds = new Set(currentBoxes.map((r) => r[0]));
    return asset.tracksSummary.map((t) => ({
      id: String(t.trackId),
      label: `ID ${t.trackId}`,
      status: activeIds.has(t.trackId) ? ('kept' as const) : ('rejected' as const),
      metricText: `帧 ${t.startFrame}~${t.endFrame}`,
      reason: `存活 ${t.frameCount} 帧 · 平均速度 ${t.avgSpeedPx.toFixed(2)} px/帧 · ${
        activeIds.has(t.trackId) ? '当前帧在画面内' : '当前帧不在画面内'
      }`,
    }));
  }, [asset, currentBoxes]);

  const matrixRowLabels = useMemo(
    () => predicted.map((t) => `ID ${t.trackId}`),
    [predicted],
  );
  const matrixColLabels = useMemo(
    () => detections.map((_, i) => `Det #${i + 1}`),
    [detections],
  );

  const liveSubstitution = useMemo<LiveSubstitutionBlock | undefined>(() => {
    if (step !== 2) return undefined;
    if (selectedCell) {
      const [ti, di] = selectedCell;
      const cost = association.costMatrix[ti]?.[di];
      if (cost === undefined) return undefined;
      const iou = association.iouMatrix[ti][di];
      const app = association.appMatrix[ti][di];
      return {
        label: `轨迹 #${ti + 1}（ID ${predicted[ti]?.trackId ?? '—'}）× 检测 #${di + 1} 代价代入`,
        expression: `C = λ(1-IoU) + (1-λ)·d_app = ${association.lambda.toFixed(2)}×(1-${iou.toFixed(3)}) + ${(1 - association.lambda).toFixed(2)}×${app.toFixed(3)}`,
        result: `= ${cost.toFixed(3)}  vs  τ_gate = ${gateThreshold.toFixed(2)}`,
        verdict: cost <= gateThreshold ? '未超门控 → 参与匹配' : '超门控 → 该配对被禁止',
        verdictTone: cost <= gateThreshold ? 'success' : 'danger',
      };
    }
    return {
      label: `第 ${safeFrame} 帧匹配结果`,
      expression: `轨迹 ${predicted.length} 条 × 检测 ${detections.length} 个 · λ=${association.lambda.toFixed(2)} · τ_gate=${gateThreshold.toFixed(2)}`,
      result: `匹配 ${association.matches.length} 对 · 拒配 ${association.gatedPairs.length} 对`,
      verdict: `丢失轨迹 ${association.unmatchedTracks.length} 条 · 新生检测 ${association.unmatchedDetections.length} 个`,
      verdictTone: association.unmatchedTracks.length > 0 ? 'danger' : 'success',
    };
  }, [step, selectedCell, association, predicted, detections, gateThreshold, safeFrame]);

  const flowNodes = useMemo(
    () => [
      {
        id: 'detect',
        title: 'YOLOv5 检测',
        inputLabel: `第 ${safeFrame} 帧`,
        outputLabel: `${currentBoxes.length} 个检测框`,
        metricLabel: '逐帧独立',
        thumbnailUrl: asset?.keyframeUrls[0] ? resolveAssetUrl(asset.keyframeUrls[0].url) : undefined,
      },
      {
        id: 'predict',
        title: '卡尔曼预测',
        inputLabel: `前两帧 ${prevBoxes.length} 条轨迹`,
        outputLabel: `${predicted.length} 个预测框`,
        metricLabel: `${predicted.filter((t) => t.hasVelocity).length} 条有速度`,
        thumbnailUrl: asset?.keyframeUrls[1] ? resolveAssetUrl(asset.keyframeUrls[1].url) : undefined,
      },
      {
        id: 'match',
        title: '代价矩阵匹配',
        inputLabel: `λ=${association.lambda.toFixed(2)}`,
        outputLabel: `匹配 ${association.matches.length} 对`,
        metricLabel: `拒配 ${association.gatedPairs.length} 对`,
        thumbnailUrl: asset?.keyframeUrls[2] ? resolveAssetUrl(asset.keyframeUrls[2].url) : undefined,
        retentionPercent:
          predicted.length > 0 ? (association.matches.length / predicted.length) * 100 : undefined,
      },
      {
        id: 'trail',
        title: 'ID 尾迹审计',
        inputLabel: `尾迹 ${trailLen} 帧`,
        outputLabel: `${asset?.tracksSummary.length ?? 0} 条轨迹`,
        metricLabel: selectedSummary ? `聚焦 ID ${selectedSummary.trackId}` : '点击审计条目',
        thumbnailUrl: asset?.keyframeUrls[2] ? resolveAssetUrl(asset.keyframeUrls[2].url) : undefined,
      },
    ],
    [safeFrame, currentBoxes, prevBoxes, predicted, association, trailLen, asset, selectedSummary],
  );

  const activeStep = STEPS[step];
  const handleStepChange = (index: number) => {
    setStep(index);
    setSelectedCell(null);
  };

  return (
    <AlgorithmWorkbench
      resourceNotice={assetNotice}
      title="多目标跟踪 MOT：YOLOv5 + DeepSORT"
      subtitle="基于上机 7 真实 vtest 行人跟踪产物：轨迹尾迹回放 + 前端实时联合代价矩阵 + 匈牙利匹配与轨迹状态机剖析"
      engine="L3+L1"
      steps={STEPS}
      currentStep={step}
      onStepChange={handleStepChange}
      flowchartSlot={
        <AlgorithmFlowchartPanel
          spec={DEEPSORT_FLOWCHART}
          currentStep={step}
          onStepChange={handleStepChange}
          liveMetrics={{ cost: `λ=${iouWeight.toFixed(2)}`, gate: `τ=${gateThreshold.toFixed(2)}` }}
        />
      }
      speed={speed}
      onSpeedChange={setSpeed}
      enableMacroTour
      onReset={() => {
        setIouWeight(0.7);
        setGateThreshold(0.7);
        setTrailLen(40);
        setSelectedTrackId(null);
        setSelectedCell(null);
        setPlaying(false);
      }}
      stageSlot={
        <CanvasViewport
          width={asset?.width ?? 768}
          height={asset?.height ?? 576}
          darkSlot={darkSlot}
          onDarkSlotChange={setDarkSlot}
          captionLeft={
            step === 0
              ? '实线框 = 当前帧 YOLOv5 检测框（颜色对应 ID），检测本身不含身份信息'
              : step === 1
                ? '青色虚线框 = 卡尔曼常速度预测框，青色箭头 = 帧间位移速度矢量'
                : step === 2
                  ? '绿色连线 = 匈牙利匹配成功的轨迹↔检测；红框 = 丢失保活轨迹；琥珀框 = 将诞生新 ID'
                  : '彩色折线 = 各 Track ID 的历史尾迹，白框 = 当前聚焦轨迹'
          }
          captionRight={
            asset
              ? `第 ${safeFrame}/${asset.totalFrames - 1} 帧 · 检测 ${currentBoxes.length} · 轨迹 ${asset.tracksSummary.length}`
              : undefined
          }
        >
          <div className="relative flex w-full flex-col items-center">
            {asset?.videoUrl && (
              <video
                ref={videoRef}
                src={resolveAssetUrl(asset.videoUrl)}
                muted
                playsInline
                preload="auto"
                aria-hidden="true"
                style={{
                  position: 'absolute',
                  width: 1,
                  height: 1,
                  opacity: 0,
                  pointerEvents: 'none',
                }}
              />
            )}
            <canvas
              ref={canvasRef}
              className="block max-h-[340px] w-auto max-w-full rounded-lg shadow-md"
            />
          </div>
        </CanvasViewport>
      }
      controlsSlot={
        <>
          <div className="spectral-panel space-y-3 p-3.5 text-xs">
            <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
              关联参数与尾迹设置
            </div>

            {step === 2 && (
              <>
                <div>
                  <div className="mb-1 flex justify-between">
                    <span>IoU 权重 λ（外观权重 = 1-λ）</span>
                    <span className="mono font-bold" style={{ color: 'var(--accent-primary)' }}>
                      {iouWeight.toFixed(2)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={iouWeight}
                    onChange={(e) => setIouWeight(Number(e.target.value))}
                    aria-label="IoU 权重"
                  />
                </div>

                <div>
                  <div className="mb-1 flex justify-between">
                    <span>门控阈值 τ_gate</span>
                    <span className="mono font-bold" style={{ color: 'var(--sem-outlier)' }}>
                      {gateThreshold.toFixed(2)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.2}
                    max={0.95}
                    step={0.05}
                    value={gateThreshold}
                    onChange={(e) => setGateThreshold(Number(e.target.value))}
                    aria-label="门控阈值"
                  />
                </div>
              </>
            )}

            {step === 3 && (
              <div>
                <div className="mb-1 flex justify-between">
                  <span>尾迹长度</span>
                  <span className="mono font-bold" style={{ color: 'var(--accent-secondary)' }}>
                    {trailLen} 帧
                  </span>
                </div>
                <input
                  type="range"
                  min={10}
                  max={80}
                  step={5}
                  value={trailLen}
                  onChange={(e) => setTrailLen(Number(e.target.value))}
                  aria-label="尾迹长度"
                />
              </div>
            )}

            {step < 2 && (
              <div className="mono rounded bg-white/70 p-2 leading-relaxed">
                当前帧检测 {currentBoxes.length} 个 · 上一帧轨迹 {prevBoxes.length} 条
                <br />
                预测框 {predicted.length} 个（{predicted.filter((t) => t.hasVelocity).length} 条有速度）
              </div>
            )}
          </div>

          <ScenarioPresetBar
            presets={[
              {
                id: 'crowded',
                label: '拥挤交汇帧匹配解剖',
                badge: `第 ${crowdedFrame} 帧`,
                observation:
                  '已跳到行人数量最多的帧并切到代价矩阵步骤：轨迹与检测数量最多，矩阵最密集，匹配与拒配一目了然',
                onApply: () => {
                  setStep(2);
                  setFrameIdx(crowdedFrame);
                  setGateThreshold(0.7);
                  setIouWeight(0.7);
                  setSelectedCell(null);
                  setPlaying(false);
                },
              },
              {
                id: 'long-trail',
                label: '长尾迹全局路径视图',
                badge: '尾迹 60 帧',
                observation:
                  '已切到 ID 尾迹步骤并把尾迹长度拉到 60 帧：可以完整看到每个行人的行走路径与 ID 切换位置',
                onApply: () => {
                  setStep(3);
                  setTrailLen(60);
                  setPlaying(false);
                },
              },
              {
                id: 'strict-gate',
                label: '严苛门控观察断链',
                badge: 'τ=0.30',
                observation:
                  '已把门控阈值收紧到 0.30：原本能匹配上的轨迹出现拒配告警，红色丢失框增多，演示 ID 断链',
                onApply: () => {
                  setStep(2);
                  setGateThreshold(0.3);
                  setIouWeight(0.7);
                  setSelectedCell(null);
                },
              },
            ]}
          />

          {totalFrames > 1 && (
            <div className="spectral-panel p-3 text-xs">
              <SubStepScrubber
                title="视频帧逐帧回放"
                unitLabel="帧"
                current={safeFrame}
                total={totalFrames}
                onChange={(i) => setFrameIdx(i)}
                isPlaying={playing}
                onTogglePlay={() => setPlaying((p) => !p)}
                onReset={() => {
                  setPlaying(false);
                  setFrameIdx(0);
                }}
                autoPlayIntervalMs={Math.max(200, Math.round(700 / speed))}
                stepSummary={`第 ${safeFrame} 帧 · 检测 ${currentBoxes.length} 个 · 预测轨迹 ${predicted.length} 条`}
                markers={[
                  { index: crowdedFrame, label: '行人最多的帧', tone: 'warning' as const },
                ]}
              />
            </div>
          )}
        </>
      }
      analysisSlot={
        step === 2 ? (
          <>
            <div className="spectral-panel space-y-2 p-3.5 text-xs">
              <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                联合代价矩阵（行 = 已跟踪轨迹，列 = 当前帧检测）
              </div>
              {association.costMatrix.length > 0 && association.costMatrix[0].length > 0 ? (
                <MatrixHeatmap
                  matrix={association.costMatrix}
                  rowLabels={matrixRowLabels}
                  colLabels={matrixColLabels}
                  highlightDiagonal={false}
                  mode="distance"
                  threshold={gateThreshold}
                  valueDigits={2}
                  selectedCell={selectedCell}
                  onSelectCell={(r, c) => setSelectedCell([r, c])}
                />
              ) : (
                <div className="mono py-3 text-center" style={{ color: 'var(--text-muted)' }}>
                  当前帧没有可关联的轨迹或检测
                </div>
              )}
              <div className="text-[11px] leading-relaxed" style={{ color: 'var(--text-muted)' }}>
                行 = 已跟踪轨迹（真实 Track ID），列 = 当前帧检测框；绿 = 代价低于门控可参与匹配，红 = 超门控被拒。
              </div>
            </div>

            <div className="spectral-panel space-y-1.5 p-3.5 text-xs">
              <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                匹配明细
              </div>
              {association.matches.length === 0 ? (
                <div className="mono" style={{ color: 'var(--text-muted)' }}>
                  无成功匹配
                </div>
              ) : (
                association.matches.map((m) => (
                  <div key={`${m.trackId}-${m.detIdx}`} className="mono flex justify-between gap-2">
                    <span>
                      ID {m.trackId} → 检测 #{m.detIdx + 1}
                    </span>
                    <span style={{ color: 'var(--sem-inlier)' }}>
                      C={m.cost.toFixed(3)} · IoU={m.iou.toFixed(2)}
                    </span>
                  </div>
                ))
              )}
              {association.unmatchedTracks.length > 0 && (
                <div className="mono" style={{ color: 'var(--sem-outlier)' }}>
                  丢失轨迹 ID：{association.unmatchedTracks.join(', ')}
                </div>
              )}
              {association.unmatchedDetections.length > 0 && (
                <div className="mono" style={{ color: 'var(--sem-anchor)' }}>
                  新生检测：{association.unmatchedDetections.map((d) => `#${d + 1}`).join(', ')}
                </div>
              )}
            </div>
          </>
        ) : (
          <AuditFilterPanel
            title="Track ID 生命周期审计（点击聚焦该轨迹）"
            items={auditItems}
            selectedId={selectedTrackId !== null ? String(selectedTrackId) : null}
            onSelect={(id) => setSelectedTrackId(id === null ? null : Number(id))}
            maxHeightClass="max-h-72"
          />
        )
      }
      formulaSlot={
        <FormulaCodeCard
          title={activeStep.formulaTitle ?? activeStep.title}
          description={activeStep.summary}
          formula={activeStep.formulaLatex ?? ''}
          pseudoCode={activeStep.pseudoCode}
          highlightLines={activeStep.highlightLines}
          liveSubstitution={liveSubstitution}
        />
      }
      insightSlot={
        <div className="spectral-panel space-y-2.5 p-3.5 text-xs leading-relaxed">
          <div className="font-bold" style={{ color: 'var(--text-primary)' }}>
            DeepSORT 三段式流程
          </div>
          <div style={{ color: 'var(--text-secondary)' }}>
            检测（YOLOv5）逐帧独立给出框 → 卡尔曼预测框给出「这个 ID 下一帧大概在哪」→
            联合代价矩阵（IoU + 外观距离）与匈牙利算法完成 1-to-1 指派。
          </div>
          <div style={{ color: 'var(--text-secondary)' }}>
            门控阈值决定「多远算太远」：收紧门控会减少错误关联但更容易断链；放宽门控则可能把不同行人串成一条轨迹。
          </div>
          <div style={{ color: 'var(--text-secondary)' }}>
            本实验的回放帧号已换算为 0 起始视频帧索引；画布在视频未就绪时会自动降级为深色网格 + 真实坐标轨迹。
          </div>
          <div
            className="mono rounded-md px-2 py-1.5 text-[11px]"
            style={{ background: 'var(--bg-surface-alt)', color: 'var(--text-muted)' }}
          >
            {asset?.note ?? '加载 MOT 资产中…'}
          </div>
        </div>
      }
      stageFooterSlot={
        <ProcessFlowStrip
          title="MOT 分镜胶片带：检测 → 预测 → 代价矩阵匹配 → ID 尾迹"
          compact
          nodes={flowNodes}
          currentStep={step}
          onStepSelect={(idx) => {
            setStep(idx);
            setSelectedCell(null);
          }}
        />
      }
    />
  );
};

export default DeepSortMotLab;
