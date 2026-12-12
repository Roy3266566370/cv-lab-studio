import { useLabImage, useLabJson } from '../../components/workbench/useLabResource';
import React, { useEffect, useMemo, useRef, useState } from 'react';
import { AlgorithmWorkbench } from '../../components/workbench/AlgorithmWorkbench';
import { AlgorithmFlowchartPanel } from '../../components/workbench/AlgorithmFlowchartPanel';
import { YOLO3_FLOWCHART } from './flowcharts';
import { AuditFilterPanel, type AuditFilterItem } from '../../components/workbench/AuditFilterPanel';
import { CanvasViewport } from '../../components/workbench/CanvasViewport';
import { FormulaCodeCard, type LiveSubstitutionBlock } from '../../components/workbench/FormulaCodeCard';
import { ProcessFlowStrip } from '../../components/workbench/ProcessFlowStrip';
import { ScenarioPresetBar } from '../../components/workbench/ScenarioPresetBar';
import { SubStepScrubber } from '../../components/workbench/SubStepScrubber';
import { computeIoUBreakdownXyxy, runGreedyNms, runGreedyNmsTrace } from '../../core/algorithms/detection';
import {
  createSyntheticCalibrationImageData,
} from '../../core/assetLoader';
import type { AlgorithmLabProps, NormalizedDetection, PipelineStep } from '../../core/types';

interface YoloDetectionItem extends NormalizedDetection {
  isRawAnchor?: boolean;
}

interface YoloAsset {
  model: string;
  imageUrl: string;
  imageWidth: number;
  imageHeight: number;
  officialCount: number;
  detections: YoloDetectionItem[];
}

const YOLO_INPUT_SIZE = 416;
const YOLO_SCALES = [
  { stride: 32, label: '大目标', size: 30, color: 'var(--accent-primary)' },
  { stride: 16, label: '中目标', size: 44, color: 'var(--accent-secondary)' },
  { stride: 8, label: '小目标', size: 60, color: 'var(--sem-inlier)' },
] as const;

const STEPS: PipelineStep[] = [
  {
    id: 'yolo-input',
    title: '图像输入与多尺度特征预处理',
    summary: '保持原图宽高比，将图像缩放并填充为 416×416；Darknet-53 为三个检测尺度提供特征',
    formulaTitle: 'Letterbox 等比缩放与特征图尺寸',
    formulaLatex: 'r = \\min(416/W, 416/H), \\quad S = 416 / \\mathrm{stride}',
  },
  {
    id: 'yolo-grid',
    title: 'S×S 特征网格划分',
    summary: '将整图划分为 S×S 网格；目标几何中心落在哪个格子内，就由该网格单元负责回归该目标',
    formulaTitle: 'YOLO 网格中心偏移解码方程',
    formulaLatex: 'b_x = σ(t_x) + c_x ,  b_y = σ(t_y) + c_y ,  b_w = p_w e^{t_w} ,  b_h = p_h e^{t_h}',
  },
  {
    id: 'yolo-anchors',
    title: '多尺度候选框预测',
    summary: 'Darknet-53 在 13×13 / 26×26 / 52×52 三个特征尺度并行密集输出候选框，同一目标常被相邻 Anchor 重复命中',
    formulaTitle: '联合目标置信度与条件类别概率',
    formulaLatex: 'Score_c = Pr(Object) · IoU_pred^{truth} · Pr(Class_c | Object)',
  },
  {
    id: 'yolo-conf',
    title: '置信度阈值初筛',
    summary: '滤除 Score < T_conf 的低置信度背景框，大幅减少后续两两 IoU 计算开销',
    formulaTitle: '置信度门控筛选',
    formulaLatex: 'B_valid = { b_i ∈ B_all  |  Score(b_i) ≥ T_conf }',
  },
  {
    id: 'yolo-nms',
    title: '前端实时贪心 NMS 抑制',
    summary: '绿色实线框为最终保留检测结果，红色虚线框为同类别 IoU 超阈值被抑制的冗余框',
    formulaTitle: '非极大值抑制 (Non-Maximum Suppression)',
    formulaLatex: 'Suppress b_j  iff  Class(b_j) = Class(b*)  ∧  IoU(b*, b_j) > τ_nms',
    pseudoCode: [
      'sorted = candidates.filter(b => b.score >= confThresh).sortByScoreDesc()',
      'for cand in sorted:',
      '  if any(k => k.cls == cand.cls && IoU(k, cand) > iouThresh, kept):',
      '    suppressed.push(cand)  // 绘制红色虚线抑制框',
      '  else: kept.push(cand)    // 绘制绿色实线保留框',
    ],
    highlightLines: [2, 3, 4],
  },
];

export const YoloLab: React.FC<AlgorithmLabProps> = ({ initialView }) => {
  const [step, setStep] = useState(() => {
    const index = STEPS.findIndex(({ id }) => id === initialView);
    return index >= 0 ? index : 4;
  });
  const [asset, setAsset] = useState<YoloAsset | null>(null);
  const [imgData, setImgData] = useState<ImageData>(() =>
    createSyntheticCalibrationImageData(600, 390),
  );

  const [gridS, setGridS] = useState<7 | 13 | 19>(13);
  const [showGrid, setShowGrid] = useState(true);
  const [confThresh, setConfThresh] = useState(0.45);
  const [iouThresh, setIouThresh] = useState(0.45);
  const [hoverCell, setHoverCell] = useState<{
    gx: number;
    gy: number;
    bestCls: string;
    bestScore: number;
  } | null>(null);

  const [speed, setSpeed] = useState(1);
  const [darkSlot, setDarkSlot] = useState(true);
  const [selectedBoxId, setSelectedBoxId] = useState<string | number | null>(null);
  // NMS 逐轮回放的当前轮次与独立播放开关（与顶部宏观导览互不干扰）
  const [nmsRound, setNmsRound] = useState(0);
  const [nmsPlaying, setNmsPlaying] = useState(false);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const assetNotice = useLabJson<YoloAsset>('data/m4-detection/yolov3.json', setAsset);
  const imageNotice = useLabImage(asset?.imageUrl, 720, setImgData);

  const effectiveConfThresh = step === 2 ? 0.18 : confThresh;
  const allDetections = useMemo(() => asset?.detections ?? [], [asset]);
  const sourceWidth = asset?.imageWidth ?? imgData.width;
  const sourceHeight = asset?.imageHeight ?? imgData.height;
  const inputScale = YOLO_INPUT_SIZE / Math.max(sourceWidth, sourceHeight);
  const scaledWidth = Math.round(sourceWidth * inputScale);
  const scaledHeight = Math.round(sourceHeight * inputScale);

  const nmsResult = useMemo(() => {
    return runGreedyNms(allDetections, {
      scoreThreshold: effectiveConfThresh,
      iouThreshold: iouThresh,
      classAware: true,
    });
  }, [allDetections, effectiveConfThresh, iouThresh]);

  // 逐轮可回放 NMS 轨迹（与 nmsResult 结果一致）
  const nmsTrace = useMemo(
    () => runGreedyNmsTrace(allDetections, effectiveConfThresh, iouThresh, true),
    [allDetections, effectiveConfThresh, iouThresh],
  );

  useEffect(() => {
    setNmsRound(Math.max(0, nmsTrace.rounds.length - 1));
  }, [nmsTrace.rounds.length]);

  const safeNmsRound = Math.min(nmsRound, Math.max(0, nmsTrace.rounds.length - 1));
  const currentRound = nmsTrace.rounds[safeNmsRound] ?? null;

  // 截至当前轮的累积 keep / suppress 判定
  const roundDecision = useMemo(() => {
    const keeper = new Set<string | number>();
    const supp = new Map<string | number, { by: string | number; iou: number }>();
    for (let i = 0; i <= safeNmsRound && i < nmsTrace.rounds.length; i++) {
      const r = nmsTrace.rounds[i];
      keeper.add(r.selectedBoxId);
      for (const c of r.comparisons) if (c.suppressed) supp.set(c.candidateId, { by: r.selectedBoxId, iou: c.iou });
    }
    return { keeper, supp };
  }, [nmsTrace.rounds, safeNmsRound]);

  // AuditFilterPanel 候选审计条目（保留 / 被谁抑制 + IoU）
  const nmsAuditItems = useMemo<AuditFilterItem[]>(() => {
    return nmsTrace.rounds
      .flatMap((r) => [
        {
          id: String(r.selectedBoxId),
          label: `#${r.selectedBoxId} ${r.className}`,
          status: 'kept' as const,
          metricText: `score=${r.selectedScore.toFixed(2)}`,
          reason: `第 ${r.round} 轮胜出 keeper → 最终保留`,
        },
        ...r.comparisons
          .filter((c) => c.suppressed)
          .map((c) => ({
            id: String(c.candidateId),
            label: `#${c.candidateId}`,
            status: 'rejected' as const,
            metricText: `IoU=${c.iou.toFixed(3)}`,
            reason: `与 keeper #${r.selectedBoxId} 同类且 IoU ${c.iou.toFixed(3)} > τ=${iouThresh.toFixed(2)} → 本轮抑制`,
          })),
      ])
      .concat(
        // 未过置信阈值被初筛淘汰者
        allDetections
          .filter((d) => d.score < effectiveConfThresh)
          .map((d) => ({
            id: String(d.id),
            label: `#${d.id} ${d.className}`,
            status: 'rejected' as const,
            metricText: `score=${d.score.toFixed(2)}`,
            reason: `score < T_conf ${effectiveConfThresh.toFixed(2)} → NMS 前过滤`,
          })),
      );
  }, [nmsTrace.rounds, allDetections, effectiveConfThresh, iouThresh]);

  const passCount = useMemo(
    () => allDetections.filter((d) => d.score >= effectiveConfThresh).length,
    [allDetections, effectiveConfThresh],
  );

  const selectedDetection = useMemo(() => {
    if (allDetections.length === 0) return null;
    return (
      allDetections.find((d) => d.id === selectedBoxId) ??
      [...allDetections].sort((a, b) => b.score - a.score)[0]
    );
  }, [allDetections, selectedBoxId]);

  const selectedTrace = useMemo(
    () => nmsResult.trace.find((t) => t.boxId === selectedDetection?.id) ?? null,
    [nmsResult, selectedDetection],
  );

  const selectedGeometry = useMemo(() => {
    if (!selectedDetection) return null;
    const [x1, y1, x2, y2] = selectedDetection.box_xyxy;
    const cx = (x1 + x2) / 2;
    const cy = (y1 + y2) / 2;
    const wOrig = asset?.imageWidth ?? imgData.width;
    const hOrig = asset?.imageHeight ?? imgData.height;
    const gx = Math.max(0, Math.min(gridS - 1, Math.floor((cx / wOrig) * gridS)));
    const gy = Math.max(0, Math.min(gridS - 1, Math.floor((cy / hOrig) * gridS)));
    const cellW = wOrig / gridS;
    const cellH = hOrig / gridS;
    return {
      cx,
      cy,
      width: x2 - x1,
      height: y2 - y1,
      gx,
      gy,
      xOffset: cx / cellW - gx,
      yOffset: cy / cellH - gy,
    };
  }, [selectedDetection, asset, imgData, gridS]);

  const selectedIouBreakdown = useMemo(() => {
    if (!selectedDetection) return null;
    if (selectedTrace?.status === 'suppressed' && selectedTrace.suppressedById != null) {
      const keeper = allDetections.find((d) => d.id === selectedTrace.suppressedById);
      if (keeper) {
        return {
          other: keeper,
          breakdown: computeIoUBreakdownXyxy(selectedDetection.box_xyxy, keeper.box_xyxy),
          mode: 'suppressed' as const,
        };
      }
    }
    if (selectedTrace?.status === 'kept') {
      let best: { other: YoloDetectionItem; breakdown: ReturnType<typeof computeIoUBreakdownXyxy> } | null = null;
      for (const other of nmsResult.kept) {
        if (other.id === selectedDetection.id || other.classId !== selectedDetection.classId) continue;
        const breakdown = computeIoUBreakdownXyxy(selectedDetection.box_xyxy, other.box_xyxy);
        if (!best || breakdown.iou > best.breakdown.iou) best = { other, breakdown };
      }
      return best ? { ...best, mode: 'kept' as const } : null;
    }
    return null;
  }, [selectedDetection, selectedTrace, allDetections, nmsResult]);

  const yoloFlowNodes = useMemo(
    () => [
      {
        id: 'input',
        title: '输入图像',
        inputLabel: `${asset?.imageWidth ?? imgData.width}×${asset?.imageHeight ?? imgData.height}×3`,
        outputLabel: 'Letterbox 416×416',
        metricLabel: asset?.model ?? 'YOLO',
      },
      {
        id: 'grid',
        title: '网格责任分配',
        inputLabel: '图像中心点',
        outputLabel: `${gridS}×${gridS} cells`,
        metricLabel: selectedGeometry ? `cell(${selectedGeometry.gx},${selectedGeometry.gy})` : '待选择',
      },
      {
        id: 'candidates',
        title: '候选框解码',
        inputLabel: 'anchor+offset',
        outputLabel: `${allDetections.length} candidates`,
        metricLabel: '多尺度',
      },
      {
        id: 'filter',
        title: '置信度过滤',
        inputLabel: `Tconf=${effectiveConfThresh.toFixed(2)}`,
        outputLabel: `${passCount} pass`,
        metricLabel: `${allDetections.length - passCount} reject`,
        shapeBadge: `${allDetections.length} → ${passCount}`,
        retentionPercent:
          allDetections.length > 0 ? (passCount / allDetections.length) * 100 : undefined,
      },
      {
        id: 'nms',
        title: '贪心 NMS',
        inputLabel: `τiou=${iouThresh.toFixed(2)}`,
        outputLabel: `${nmsResult.kept.length} final`,
        metricLabel: `${nmsResult.suppressed.length} suppressed`,
        shapeBadge: `${passCount} → ${nmsResult.kept.length}`,
        retentionPercent: passCount > 0 ? (nmsResult.kept.length / passCount) * 100 : undefined,
      },
    ],
    [asset, imgData, gridS, selectedGeometry, allDetections, effectiveConfThresh, passCount, iouThresh, nmsResult],
  );

  // 渲染交通场景、网格、目标中心点与保留/抑制框
  useEffect(() => {
    const c = canvasRef.current;
    if (!c) return;
    const w = imgData.width;
    const h = imgData.height;
    c.width = w;
    c.height = h;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;

    ctx.putImageData(imgData, 0, 0);

    if (step === 0) {
      const label = `原图 ${sourceWidth}×${sourceHeight} → Letterbox ${YOLO_INPUT_SIZE}×${YOLO_INPUT_SIZE} · Darknet-53`;
      ctx.font = '12px system-ui';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = 'rgba(15,23,42,0.72)';
      ctx.fillRect(6, h - 25, Math.min(w - 12, ctx.measureText(label).width + 12), 18);
      ctx.fillStyle = '#FFFFFF';
      ctx.fillText(label, 12, h - 16, w - 24);
      return;
    }

    const sx = w / Math.max(1, asset?.imageWidth ?? w);
    const sy = h / Math.max(1, asset?.imageHeight ?? h);

    // 1. 绘制 SxS 特征网格
    if (showGrid || step === 1) {
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.24)';
      ctx.lineWidth = 1;
      for (let i = 1; i < gridS; i++) {
        const gx = (w / gridS) * i;
        const gy = (h / gridS) * i;
        ctx.beginPath();
        ctx.moveTo(gx, 0);
        ctx.lineTo(gx, h);
        ctx.moveTo(0, gy);
        ctx.lineTo(w, gy);
        ctx.stroke();
      }

      if (hoverCell) {
        const cw = w / gridS;
        const ch = h / gridS;
        ctx.fillStyle = 'rgba(6, 182, 212, 0.28)';
        ctx.strokeStyle = '#06B6D4';
        ctx.lineWidth = 2;
        ctx.fillRect(hoverCell.gx * cw, hoverCell.gy * ch, cw, ch);
        ctx.strokeRect(hoverCell.gx * cw, hoverCell.gy * ch, cw, ch);
      }
    }

    if (step === 1) {
      // 仅绘制负责预测的网格目标中心锚点
      for (const d of nmsResult.kept) {
        const cx = ((d.box_xyxy[0] + d.box_xyxy[2]) * 0.5) * sx;
        const cy = ((d.box_xyxy[1] + d.box_xyxy[3]) * 0.5) * sy;
        ctx.fillStyle = '#06B6D4';
        ctx.beginPath();
        ctx.arc(cx, cy, 4, 0, Math.PI * 2);
        ctx.fill();
      }
      return;
    }

    // 2. 绘制被抑制的冗余框（红色虚线）
    if (step === 2 || step === 4) {
      ctx.strokeStyle = 'rgba(225, 29, 72, 0.85)';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([5, 4]);
      for (const d of nmsResult.suppressed) {
        const [x1, y1, x2, y2] = d.box_xyxy;
        ctx.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);
      }
      ctx.setLineDash([]);
    }

    // 3. 绘制保留框（绿色实线 + 类别置信度标签）
    for (const d of nmsResult.kept) {
      const [x1, y1, x2, y2] = d.box_xyxy;
      const rx = x1 * sx;
      const ry = y1 * sy;
      const rw = (x2 - x1) * sx;
      const rh = (y2 - y1) * sy;

      ctx.strokeStyle = step === 2 ? '#F59E0B' : '#059669';
      ctx.lineWidth = 2.1;
      ctx.strokeRect(rx, ry, rw, rh);

      const tag = `${d.className} ${(d.score * 100).toFixed(0)}%`;
      ctx.font = 'bold 10px monospace';
      const tw = ctx.measureText(tag).width + 8;
      ctx.fillStyle = step === 2 ? 'rgba(217, 119, 6, 0.88)' : 'rgba(5, 150, 105, 0.9)';
      ctx.fillRect(rx, Math.max(0, ry - 15), tw, 15);
      ctx.fillStyle = '#FFFFFF';
      ctx.fillText(tag, rx + 4, Math.max(11, ry - 4));
    }

    // 4. 高亮当前追踪的候选框，并画出 NMS 抑制者之间的几何关系
    if (selectedDetection) {
      const [x1, y1, x2, y2] = selectedDetection.box_xyxy;
      const rx = x1 * sx;
      const ry = y1 * sy;
      const rw = (x2 - x1) * sx;
      const rh = (y2 - y1) * sy;
      ctx.save();
      ctx.strokeStyle = '#22D3EE';
      ctx.lineWidth = 3;
      ctx.strokeRect(rx - 1.5, ry - 1.5, rw + 3, rh + 3);
      ctx.fillStyle = '#22D3EE';
      ctx.beginPath();
      ctx.arc((x1 + x2) * 0.5 * sx, (y1 + y2) * 0.5 * sy, 4, 0, Math.PI * 2);
      ctx.fill();

      if (selectedGeometry) {
        const cw = w / gridS;
        const ch = h / gridS;
        ctx.strokeStyle = 'rgba(34, 211, 238, 0.72)';
        ctx.lineWidth = 1.4;
        ctx.strokeRect(selectedGeometry.gx * cw, selectedGeometry.gy * ch, cw, ch);

        // 网格左上角 (c_x, c_y) → 目标中心 (b_x, b_y) 的偏移矢量箭头
        const cellX = selectedGeometry.gx * cw;
        const cellY = selectedGeometry.gy * ch;
        const cx = (x1 + x2) * 0.5 * sx;
        const cy = (y1 + y2) * 0.5 * sy;
        ctx.strokeStyle = 'rgba(245, 158, 11, 0.95)';
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.moveTo(cellX, cellY);
        ctx.lineTo(cx, cy);
        ctx.stroke();
        const ang = Math.atan2(cy - cellY, cx - cellX);
        ctx.fillStyle = 'rgba(245, 158, 11, 0.95)';
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(cx - Math.cos(ang - 0.4) * 8, cy - Math.sin(ang - 0.4) * 8);
        ctx.lineTo(cx - Math.cos(ang + 0.4) * 8, cy - Math.sin(ang + 0.4) * 8);
        ctx.closePath();
        ctx.fill();
      }

      // 两框交并集矢量标注：交集半透明阴影 + 并集虚线外框 + IoU 中心标
      if (selectedIouBreakdown) {
        const a = selectedDetection.box_xyxy;
        const b = selectedIouBreakdown.other.box_xyxy;
        const ix1 = Math.max(a[0], b[0]);
        const iy1 = Math.max(a[1], b[1]);
        const ix2 = Math.min(a[2], b[2]);
        const iy2 = Math.min(a[3], b[3]);
        const ux1 = Math.min(a[0], b[0]);
        const uy1 = Math.min(a[1], b[1]);
        const ux2 = Math.max(a[2], b[2]);
        const uy2 = Math.max(a[3], b[3]);
        // 并集虚线外框
        ctx.save();
        ctx.setLineDash([6, 4]);
        ctx.strokeStyle = 'rgba(79, 70, 229, 0.85)';
        ctx.lineWidth = 1.6;
        ctx.strokeRect(ux1 * sx, uy1 * sy, (ux2 - ux1) * sx, (uy2 - uy1) * sy);
        ctx.setLineDash([]);
        // 交集半透明阴影
        if (ix2 > ix1 && iy2 > iy1) {
          ctx.fillStyle = 'rgba(79, 70, 229, 0.28)';
          ctx.fillRect(ix1 * sx, iy1 * sy, (ix2 - ix1) * sx, (iy2 - iy1) * sy);
          ctx.strokeStyle = 'rgba(79, 70, 229, 0.95)';
          ctx.lineWidth = 1.6;
          ctx.strokeRect(ix1 * sx, iy1 * sy, (ix2 - ix1) * sx, (iy2 - iy1) * sy);
          // 交集中心标注 IoU
          const icx = (ix1 + ix2) * 0.5 * sx;
          const icy = (iy1 + iy2) * 0.5 * sy;
          const label = `IoU ${selectedIouBreakdown.breakdown.iou.toFixed(2)}`;
          ctx.font = 'bold 11px monospace';
          const lw = ctx.measureText(label).width + 8;
          ctx.fillStyle = 'rgba(49, 46, 129, 0.92)';
          ctx.fillRect(icx - lw / 2, icy - 8, lw, 16);
          ctx.fillStyle = '#EEF2FF';
          ctx.textAlign = 'center';
          ctx.fillText(label, icx, icy + 4);
          ctx.textAlign = 'start';
        }
        ctx.restore();
      }

      if (selectedIouBreakdown?.mode === 'suppressed') {
        const [kx1, ky1, kx2, ky2] = selectedIouBreakdown.other.box_xyxy;
        const c1x = (x1 + x2) * 0.5 * sx;
        const c1y = (y1 + y2) * 0.5 * sy;
        const c2x = (kx1 + kx2) * 0.5 * sx;
        const c2y = (ky1 + ky2) * 0.5 * sy;
        ctx.strokeStyle = 'rgba(225, 29, 72, 0.85)';
        ctx.lineWidth = 2;
        ctx.setLineDash([6, 4]);
        ctx.beginPath();
        ctx.moveTo(c1x, c1y);
        ctx.lineTo(c2x, c2y);
        ctx.stroke();
        ctx.setLineDash([]);
        const label = `IoU ${selectedIouBreakdown.breakdown.iou.toFixed(3)}`;
        ctx.font = 'bold 10px monospace';
        const lw = ctx.measureText(label).width + 8;
        const lx = (c1x + c2x) / 2;
        const ly = (c1y + c2y) / 2;
        ctx.fillStyle = 'rgba(15, 23, 42, 0.88)';
        ctx.fillRect(lx - lw / 2, ly - 16, lw, 14);
        ctx.fillStyle = '#FCA5A5';
        ctx.fillText(label, lx - lw / 2 + 4, ly - 5);
      }
      ctx.restore();
    }

    // 4.2 逐轮 NMS 回放叠加（仅 NMS 步骤）
    if (step === 4 && currentRound) {
      const keeperDet = allDetections.find((d) => d.id === currentRound.selectedBoxId);
      if (keeperDet) {
        const [x1, y1, x2, y2] = keeperDet.box_xyxy;
        const rx = x1 * sx;
        const ry = y1 * sy;
        const rw = (x2 - x1) * sx;
        const rh = (y2 - y1) * sy;
        const kcx = (x1 + x2) * 0.5 * sx;
        const kcy = (y1 + y2) * 0.5 * sy;
        ctx.save();
        ctx.strokeStyle = '#22C55E';
        ctx.lineWidth = 3.2;
        ctx.strokeRect(rx - 1, ry - 1, rw + 2, rh + 2);
        ctx.fillStyle = '#22C55E';
        ctx.font = 'bold 10px monospace';
        ctx.fillText(`R${currentRound.round} keeper`, rx, Math.max(10, ry - 18));
        for (const cmp of currentRound.comparisons) {
          const cand = allDetections.find((d) => d.id === cmp.candidateId);
          if (!cand) continue;
          const ccx = (cand.box_xyxy[0] + cand.box_xyxy[2]) * 0.5 * sx;
          const ccy = (cand.box_xyxy[1] + cand.box_xyxy[3]) * 0.5 * sy;
          ctx.setLineDash(cmp.suppressed ? [5, 4] : [2, 3]);
          ctx.strokeStyle = cmp.suppressed ? 'rgba(225,29,72,0.9)' : 'rgba(148,163,184,0.8)';
          ctx.lineWidth = cmp.suppressed ? 2 : 1.2;
          ctx.beginPath();
          ctx.moveTo(kcx, kcy);
          ctx.lineTo(ccx, ccy);
          ctx.stroke();
          ctx.setLineDash([]);
          const lbl = `IoU ${cmp.iou.toFixed(2)}${cmp.suppressed ? ' ✗' : ''}`;
          ctx.font = 'bold 9px monospace';
          const lw = ctx.measureText(lbl).width + 6;
          const mx = (kcx + ccx) / 2;
          const my = (kcy + ccy) / 2;
          ctx.fillStyle = 'rgba(15,23,42,0.82)';
          ctx.fillRect(mx - lw / 2, my - 14, lw, 12);
          ctx.fillStyle = cmp.suppressed ? '#FCA5A5' : '#CBD5E1';
          ctx.fillText(lbl, mx - lw / 2 + 3, my - 4);
          if (cmp.suppressed) {
            const [bx1, by1, bx2, by2] = cand.box_xyxy;
            ctx.setLineDash([5, 4]);
            ctx.strokeStyle = 'rgba(225,29,72,0.9)';
            ctx.lineWidth = 1.6;
            ctx.strokeRect(bx1 * sx, by1 * sy, (bx2 - bx1) * sx, (by2 - by1) * sy);
            ctx.setLineDash([]);
          }
        }
        ctx.restore();
      }
    }
  }, [
    imgData,
    asset,
    step,
    gridS,
    showGrid,
    hoverCell,
    nmsResult,
    selectedDetection,
    selectedGeometry,
    selectedIouBreakdown,
    currentRound,
    allDetections,
    sourceWidth,
    sourceHeight,
  ]);

  const handleCanvasHover = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const c = canvasRef.current;
    if (!c) return;
    const rect = c.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / rect.width) * (asset?.imageWidth ?? c.width);
    const py = ((e.clientY - rect.top) / rect.height) * (asset?.imageHeight ?? c.height);

    const wOrig = asset?.imageWidth ?? c.width;
    const hOrig = asset?.imageHeight ?? c.height;
    const gx = Math.max(0, Math.min(gridS - 1, Math.floor((px / wOrig) * gridS)));
    const gy = Math.max(0, Math.min(gridS - 1, Math.floor((py / hOrig) * gridS)));

    // 查询中心落在该网格或覆盖该网格的最高置信目标
    let bestCls = 'background';
    let bestScore = 0.02;
    for (const d of asset?.detections ?? []) {
      const cx = (d.box_xyxy[0] + d.box_xyxy[2]) * 0.5;
      const cy = (d.box_xyxy[1] + d.box_xyxy[3]) * 0.5;
      const dGx = Math.floor((cx / wOrig) * gridS);
      const dGy = Math.floor((cy / hOrig) * gridS);
      if (dGx === gx && dGy === gy && d.score > bestScore) {
        bestScore = d.score;
        bestCls = d.className;
      } else if (
        px >= d.box_xyxy[0] &&
        px <= d.box_xyxy[2] &&
        py >= d.box_xyxy[1] &&
        py <= d.box_xyxy[3] &&
        d.score * 0.6 > bestScore
      ) {
        bestScore = Number((d.score * 0.6).toFixed(3));
        bestCls = `${d.className} (邻近)`;
      }
    }
    setHoverCell({ gx, gy, bestCls, bestScore });
  };

  const handleCanvasSelect = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const c = canvasRef.current;
    if (!c || allDetections.length === 0) return;
    const rect = c.getBoundingClientRect();
    const wOrig = asset?.imageWidth ?? c.width;
    const hOrig = asset?.imageHeight ?? c.height;
    const px = ((e.clientX - rect.left) / rect.width) * wOrig;
    const py = ((e.clientY - rect.top) / rect.height) * hOrig;

    const containing = allDetections
      .filter((d) => px >= d.box_xyxy[0] && px <= d.box_xyxy[2] && py >= d.box_xyxy[1] && py <= d.box_xyxy[3])
      .sort((a, b) => b.score - a.score);
    if (containing[0]) {
      setSelectedBoxId(containing[0].id);
      return;
    }

    let best: YoloDetectionItem | null = null;
    let bestDist = Math.max(36, Math.min(wOrig, hOrig) * 0.08);
    for (const d of allDetections) {
      const cx = (d.box_xyxy[0] + d.box_xyxy[2]) * 0.5;
      const cy = (d.box_xyxy[1] + d.box_xyxy[3]) * 0.5;
      const dist = Math.hypot(cx - px, cy - py);
      if (dist < bestDist) {
        bestDist = dist;
        best = d;
      }
    }
    if (best) setSelectedBoxId(best.id);
  };

  const activeStep = STEPS[step];

  // 输入尺寸与 NMS 判定分别实时代入各自步骤的公式。
  let yoloLive: LiveSubstitutionBlock | undefined;
  if (step === 0) {
    yoloLive = {
      label: 'Darknet-53 三尺度特征图尺寸',
      expression: `S = ${YOLO_INPUT_SIZE} / stride`,
      result: YOLO_SCALES.map(({ stride }) => `${YOLO_INPUT_SIZE} ÷ ${stride} = ${YOLO_INPUT_SIZE / stride}`).join(' · '),
      verdict: `原图 ${sourceWidth}×${sourceHeight} → 等比缩放 ${scaledWidth}×${scaledHeight} → 填充 ${YOLO_INPUT_SIZE}×${YOLO_INPUT_SIZE}`,
    };
  } else if (step === 4 && selectedIouBreakdown) {
    const b = selectedIouBreakdown.breakdown;
    yoloLive = {
      label: `候选 #${selectedDetection?.id} 与 #${selectedIouBreakdown.other.id} 的 IoU 实时代入`,
      expression: `IoU = 交集 / 并集 = ${b.intersection.toFixed(0)} / ${b.union.toFixed(0)}`,
      result: `= ${b.iou.toFixed(3)}  vs  τ_nms = ${iouThresh.toFixed(2)}`,
      verdict: b.iou > iouThresh ? 'IoU > τ → 抑制冗余框' : 'IoU ≤ τ → 两框并存',
      verdictTone: b.iou > iouThresh ? 'danger' : 'success',
    };
  } else if (step === 4 && selectedDetection) {
    const dec = roundDecision.supp.get(selectedDetection.id);
    const kept = roundDecision.keeper.has(selectedDetection.id);
    yoloLive = {
      label: `候选 #${selectedDetection.id} ${selectedDetection.className} NMS 判定`,
      expression: `score=${selectedDetection.score.toFixed(3)} · box=[${selectedDetection.box_xyxy
        .map((v) => v.toFixed(0))
        .join(', ')}]`,
      result: kept
        ? '已作为 keeper 保留'
        : dec
          ? `被 #${dec.by} 抑制 (IoU=${dec.iou.toFixed(3)})`
          : selectedDetection.score < effectiveConfThresh
            ? '低于 T_conf，NMS 前过滤'
            : '待本轮比较',
      verdict: kept ? 'KEPT ✓' : dec ? 'SUPPRESSED ✗' : '未保留',
      verdictTone: kept ? 'success' : dec ? 'danger' : 'neutral',
    };
  }

  return (
    <AlgorithmWorkbench
      resourceNotice={<>{imageNotice}{assetNotice}</>}
      title="单阶段检测解剖：YOLOv3 网格与实时 NMS"
      subtitle="基于上机 5 真实城市交通检测产物 (traffic.jpeg)，悬停网格探查类别响应并实时运行贪心非极大值抑制"
      engine="L1+L3"
      steps={STEPS}
      currentStep={step}
      onStepChange={setStep}
      flowchartSlot={
        <AlgorithmFlowchartPanel
          spec={YOLO3_FLOWCHART}
          currentStep={step}
          onStepChange={setStep}
          liveMetrics={{
            conf: `τ=${effectiveConfThresh.toFixed(2)}`,
            nms: `IoU=${iouThresh.toFixed(2)}`,
            out: asset ? `${nmsResult.kept.length}框` : undefined,
          }}
        />
      }
      speed={speed}
      onSpeedChange={setSpeed}
      enableMacroTour
      onReset={() => {
        setNmsPlaying(false);
        setConfThresh(0.45);
        setIouThresh(0.45);
        setGridS(13);
      }}
      stageSlot={
        <CanvasViewport
          width={imgData.width}
          height={imgData.height}
          darkSlot={darkSlot}
          onDarkSlotChange={setDarkSlot}
          enableAutoCanvasProbe={step !== 0}
          captionLeft={
            step === 0
              ? `等比缩放至 ${scaledWidth}×${scaledHeight}，居中填充至 ${YOLO_INPUT_SIZE}×${YOLO_INPUT_SIZE}`
              : hoverCell
              ? `当前网格 Cell(${hoverCell.gx}, ${hoverCell.gy}) · 主导类别: ${hoverCell.bestCls} · Pr(Obj)·Pr(Cls)=${(
                  hoverCell.bestScore * 100
                ).toFixed(1)}%`
              : '移动鼠标悬停任意特征网格查看预测概率；绿实线=NMS保留框，红虚线=IoU超阈值被抑制框'
          }
          captionRight={step === 0 ? '原始输入图' : `保留 ${nmsResult.kept.length} 框 · 抑制 ${nmsResult.suppressed.length} 框`}
        >
          <canvas
            ref={canvasRef}
            aria-label={activeStep.title}
            onMouseMove={step === 0 ? undefined : handleCanvasHover}
            onClick={step === 0 ? undefined : handleCanvasSelect}
            onMouseLeave={() => setHoverCell(null)}
            className={`max-h-[350px] max-w-full rounded-lg shadow-md ${step > 0 ? 'cursor-crosshair' : ''}`}
          />
        </CanvasViewport>
      }
      controlsSlot={
        <>
          {step === 0 ? (
            <div className="spectral-panel space-y-3 p-3.5 text-xs">
              <div className="font-bold" style={{ color: 'var(--text-primary)' }}>YOLOv3 三尺度特征金字塔</div>
              <div className="grid grid-cols-3 gap-2">
                {YOLO_SCALES.map(({ stride, label, size, color }) => {
                  const cells = YOLO_INPUT_SIZE / stride;
                  const grid = Array.from({ length: cells - 1 }, (_, index) => {
                    const offset = (index + 1) * 100 / cells;
                    return `M${offset} 0v100 M0 ${offset}h100`;
                  }).join(' ');
                  return (
                    <div key={stride} className="min-w-0 space-y-1 rounded-lg px-1.5 py-2 text-center"
                      style={{ background: 'var(--bg-surface-alt)' }}>
                      <div className="flex h-[62px] items-end justify-center">
                        <svg width={size} height={size} viewBox="0 0 100 100" role="img" aria-label={`${cells}×${cells} 特征网格`}>
                          <rect x="1" y="1" width="98" height="98" fill={color} fillOpacity="0.12" stroke={color} strokeWidth="2" />
                          <path d={grid} stroke={color} strokeWidth={cells > 26 ? 0.38 : 0.65} opacity="0.6" />
                        </svg>
                      </div>
                      <div className="mono font-bold" style={{ color }}>{`÷${stride} → ${cells}×${cells}`}</div>
                      <div>{label} · 3 Anchor</div>
                      <div className="mono text-[10px]" style={{ color: 'var(--text-muted)' }}>{(cells * cells * 3).toLocaleString()} 网格候选位</div>
                    </div>
                  );
                })}
              </div>
              <div className="mono rounded-md px-2 py-1.5" style={{ background: 'var(--bg-surface-alt)' }}>
                交通样本原始候选框 · <strong>{allDetections.length}</strong>
              </div>
            </div>
          ) : (
          <div className="spectral-panel space-y-3 p-3.5 text-xs">
            <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
              特征网格尺度与实时 NMS 阈值
            </div>

            <div className="flex items-center justify-between gap-2">
              <span>特征图网格划分 S×S:</span>
              <div className="flex gap-1">
                {([7, 13, 19] as const).map((g) => (
                  <button
                    key={g}
                    type="button"
                    onClick={() => setGridS(g)}
                    className="mono cursor-pointer rounded-full border px-2.5 py-0.5 text-[11px] font-bold"
                    style={
                      gridS === g
                        ? { background: 'var(--accent-primary)', color: '#fff', borderColor: 'transparent' }
                        : { background: '#fff', borderColor: 'var(--border-subtle)' }
                    }
                  >
                    {g}×{g}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="mb-1 flex justify-between">
                <span>置信度过滤阈值 Confidence</span>
                <span className="mono font-bold" style={{ color: 'var(--accent-primary)' }}>
                  {confThresh.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0.15}
                max={0.95}
                step={0.02}
                value={confThresh}
                onChange={(e) => setConfThresh(Number(e.target.value))}
              />
            </div>

            <div>
              <div className="mb-1 flex justify-between">
                <span>NMS IoU 抑制阈值 τ_nms</span>
                <span className="mono font-bold" style={{ color: 'var(--sem-outlier)' }}>
                  {iouThresh.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0.15}
                max={0.85}
                step={0.02}
                value={iouThresh}
                onChange={(e) => setIouThresh(Number(e.target.value))}
              />
            </div>

            <label className="flex cursor-pointer items-center gap-2">
              <input
                type="checkbox"
                checked={showGrid}
                onChange={(e) => setShowGrid(e.target.checked)}
              />
              <span>叠加显示 {gridS}×{gridS} 特征网格线</span>
            </label>
          </div>

          )}
          {/* 一键检测预设 */}
          <ScenarioPresetBar
            presets={[
              {
                id: 'loose',
                label: '宽松阈值 τ=0.75',
                badge: '观察冗余框',
                observation:
                  '已将 NMS IoU 阈值放宽到 0.75：观察到大量同类重叠候选框未被抑制，冗余框堆叠',
                onApply: () => {
                  setStep(4);
                  setIouThresh(0.75);
                },
              },
              {
                id: 'standard',
                label: '标准配置',
                badge: 'Conf.45 · τ.45',
                observation:
                  '已载入标准配置（Conf=0.45，τ=0.45）：置信度过滤与重叠抑制平衡，检测结果最自然',
                onApply: () => {
                  setStep(4);
                  setConfThresh(0.45);
                  setIouThresh(0.45);
                },
              },
              {
                id: 'strict',
                label: '过严阈值 τ=0.20',
                badge: '观察误杀',
                observation:
                  '已将 NMS IoU 阈值收紧到 0.20：观察到轻微重叠的相邻车辆被误判为冗余而被抑制',
                onApply: () => {
                  setStep(4);
                  setIouThresh(0.2);
                },
              },
            ]}
          />

          {/* NMS 逐轮回放（单步内部微观推演，独立于顶部宏观导览） */}
          {step === 4 && nmsTrace.rounds.length > 0 && (
            <div className="spectral-panel p-3 text-xs">
              <SubStepScrubber
                title="贪心 NMS 逐轮回放"
                unitLabel="轮"
                current={safeNmsRound}
                total={nmsTrace.rounds.length}
                onChange={(i) => setNmsRound(i)}
                isPlaying={nmsPlaying}
                onTogglePlay={() => setNmsPlaying((p) => !p)}
                onReset={() => {
                  setNmsPlaying(false);
                  setNmsRound(0);
                }}
                autoPlayIntervalMs={Math.max(260, Math.round(900 / speed))}
                stepSummary={
                  currentRound
                    ? `第 ${currentRound.round}/${nmsTrace.rounds.length} 轮 · keeper #${
                        currentRound.selectedBoxId
                      } (${currentRound.className}, ${currentRound.selectedScore.toFixed(
                        2,
                      )}) · 本轮比较 ${currentRound.comparisons.length} 个同类候选 · 剩余 ${
                        currentRound.remainingIds.length
                      }`
                    : undefined
                }
              />
            </div>
          )}
        </>
      }
      analysisSlot={
        step === 0 ? undefined : (
        <>
          {selectedDetection && selectedGeometry && (
            <div className="spectral-panel space-y-2 p-3.5 text-xs">
                <div className="flex items-center justify-between gap-2">
                  <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                    候选框生命周期 · {selectedDetection.id}
                  </div>
                  <div className="flex gap-1">
                    <button
                      type="button"
                      onClick={() => {
                        const top = [...allDetections].sort((a, b) => b.score - a.score)[0];
                        if (top) setSelectedBoxId(top.id);
                      }}
                      className="mono cursor-pointer rounded-full border px-2 py-0.5 text-[10px] font-bold"
                      style={{ borderColor: 'var(--border-subtle)', color: 'var(--accent-primary)' }}
                    >
                      最高置信
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        const firstSuppressed = nmsResult.suppressed[0];
                        if (firstSuppressed) setSelectedBoxId(firstSuppressed.id);
                      }}
                      className="mono cursor-pointer rounded-full border px-2 py-0.5 text-[10px] font-bold"
                      style={{ borderColor: 'var(--border-subtle)', color: 'var(--sem-outlier)' }}
                    >
                      被抑制例
                    </button>
                  </div>
                </div>

                <div className="grid grid-cols-3 gap-1.5 text-center">
                  <div className="rounded border px-1 py-1" style={{ borderColor: 'var(--border-subtle)' }}>
                    <div className="text-[9px]" style={{ color: 'var(--text-muted)' }}>class</div>
                    <div className="mono font-bold">{selectedDetection.className}</div>
                  </div>
                  <div className="rounded border px-1 py-1" style={{ borderColor: 'var(--border-subtle)' }}>
                    <div className="text-[9px]" style={{ color: 'var(--text-muted)' }}>score</div>
                    <div className="mono font-bold">{selectedDetection.score.toFixed(3)}</div>
                  </div>
                  <div className="rounded border px-1 py-1" style={{ borderColor: 'var(--border-subtle)' }}>
                    <div className="text-[9px]" style={{ color: 'var(--text-muted)' }}>w×h</div>
                    <div className="mono font-bold">{selectedGeometry.width.toFixed(0)}×{selectedGeometry.height.toFixed(0)}</div>
                  </div>
                </div>

                <div className="mono rounded bg-white/70 p-2 leading-relaxed">
                  center=({selectedGeometry.cx.toFixed(1)}, {selectedGeometry.cy.toFixed(1)})
                  <br />
                  cell=({selectedGeometry.gx},{selectedGeometry.gy}) · offset=({selectedGeometry.xOffset.toFixed(2)},{selectedGeometry.yOffset.toFixed(2)})
                </div>

                <div
                  className="rounded-lg p-2 font-semibold"
                  style={{
                    background: selectedDetection.score >= effectiveConfThresh ? 'rgba(5,150,105,0.10)' : 'rgba(225,29,72,0.08)',
                    color: selectedDetection.score >= effectiveConfThresh ? 'var(--sem-inlier)' : 'var(--sem-outlier)',
                  }}
                >
                  score {selectedDetection.score.toFixed(3)} {selectedDetection.score >= effectiveConfThresh ? '≥' : '<'} Tconf {effectiveConfThresh.toFixed(2)} →
                  {selectedDetection.score >= effectiveConfThresh ? ' 进入 NMS' : ' 在NMS前被过滤'}
                </div>

                {selectedTrace?.status === 'kept' && (
                  <div className="rounded-lg p-2 font-semibold" style={{ background: 'rgba(5,150,105,0.10)', color: 'var(--sem-inlier)' }}>
                    NMS：没有同类已保留框与其 IoU 超过 τ={iouThresh.toFixed(2)} → KEPT
                  </div>
                )}
                {selectedTrace?.status === 'suppressed' && (
                  <div className="rounded-lg p-2 font-semibold" style={{ background: 'rgba(225,29,72,0.08)', color: 'var(--sem-outlier)' }}>
                    NMS：被更高分框 {selectedTrace.suppressedById} 抑制，IoU={selectedTrace.iouWithKeeper?.toFixed(3)}
                  </div>
                )}

                {selectedIouBreakdown && (
                  <div className="mono rounded-lg bg-white/70 p-2 leading-relaxed">
                    vs {selectedIouBreakdown.other.id}：
                    <br />
                    IoU = inter / union = {selectedIouBreakdown.breakdown.intersection.toFixed(0)} / {selectedIouBreakdown.breakdown.union.toFixed(0)} = {selectedIouBreakdown.breakdown.iou.toFixed(3)}
                    <br />
                    areaA={selectedIouBreakdown.breakdown.areaA.toFixed(0)} · areaB={selectedIouBreakdown.breakdown.areaB.toFixed(0)}
                  </div>
                )}
            </div>
          )}

          {step === 4 && (
            <AuditFilterPanel
              title="NMS 保留 / 抑制审计（点击高亮画布对应框）"
              items={nmsAuditItems}
              selectedId={selectedBoxId != null ? String(selectedBoxId) : null}
              onSelect={(id) =>
                setSelectedBoxId(
                  id == null ? null : (allDetections.find((d) => String(d.id) === id)?.id ?? id),
                )
              }
              maxHeightClass="max-h-52"
            />
          )}
        </>)
      }
      formulaSlot={
        <FormulaCodeCard
          title={activeStep.formulaTitle ?? activeStep.title}
          description={activeStep.summary}
          formula={activeStep.formulaLatex ?? ''}
          pseudoCode={activeStep.pseudoCode}
          highlightLines={activeStep.highlightLines}
          liveSubstitution={yoloLive}
        />
      }
      insightSlot={
        <div className="spectral-panel space-y-2.5 p-3.5 text-xs leading-relaxed">
          <div className="font-bold" style={{ color: 'var(--text-primary)' }}>
            单阶段检测要点
          </div>
          <div style={{ color: 'var(--text-secondary)' }}>
            YOLO 把检测当作「网格上的回归」：目标中心落在哪个网格，就由该网格负责回归其
            (x, y, w, h) 与置信度。同一目标会被相邻 Anchor 重复命中，因此需要置信度门控 + 同类 NMS 去冗余。
          </div>
          <div style={{ color: 'var(--text-secondary)' }}>
            画布上紫色阴影 = 两框真实交集，靛紫虚线外框 = 并集，二者之比即 IoU；琥珀箭头 = 网格左上角到目标中心的偏移。
          </div>
          <div
            className="mono rounded-md px-2 py-1.5 text-[11px]"
            style={{ background: 'var(--bg-surface-alt)', color: 'var(--text-muted)' }}
          >
            候选 {allDetections.length} · 置信通过 {passCount} · NMS 保留 {nmsResult.kept.length} · 抑制 {nmsResult.suppressed.length}
          </div>
        </div>
      }
      stageFooterSlot={
        <ProcessFlowStrip
          title="YOLO 检测分镜胶片带：图像 → 网格 → 候选框 → 阈值筛选 → NMS"
          compact
          nodes={yoloFlowNodes}
          currentStep={step}
          onStepSelect={setStep}
        />
      }
    />
  );
};

export default YoloLab;
