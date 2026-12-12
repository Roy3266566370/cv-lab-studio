import { useLabImage, useLabResource } from '../../components/workbench/useLabResource';
import React, { useEffect, useMemo, useRef, useState } from 'react';
import { AlgorithmWorkbench } from '../../components/workbench/AlgorithmWorkbench';
import { AlgorithmFlowchartPanel } from '../../components/workbench/AlgorithmFlowchartPanel';
import { FASTER_RCNN_FLOWCHART, RCNN_FLOWCHART } from './flowcharts';
import { CanvasViewport } from '../../components/workbench/CanvasViewport';
import { FormulaCodeCard, type LiveSubstitutionBlock } from '../../components/workbench/FormulaCodeCard';
import { ProcessFlowStrip } from '../../components/workbench/ProcessFlowStrip';
import { ScenarioPresetBar } from '../../components/workbench/ScenarioPresetBar';
import {
  createSyntheticCalibrationImageData,
  loadJsonAsset,
} from '../../core/assetLoader';
import type { AlgorithmLabProps, NormalizedDetection, PipelineStep } from '../../core/types';

interface RcnnScene {
  id: string;
  imageUrl: string;
  imageWidth: number;
  imageHeight: number;
  detections: NormalizedDetection[];
}

interface RcnnAssetFile {
  model: string;
  scenes: RcnnScene[];
}

const INSTANCE_PALETTE = [
  '#7C3AED',
  '#06B6D4',
  '#059669',
  '#EC4899',
  '#D97706',
  '#4F46E5',
];

const ANCHOR_SCALES = [0.7, 1.0, 1.4];
const ANCHOR_RATIOS: Array<[number, string]> = [
  [0.5, '1:2'],
  [1.0, '1:1'],
  [2.0, '2:1'],
];
const ANCHOR_BASE = 100;
const ANCHOR_COLORS = ['#7C3AED', '#06B6D4', '#059669', '#EC4899', '#D97706', '#4F46E5'];

const STEPS: PipelineStep[] = [
  {
    id: 'fpn-backbone',
    title: 'Backbone + FPN 金字塔',
    summary: '自底向上提取多层语义特征，再自顶向下横向融合构建 P2–P6 多尺度特征金字塔',
    formulaTitle: 'FPN 自顶向下横向连接',
    formulaLatex: 'P_l = Conv3×3( Conv1×1(C_l) + Upsample_{2×}(P_{l+1}) )',
  },
  {
    id: 'anchors-gen',
    title: '多比例 Anchor 生成',
    summary: '在每个特征图网格中心铺设 3 种长宽比 (1:2, 1:1, 2:1) × 多尺度的先验锚框',
    formulaTitle: 'Anchor 参数化边框回归偏移量',
    formulaLatex: 't_x = (x - x_a)/w_a ,  t_y = (y - y_a)/h_a ,  t_w = log(w/w_a) ,  t_h = log(h/h_a)',
  },
  {
    id: 'rpn-proposals',
    title: 'RPN Proposal 前景筛选',
    summary: '区域建议网络二分类判断前景/背景并做粗略边框修正，选出高分候选区域送入第二阶段',
    formulaTitle: 'RPN 多任务损失函数',
    formulaLatex: 'L({p_i}, {t_i}) = (1/N_cls) Σ L_cls(p_i, p_i*) + λ(1/N_reg) Σ p_i* L_smoothL1(t_i, t_i*)',
  },
  {
    id: 'roi-refine',
    title: 'RoI Align 精分类与回归',
    summary: '消除 RoI Pooling 两次取整量化误差，双线性插值对齐特征后精确识别具体类别与边界框',
    formulaTitle: 'RoI Align 双线性亚像素特征采样',
    formulaLatex: 'f_bin = Pool( { Bilinear(F, x_sample, y_sample) } )  (无取整偏移)',
  },
  {
    id: 'mask-head',
    title: 'Mask R-CNN 实例掩码叠加',
    summary: '并行引出全卷积 Mask 分支，为每个检出实例预测独立二值分割掩码（点击画布目标高亮查看）',
    formulaTitle: '两阶段检测 + 解耦逐类二值掩码分支',
    formulaLatex: 'L_total = L_cls + L_box + L_mask   (Sigmoid per-class binary cross-entropy)',
  },
];

const FASTER_STEPS = STEPS.slice(0, 4);
const MASK_FOCUS_FLOWCHART = {
  ...RCNN_FLOWCHART,
  title: 'Mask R-CNN · 实例分割流程图与关键代码',
  subtitle: '由 FPN 和 RPN 产生候选，RoI Align 对齐后并行输出类别、精修框与逐实例掩码。',
};

export const RcnnLab: React.FC<AlgorithmLabProps> = ({ initialView, focusMode }) => {
  const isFasterFocus = focusMode === 'faster';
  const isMaskFocus = focusMode === 'mask';
  const lockedFamily = isFasterFocus ? 'faster' : isMaskFocus ? 'mask' : null;
  const [selectedFamily, setFamily] = useState<'mask' | 'faster'>(initialView === 'faster' ? 'faster' : 'mask');
  const family = lockedFamily ?? selectedFamily;
  const [step, setStep] = useState(family === 'faster' ? 3 : 4);
  const [fasterData, setFasterData] = useState<RcnnAssetFile | null>(null);
  const [maskData, setMaskData] = useState<RcnnAssetFile | null>(null);
  const [sceneIdx, setSceneIdx] = useState(0);
  const [imgData, setImgData] = useState<ImageData>(() =>
    createSyntheticCalibrationImageData(580, 400),
  );

  const [scoreThresh, setScoreThresh] = useState(0.65);
  const [showBoxes, setShowBoxes] = useState(true);
  const [showMasks, setShowMasks] = useState(true);
  const [selectedId, setSelectedId] = useState<string | number | null>(null);
  const [darkSlot, setDarkSlot] = useState(true);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const assetNotice = useLabResource('R-CNN 检测数据', () => Promise.all([
    loadJsonAsset<RcnnAssetFile>('data/m4-detection/faster_rcnn.json'),
    loadJsonAsset<RcnnAssetFile>('data/m4-detection/mask_rcnn.json'),
  ]), ([fr, mr]) => {
    setFasterData(fr);
    setMaskData(mr);
  }, []);

  const activeScenes = family === 'mask' ? (maskData?.scenes ?? []) : (fasterData?.scenes ?? []);
  const currentScene = activeScenes[Math.min(sceneIdx, Math.max(0, activeScenes.length - 1))];

  const imageNotice = useLabImage(currentScene?.imageUrl, 680, (img) => {
    setImgData(img);
    setSelectedId(currentScene?.detections[0]?.id ?? null);
  });

  const filteredDetections = useMemo(() => {
    return (currentScene?.detections ?? []).filter((d) => d.score >= scoreThresh);
  }, [currentScene, scoreThresh]);

  const selectedDet = useMemo(
    () => filteredDetections.find((d) => d.id === selectedId) ?? filteredDetections[0] ?? null,
    [filteredDetections, selectedId],
  );

  // ===== Phase 4.3：Anchor 铺格 / RPN 回归 / RoI Align 采样 数学 =====
  const rcnnMath = useMemo(() => {
    const target = selectedDet ?? filteredDetections[0] ?? null;
    if (!target) return null;
    const [bx1, by1, bx2, by2] = target.box_xyxy;
    const cx = (bx1 + bx2) / 2;
    const cy = (by1 + by2) / 2;
    const gw = Math.max(1, bx2 - bx1);
    const gh = Math.max(1, by2 - by1);
    const aspect = gw / gh;

    // 3 尺度 × 3 比例 = 9 anchors（以目标中心为网格点）
    const anchors = ANCHOR_SCALES.flatMap((sc) =>
      ANCHOR_RATIOS.map(([ratio, name]) => {
        const w = ANCHOR_BASE * Math.sqrt(ratio) * sc;
        const h = (ANCHOR_BASE / Math.sqrt(ratio)) * sc;
        return { w, h, ratioName: name, scale: sc, ratio, err: Math.abs(w / h - aspect) / aspect };
      }),
    );
    let bestIdx = 0;
    anchors.forEach((a, i) => {
      if (a.err < anchors[bestIdx].err) bestIdx = i;
    });

    // 代表 anchor：1:1 中尺度，中心有网格量化偏移 (+14,−9) → 演示 Δx/Δy
    const a = { cx: cx + 14, cy: cy - 9, w: ANCHOR_BASE, h: ANCHOR_BASE };
    const reg = {
      tx: (cx - a.cx) / a.w,
      ty: (cy - a.cy) / a.h,
      tw: Math.log(gw / a.w),
      th: Math.log(gh / a.h),
    };

    // RoI Align：3×3 bin，每 bin 采样点为精确浮格心；RoI Pooling 取整 → 量化误差
    const bins = 3;
    const cw = gw / bins;
    const ch = gh / bins;
    const samples: Array<{ ax: number; ay: number; px: number; py: number }> = [];
    for (let r = 0; r < bins; r++) {
      for (let c = 0; c < bins; c++) {
        const ax = bx1 + (c + 0.5) * cw;
        const ay = by1 + (r + 0.5) * ch;
        samples.push({ ax, ay, px: Math.round(ax), py: Math.round(ay) });
      }
    }
    const maxQuantErr = Math.max(
      0,
      ...samples.map((s) => Math.hypot(s.ax - s.px, s.ay - s.py)),
    );

    return { target, cx, cy, gw, gh, aspect, anchors, bestIdx, anchor: a, reg, samples, maxQuantErr };
  }, [selectedDet, filteredDetections]);

  const rcnnLive: LiveSubstitutionBlock[] = useMemo(() => {
    if (!rcnnMath) return [];
    const m = rcnnMath;
    if (step === 1) {
      const b = m.anchors[m.bestIdx];
      return [
        {
          label: `${m.target.className} 中心铺 9 个 Anchor（3 尺度×3 比例）`,
          expression: `w=√r·s·100, h=100/√r·s → 最优比例 ${b.ratioName} @s=${b.scale}`,
          result: `候选 ${ANCHOR_BASE}×${ANCHOR_BASE} → GT ${Math.round(m.gw)}×${Math.round(m.gh)}`,
          verdict: `目标长宽比 ${m.aspect.toFixed(2)} 匹配 anchor ${b.w.toFixed(0)}×${b.h.toFixed(0)}`,
          verdictTone: 'success',
        },
      ];
    }
    if (step === 2) {
      const r = m.reg;
      return [
        {
          label: 'RPN 边框回归：Anchor → Proposal（Δ 平移/缩放）',
          expression: `tx=(${m.cx.toFixed(0)}−${m.anchor.cx.toFixed(0)})/${m.anchor.w} · tw=ln(${Math.round(m.gw)}/${m.anchor.w})`,
          result: `t=(${r.tx.toFixed(2)}, ${r.ty.toFixed(2)}, ${r.tw.toFixed(2)}, ${r.th.toFixed(2)})`,
          verdict: `anchor 网格偏移致 tx=${r.tx.toFixed(2)} → 回归修正对齐 GT`,
          verdictTone: Math.abs(r.tx) + Math.abs(r.ty) > 0.05 ? 'danger' : 'neutral',
        },
      ];
    }
    if (step === 3) {
      const s = m.samples[4];
      return [
        {
          label: 'RoI Align vs RoI Pooling（3×3 bin 采样）',
          expression: `Align 采样 (${s.ax.toFixed(1)}, ${s.ay.toFixed(1)}) → Pooling 取整 (${s.px}, ${s.py})`,
          result: `量化偏移 ‖Δ‖=${Math.hypot(s.ax - s.px, s.ay - s.py).toFixed(2)} px`,
          verdict: `最大取整误差 ${m.maxQuantErr.toFixed(2)} px → Align 双线性免除该误差`,
          verdictTone: 'danger',
        },
      ];
    }
    if (step === 4) {
      return [
        {
          label: `Mask 分支 · 实例 ${m.target.className}`,
          expression: `L = L_cls + L_box + ${family === 'mask' ? 'L_mask (逐类 sigmoid)' : '（Faster 无 mask 头）'}`,
          result: family === 'mask'
            ? `检出 ${filteredDetections.length} 实例 · 掩码像素 ${m.target.maskPixels ?? '—'}`
            : `检出 ${filteredDetections.length} 实例（仅框）`,
          verdict: family === 'mask' ? '两阶段检测 + 解耦分割头并行输出' : '两阶段检测输出类别+精修框',
          verdictTone: 'success',
        },
      ];
    }
    return [
      {
        label: 'FPN 自顶向下横向融合',
        expression: 'P_l = Conv( Conv1×1(C_l) + Upsample(P_{l+1}) )',
        result: 'P2–P6 多尺度特征，stride 4/8/16/32/64',
        verdict: '小目标用高分辨率 P2/P3，大目标用 P5',
        verdictTone: 'neutral',
      },
    ];
  }, [rcnnMath, step, family, filteredDetections]);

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

    const sx = w / Math.max(1, currentScene?.imageWidth ?? w);
    const sy = h / Math.max(1, currentScene?.imageHeight ?? h);

    if (step === 0) {
      // FPN 特征金字塔尺度感受野示意网格
      ctx.strokeStyle = 'rgba(99, 102, 241, 0.45)';
      ctx.lineWidth = 1;
      for (let x = 0; x < w; x += 32) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, h);
        ctx.stroke();
      }
      for (let y = 0; y < h; y += 32) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(w, y);
        ctx.stroke();
      }
      return;
    }

    if (step === 1) {
      // 在代表目标中心铺 3 尺度 × 3 比例 = 9 个先验 Anchor，高亮最优比例
      const cx = rcnnMath ? rcnnMath.cx * sx : w / 2;
      const cy = rcnnMath ? rcnnMath.cy * sy : h / 2;
      ctx.lineWidth = 1.4;
      ctx.setLineDash([5, 4]);
      rcnnMath?.anchors.forEach((a, i) => {
        const aw = a.w * sx;
        const ah = a.h * sy;
        ctx.strokeStyle = i === rcnnMath.bestIdx ? '#10B981' : ANCHOR_COLORS[i % ANCHOR_COLORS.length];
        ctx.lineWidth = i === rcnnMath.bestIdx ? 2.6 : 1.2;
        ctx.strokeRect(cx - aw / 2, cy - ah / 2, aw, ah);
      });
      ctx.setLineDash([]);
      ctx.fillStyle = '#FFFFFF';
      ctx.beginPath();
      ctx.arc(cx, cy, 4, 0, Math.PI * 2);
      ctx.fill();
      if (rcnnMath) {
        ctx.font = 'bold 10px monospace';
        ctx.fillStyle = '#10B981';
        ctx.fillText('最优 anchor', cx + 6, cy - 6);
      }
      return;
    }

    if (step === 2) {
      // RPN 前景 Proposal 粗候选框（带微扰偏移示意二阶段回归前状态）
      ctx.strokeStyle = 'rgba(245, 158, 11, 0.78)';
      ctx.lineWidth = 1.4;
      ctx.setLineDash([4, 3]);
      for (const d of currentScene?.detections ?? []) {
        const [x1, y1, x2, y2] = d.box_xyxy;
        ctx.strokeRect(x1 * sx - 5, y1 * sy - 4, (x2 - x1) * sx + 8, (y2 - y1) * sy + 6);
      }
      ctx.setLineDash([]);

      // Phase 4.3：anchor(琥珀虚线) → GT(绿实线) 的回归修正箭头与尺寸差
      if (rcnnMath) {
        const m = rcnnMath;
        const [bx1, by1, bx2, by2] = m.target.box_xyxy;
        // anchor 框
        ctx.strokeStyle = '#D97706';
        ctx.lineWidth = 1.8;
        ctx.setLineDash([6, 4]);
        ctx.strokeRect(
          (m.anchor.cx - m.anchor.w / 2) * sx,
          (m.anchor.cy - m.anchor.h / 2) * sy,
          m.anchor.w * sx,
          m.anchor.h * sy,
        );
        ctx.setLineDash([]);
        // GT 框
        ctx.strokeStyle = '#10B981';
        ctx.lineWidth = 2.4;
        ctx.strokeRect(bx1 * sx, by1 * sy, (bx2 - bx1) * sx, (by2 - by1) * sy);
        // 中心回归箭头 anchor中心 → GT中心
        const axx = m.anchor.cx * sx;
        const ayy = m.anchor.cy * sy;
        const gxx = m.cx * sx;
        const gyy = m.cy * sy;
        ctx.strokeStyle = '#EF4444';
        ctx.fillStyle = '#EF4444';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(axx, ayy);
        ctx.lineTo(gxx, gyy);
        ctx.stroke();
        const ang = Math.atan2(gyy - ayy, gxx - axx);
        ctx.beginPath();
        ctx.moveTo(gxx, gyy);
        ctx.lineTo(gxx - 9 * Math.cos(ang - 0.4), gyy - 9 * Math.sin(ang - 0.4));
        ctx.lineTo(gxx - 9 * Math.cos(ang + 0.4), gyy - 9 * Math.sin(ang + 0.4));
        ctx.closePath();
        ctx.fill();
        ctx.font = 'bold 10px monospace';
        ctx.fillStyle = '#D97706';
        ctx.fillText('anchor', axx + 4, ayy + 12);
        ctx.fillStyle = '#10B981';
        ctx.fillText(`Δ=(${m.reg.tx.toFixed(2)},${m.reg.ty.toFixed(2)},${m.reg.tw.toFixed(2)},${m.reg.th.toFixed(2)})`, bx1 * sx, Math.max(12, by1 * sy - 5));
      }
      return;
    }

    if (step === 3) {
      // Phase 4.3：RoI Align 精确浮点采样(绿) vs RoI Pooling 取整(红) 量化误差
      filteredDetections.forEach((d, idx) => {
        const [x1, y1, x2, y2] = d.box_xyxy;
        const col = INSTANCE_PALETTE[idx % INSTANCE_PALETTE.length];
        const isSel = selectedDet?.id === d.id;
        ctx.strokeStyle = isSel ? '#10B981' : col;
        ctx.lineWidth = isSel ? 2.4 : 1.4;
        ctx.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);
      });
      if (rcnnMath) {
        const m = rcnnMath;
        const [bx1, by1] = m.target.box_xyxy;
        const cw = (m.gw / 3) * sx;
        const ch = (m.gh / 3) * sy;
        // 3×3 bin 网格线
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.7)';
        ctx.lineWidth = 1;
        for (let i = 1; i < 3; i++) {
          ctx.beginPath();
          ctx.moveTo((bx1 + (m.gw / 3) * i) * sx, by1 * sy);
          ctx.lineTo((bx1 + (m.gw / 3) * i) * sx, (by1 + m.gh) * sy);
          ctx.moveTo(bx1 * sx, (by1 + (m.gh / 3) * i) * sy);
          ctx.lineTo((bx1 + m.gw) * sx, (by1 + (m.gh / 3) * i) * sy);
          ctx.stroke();
        }
        m.samples.forEach((s) => {
          // Pooling 取整点（红，带量化位移连线）
          ctx.strokeStyle = 'rgba(225, 29, 72, 0.55)';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(s.ax * sx, s.ay * sy);
          ctx.lineTo(s.px * sx, s.py * sy);
          ctx.stroke();
          ctx.fillStyle = '#E11D48';
          ctx.beginPath();
          ctx.arc(s.px * sx, s.py * sy, 2, 0, Math.PI * 2);
          ctx.fill();
          // Align 精确采样点（绿，四角双线性示意）
          ctx.fillStyle = '#059669';
          ctx.beginPath();
          ctx.arc(s.ax * sx, s.ay * sy, 3, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = 'rgba(5, 150, 105, 0.5)';
          ctx.strokeRect(s.ax * sx - cw * 0.25, s.ay * sy - ch * 0.25, cw * 0.5, ch * 0.5);
        });
      }
      return;
    }

    // Step 3 & Step 4: RoI 精修框与 Mask R-CNN 实例分割软掩码层
    filteredDetections.forEach((d, idx) => {
      const [x1, y1, x2, y2] = d.box_xyxy;
      const rx = x1 * sx;
      const ry = y1 * sy;
      const rw = (x2 - x1) * sx;
      const rh = (y2 - y1) * sy;
      const col = INSTANCE_PALETTE[idx % INSTANCE_PALETTE.length];
      const isSel = selectedDet?.id === d.id;

      // 实例掩码轮廓柔和渲染（针对 Mask R-CNN 且开启掩码开关时）
      if (step === 4 && family === 'mask' && showMasks) {
        ctx.save();
        ctx.fillStyle = col + (isSel ? '66' : '3D');
        ctx.beginPath();
        ctx.ellipse(rx + rw / 2, ry + rh / 2, rw * 0.46, rh * 0.46, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }

      if (showBoxes) {
        ctx.strokeStyle = isSel ? '#10B981' : col;
        ctx.lineWidth = isSel ? 3 : 1.8;
        ctx.strokeRect(rx, ry, rw, rh);

        const label = `${d.className} ${(d.score * 100).toFixed(0)}%`;
        ctx.font = 'bold 10px monospace';
        const tw = ctx.measureText(label).width + 8;
        ctx.fillStyle = isSel ? '#059669' : col;
        ctx.fillRect(rx, Math.max(0, ry - 15), tw, 15);
        ctx.fillStyle = '#FFFFFF';
        ctx.fillText(label, rx + 4, Math.max(11, ry - 4));
      }
    });
  }, [
    imgData,
    currentScene,
    step,
    family,
    filteredDetections,
    selectedDet,
    rcnnMath,
    showBoxes,
    showMasks,
  ]);

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const c = canvasRef.current;
    if (!c || !currentScene) return;
    const rect = c.getBoundingClientRect();
    const ox = ((e.clientX - rect.left) / rect.width) * currentScene.imageWidth;
    const oy = ((e.clientY - rect.top) / rect.height) * currentScene.imageHeight;

    // 优先选中包含点击点且面积最小的紧凑目标框
    let best: NormalizedDetection | null = null;
    let bestArea = Infinity;
    for (const d of filteredDetections) {
      const [x1, y1, x2, y2] = d.box_xyxy;
      if (ox >= x1 && ox <= x2 && oy >= y1 && oy <= y2) {
        const area = (x2 - x1) * (y2 - y1);
        if (area < bestArea) {
          bestArea = area;
          best = d;
        }
      }
    }
    if (best) setSelectedId(best.id);
  };

  const activeStep = STEPS[step];
  const visibleSteps = isFasterFocus ? FASTER_STEPS : STEPS;

  return (
    <AlgorithmWorkbench
      resourceNotice={<>{assetNotice}{imageNotice}</>}
      title={isFasterFocus ? 'Faster R-CNN 两阶段目标检测' : isMaskFocus ? 'Mask R-CNN 实例分割与像素掩码' : '两阶段检测与实例分割：Faster R-CNN / Mask R-CNN'}
      subtitle={isFasterFocus
        ? '从 FPN 特征与 RPN 候选框，逐步追踪 RoI 特征对齐、类别分类与边框精修。'
        : isMaskFocus
          ? '观察 RoI Align 如何保留空间对齐，以及并行掩码头如何为各个实例预测像素区域。'
          : '解剖 FPN + RPN + RoI Align 两阶段精修流水线；Mask R-CNN 原始 box_yxyx 已严格归一化对齐为 box_xyxy'}
      engine="L3+L1"
      steps={visibleSteps}
      currentStep={step}
      onStepChange={setStep}
      flowchartSlot={
        <AlgorithmFlowchartPanel
          spec={isFasterFocus ? FASTER_RCNN_FLOWCHART : isMaskFocus ? MASK_FOCUS_FLOWCHART : RCNN_FLOWCHART}
          currentStep={step}
          onStepChange={setStep}
          liveMetrics={{
            anc: rcnnMath ? `${rcnnMath.anchors.length}锚框` : undefined,
            prop: rcnnMath ? '示意候选' : undefined,
            mask: family === 'mask' ? '启用' : '关闭',
            out: currentScene ? `${filteredDetections.length}框` : undefined,
          }}
        />
      }
      enableMacroTour
      onReset={() => {
        setScoreThresh(0.65);
        setShowBoxes(true);
        setShowMasks(true);
      }}
      toolbarExtra={
        <div className="flex flex-wrap items-center gap-2">
          {!lockedFamily && <div
            className="flex rounded-full border p-0.5 text-xs font-semibold"
            style={{ background: 'var(--bg-surface-alt)', borderColor: 'var(--border-subtle)' }}
          >
            <button
              type="button"
              aria-pressed={family === 'mask'}
              onClick={() => {
                setFamily('mask');
                setSceneIdx(0);
                setStep(4);
              }}
              className="cursor-pointer rounded-full px-3 py-1"
              style={
                family === 'mask'
                  ? { background: 'var(--accent-primary)', color: '#fff' }
                  : { color: 'var(--text-secondary)' }
              }
            >
              Mask R-CNN 实例分割
            </button>
            <button
              type="button"
              aria-pressed={family === 'faster'}
              onClick={() => {
                setFamily('faster');
                setSceneIdx(0);
                setStep(3);
              }}
              className="cursor-pointer rounded-full px-3 py-1"
              style={
                family === 'faster'
                  ? { background: 'var(--accent-primary)', color: '#fff' }
                  : { color: 'var(--text-secondary)' }
              }
            >
              Faster R-CNN 两阶段检测
            </button>
          </div>}

          {activeScenes.map((sc, idx) => (
            <button
              key={sc.id}
              type="button"
              onClick={() => setSceneIdx(idx)}
              className="mono cursor-pointer rounded-full border px-2.5 py-1 text-[11px] font-semibold"
              style={
                sceneIdx === idx
                  ? {
                      borderColor: 'var(--accent-primary)',
                      background: 'var(--accent-primary-soft)',
                      color: 'var(--accent-primary)',
                    }
                  : { background: 'var(--bg-surface)', borderColor: 'var(--border-subtle)' }
              }
            >
              样图 #{idx + 1}
            </button>
          ))}
        </div>
      }
      stageSlot={
        <CanvasViewport
          width={imgData.width}
          height={imgData.height}
          darkSlot={darkSlot}
          onDarkSlotChange={setDarkSlot}
          captionLeft={isFasterFocus
            ? '点击画布中的检测框，查看归一化坐标 box_xyxy、类别与置信度。'
            : '点击画布中任意检出目标框，可在右侧检视其归一化坐标 box_xyxy、置信度与实例掩码像素面积'}
          captionRight={`${family === 'mask' ? 'Mask R-CNN' : 'Faster R-CNN'} · 检出 ${filteredDetections.length} 个实例`}
        >
          <canvas
            ref={canvasRef}
            onClick={handleCanvasClick}
            className="max-h-[350px] max-w-full cursor-pointer rounded-lg shadow-md"
          />
        </CanvasViewport>
      }
      controlsSlot={
        <>
          <div className="spectral-panel space-y-3 p-3.5 text-xs">
            <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
              RoI 精分类阈值与图层开关
            </div>

            <div>
              <div className="mb-1 flex justify-between">
                <span>RoI 分类置信度阈值</span>
                <span className="mono font-bold" style={{ color: 'var(--accent-primary)' }}>
                  {scoreThresh.toFixed(2)}（显示 {filteredDetections.length} 个目标）
                </span>
              </div>
              <input
                type="range"
                min={0.3}
                max={0.98}
                step={0.02}
                value={scoreThresh}
                onChange={(e) => setScoreThresh(Number(e.target.value))}
              />
            </div>

            <div className="flex flex-wrap gap-4 pt-0.5">
              <label className="flex cursor-pointer items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={showBoxes}
                  onChange={(e) => setShowBoxes(e.target.checked)}
                />
                <span>边界框与类别层</span>
              </label>
              {family === 'mask' && (
                <label className="flex cursor-pointer items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={showMasks}
                    onChange={(e) => setShowMasks(e.target.checked)}
                  />
                  <span>实例分割掩码层</span>
                </label>
              )}
            </div>

            {selectedDet && (
              <div className="mono space-y-1 rounded-xl border bg-white p-2.5 text-[11px]" style={{ borderColor: 'var(--border-subtle)' }}>
                <div className="flex justify-between font-bold">
                  <span style={{ color: 'var(--accent-primary)' }}>
                    当前选中实例: {selectedDet.className}
                  </span>
                  <span style={{ color: 'var(--sem-inlier)' }}>
                    {(selectedDet.score * 100).toFixed(2)}%
                  </span>
                </div>
                <div>
                  box_xyxy: [{selectedDet.box_xyxy.map((v) => Math.round(v)).join(', ')}]
                </div>
                <div>
                  框面积:{' '}
                  {Math.round(
                    (selectedDet.box_xyxy[2] - selectedDet.box_xyxy[0]) *
                      (selectedDet.box_xyxy[3] - selectedDet.box_xyxy[1]),
                  )}{' '}
                  px²
                  {!isFasterFocus && selectedDet.maskPixels ? ` · 实测掩码像素: ${selectedDet.maskPixels} px` : ''}
                </div>
              </div>
            )}
          </div>

          <ScenarioPresetBar
            presets={[
              {
                id: 'rpn-reg',
                label: 'RPN 回归修正',
                badge: 'Δ对齐',
                observation: '在 RPN 前景筛选中，琥珀色虚线框经平移缩放后对齐绿色目标框，红色箭头展示回归偏移。',
                onApply: () => setStep(2),
              },
              {
                id: 'roi-align',
                label: 'RoI Align vs Pooling',
                badge: '量化误差',
                observation: '对照绿色的 RoI Align 浮点采样点与红色的 RoI Pooling 取整点，红线表示两者的亚像素偏移。',
                onApply: () => {
                  if (!lockedFamily) setFamily('mask');
                  setStep(3);
                },
              },
              ...(!isFasterFocus ? [{
                id: 'mask-head',
                label: 'Mask 实例掩码',
                badge: '双头',
                observation: '已切至 Mask 分支末步：每个检出实例叠加独立二值掩码，点击画布目标可查看其掩码像素面积',
                onApply: () => {
                  if (!lockedFamily) setFamily('mask');
                  setStep(4);
                },
              }] : []),
            ]}
          />
        </>
      }
      formulaSlot={
        <FormulaCodeCard
          title={activeStep.formulaTitle ?? activeStep.title}
          description={activeStep.summary}
          formula={activeStep.formulaLatex ?? ''}
          liveSubstitution={rcnnLive}
        />
      }
      insightSlot={
        <div className="spectral-panel space-y-2.5 p-3.5 text-xs leading-relaxed">
          <div className="font-bold" style={{ color: 'var(--text-primary)' }}>
            {isMaskFocus ? 'Mask R-CNN 观察要点' : '两阶段检测观察要点'}
          </div>
          <div style={{ color: 'var(--text-secondary)' }}>
            RPN 先在密集 Anchor 上做前景/背景二分类与粗回归，只保留高分候选送入第二阶段，
            把「检测」拆成先粗后精两级，兼顾召回与算力。
          </div>
          <div style={{ color: 'var(--text-secondary)' }}>
            {isFasterFocus
              ? 'RoI Align 用双线性采样保留浮点坐标。对齐后的区域特征同时送入分类头与回归头，得到类别与精修检测框。'
              : 'RoI Pooling 对边界两次取整会引入量化误差，对 3×3 甚至 7×7 小特征图尤其敏感；RoI Align 改用浮点双线性采样消除该偏移，是实例分割精度的关键改进。'}
          </div>
          <div
            className="mono rounded-md px-2 py-1.5 text-[11px]"
            style={{ background: 'var(--bg-surface-alt)', color: 'var(--text-muted)' }}
          >
            {rcnnMath
              ? `最优 anchor ${rcnnMath.anchors[rcnnMath.bestIdx].ratioName} · 取整误差≤${rcnnMath.maxQuantErr.toFixed(2)}px · 检出 ${filteredDetections.length}`
              : '等待样图与数据加载'}
          </div>
        </div>
      }
      stageFooterSlot={
        <ProcessFlowStrip
          title={isFasterFocus ? 'Faster R-CNN 两阶段检测流程' : isMaskFocus ? 'Mask R-CNN 实例分割流程' : '两阶段检测流水线：FPN → RPN → RoI Align → 双头输出'}
          compact
          currentStep={step}
          onStepSelect={setStep}
          nodes={[
            { id: 'backbone', title: 'Backbone + FPN', inputLabel: '原图 RGB', outputLabel: 'P2–P6 多尺度金字塔', shapeBadge: 'stride 4–64' },
            {
              id: 'anchor',
              title: 'Anchor 铺格',
              inputLabel: '每网格点',
              outputLabel: rcnnMath ? `9 anchor · 最优 ${rcnnMath.anchors[rcnnMath.bestIdx].ratioName}@s=${rcnnMath.anchors[rcnnMath.bestIdx].scale}` : '3尺度×3比例',
              shapeBadge: '3×3=9',
            },
            {
              id: 'rpn',
              title: 'RPN 前景筛选',
              inputLabel: '二分类 + 粗回归',
              outputLabel: rcnnMath ? `proposal t=(${rcnnMath.reg.tx.toFixed(2)},${rcnnMath.reg.ty.toFixed(2)},${rcnnMath.reg.tw.toFixed(2)},${rcnnMath.reg.th.toFixed(2)})` : '高分候选区域',
              shapeBadge: 'Δ回归',
            },
            {
              id: 'roi',
              title: isFasterFocus ? 'RoI Align 与 cls + box' : 'RoI Align',
              inputLabel: '浮点双线性采样',
              outputLabel: isFasterFocus
                ? `类别 + ${filteredDetections.length} 个精修框`
                : rcnnMath ? `取整误差≤${rcnnMath.maxQuantErr.toFixed(2)}px → Align 免除` : '消除两次量化',
              shapeBadge: '3×3 bin',
              retentionPercent: rcnnMath ? Math.round((1 - rcnnMath.maxQuantErr / 2) * 100) : undefined,
            },
            {
              id: 'heads',
              title: family === 'mask' ? '检测头 + Mask 头' : 'cls + box 双头',
              inputLabel: '精修特征',
              outputLabel: `检出 ${filteredDetections.length} 实例${family === 'mask' ? ' + 逐类掩码' : ''}`,
              shapeBadge: family === 'mask' ? '3 任务' : '2 任务',
            },
          ].slice(0, visibleSteps.length)}
        />
      }
    />
  );
};

export default RcnnLab;
