import { useLabImage, useLabJson } from '../../components/workbench/useLabResource';
import React, { useEffect, useMemo, useRef, useState } from 'react';
import { AlgorithmWorkbench } from '../../components/workbench/AlgorithmWorkbench';
import { AlgorithmFlowchartPanel } from '../../components/workbench/AlgorithmFlowchartPanel';
import { AuditFilterPanel, type AuditFilterItem } from '../../components/workbench/AuditFilterPanel';
import { CanvasViewport } from '../../components/workbench/CanvasViewport';
import { FormulaCodeCard, type LiveSubstitutionBlock } from '../../components/workbench/FormulaCodeCard';
import { ProcessFlowStrip } from '../../components/workbench/ProcessFlowStrip';
import { SamplePicker } from '../../components/workbench/SamplePicker';
import { ScenarioPresetBar } from '../../components/workbench/ScenarioPresetBar';
import { imageDataToThumbDataUrl } from '../../core/thumbUtils';
import type { PipelineStep, SampleImageItem } from '../../core/types';
import { POSE_FLOWCHART } from './flowcharts';
import {
  computePersonFootFocus,
  keypointsCenter,
  matchOpenPosePerson,
} from './poseCompareUtils';

type Keypoint = [number, number, number];

interface PosePerson17 {
  bbox: [number, number, number, number];
  detectorScore: number;
  keypoints: Keypoint[];
}

interface PosePerson25 {
  keypoints: Keypoint[];
}

interface PoseSample {
  id: string;
  label: string;
  imageUrl: string;
  width: number;
  height: number;
  focusSpot: { x: number; y: number; note: string };
  alphaPose: PosePerson17[];
  openPose: PosePerson25[];
}

interface PoseCompareAsset {
  note: string;
  coco17Names: string[];
  coco17Edges: Array<[number, number]>;
  body25Names: string[];
  body25Edges: Array<[number, number]>;
  samples: PoseSample[];
}

type CompareMode = 'side-by-side' | 'overlay' | 'loupe';
type ModelKey = 'alpha' | 'open';

const ALPHA_COLOR = '#38BDF8';
const OPEN_COLOR = '#FBBF24';
const REJECT_COLOR = '#94A3B8';
const LOUPE_SIZE = 320;
const LOUPE_ZOOM = 4;

const STEPS: PipelineStep[] = [
  {
    id: 'pose-detect',
    title: '检测框与热图定位',
    summary:
      'Top-Down 先用 YOLOv5 框出每个人再回归 17 个关键点热图；Bottom-Up 直接在全图预测 25 通道置信热图',
    formulaTitle: 'Top-Down 与 Bottom-Up 的关键点回归形式',
    formulaLatex:
      'TopDown: \\hat{K}_{17} = f_{\\theta}(I_{crop}) ,  BottomUp: \\hat{H}_{25}(x,y) = f_{\\theta}(I)',
    takeaway: '看青色检测框（Top-Down 逐人裁剪）与琥珀色热图（Bottom-Up 全图响应）的定位差异',
  },
  {
    id: 'pose-gate',
    title: '关键点置信度门控',
    summary: '拖动 τ_conf 实时观察遮挡与边缘低分点被剔除：灰色虚线为被滤除的关节与连线',
    formulaTitle: '关键点置信度门控',
    formulaLatex: 'Keep(k) ⇔ s_k ≥ τ_{conf}',
    pseudoCode: [
      'for person in people:',
      '  for k in person.keypoints:',
      '    if k.score >= tau_conf: kept.push(k)   // 绘制实心点与实线连线',
      '    else: rejected.push(k)                 // 绘制灰色虚线',
    ],
    highlightLines: [2, 3],
    takeaway: '把 τ 调高，被遮挡的脚踝、手腕会先掉点；调低则噪声点混入骨架',
  },
  {
    id: 'pose-edges',
    title: '骨架连线与 PAF 组装',
    summary:
      'COCO-17 只有 16 条躯干连线；BODY_25 靠亲和场（PAF）额外组装骨盆中心与 6 个足部点',
    formulaTitle: '肢体连线与亲和场组装',
    formulaLatex: 'Limb(i,j) = { p | PAF_{ij}(p) · d_{ij} > τ_{paf} }',
    takeaway: '同一条手臂在两套骨架上的连线数量不同，BODY_25 多出颈部与足部结构',
  },
  {
    id: 'pose-compare',
    title: 'AlphaPose 17 点 vs OpenPose 25 点 同图对比',
    summary: '支持并排双画布 / 同图叠层 / 焦点 4× 局部放大三种对比方式，重点看脚部细节',
    formulaTitle: '两套骨架的足部覆盖差异',
    formulaLatex: 'COCO_{17}: 2 ankles \\quad vs \\quad BODY_{25}: 2 ankles + 6 foot',
    takeaway: '脚部放大镜里，17 点只有脚踝，25 点能看出大趾 / 小趾 / 脚跟的朝向',
  },
];

// ---------------------------------------------------------------------
// 绘制工具
// ---------------------------------------------------------------------
interface Xform {
  scale: number;
  offsetX: number;
  offsetY: number;
}

const toCanvasX = (x: number, tf: Xform) => x * tf.scale + tf.offsetX;
const toCanvasY = (y: number, tf: Xform) => y * tf.scale + tf.offsetY;

function hexToRgba(hex: string, alpha: number): string {
  const v = hex.replace('#', '');
  const r = parseInt(v.slice(0, 2), 16);
  const g = parseInt(v.slice(2, 4), 16);
  const b = parseInt(v.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function drawEdges(
  ctx: CanvasRenderingContext2D,
  kps: Keypoint[],
  edges: Array<[number, number]>,
  tf: Xform,
  color: string,
  confThresh: number,
  highlightIdx: number | null,
  lineWidth: number,
) {
  for (const [a, b] of edges) {
    const ka = kps[a];
    const kb = kps[b];
    if (!ka || !kb) continue;
    if (ka[2] <= 0.01 || kb[2] <= 0.01) continue;
    const kept = ka[2] >= confThresh && kb[2] >= confThresh;
    const isHighlight = highlightIdx === a || highlightIdx === b;
    ctx.save();
    if (!kept) {
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = hexToRgba(REJECT_COLOR, 0.75);
      ctx.lineWidth = 1;
    } else {
      ctx.strokeStyle = isHighlight ? '#FFFFFF' : color;
      ctx.lineWidth = isHighlight ? lineWidth + 1.8 : lineWidth;
    }
    ctx.beginPath();
    ctx.moveTo(toCanvasX(ka[0], tf), toCanvasY(ka[1], tf));
    ctx.lineTo(toCanvasX(kb[0], tf), toCanvasY(kb[1], tf));
    ctx.stroke();
    ctx.restore();
  }
}

function drawPoints(
  ctx: CanvasRenderingContext2D,
  kps: Keypoint[],
  tf: Xform,
  color: string,
  confThresh: number,
  highlightIdx: number | null,
  radius: number,
) {
  kps.forEach((k, idx) => {
    if (k[2] <= 0.01) return;
    const kept = k[2] >= confThresh;
    const x = toCanvasX(k[0], tf);
    const y = toCanvasY(k[1], tf);
    const r = idx === highlightIdx ? radius + 3 : kept ? radius : radius * 0.72;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = kept ? color : hexToRgba(REJECT_COLOR, 0.7);
    ctx.fill();
    ctx.lineWidth = idx === highlightIdx ? 2.2 : 1;
    ctx.strokeStyle = idx === highlightIdx ? '#FFFFFF' : 'rgba(15, 23, 42, 0.65)';
    ctx.stroke();
  });
}

function drawHeatBlobs(
  ctx: CanvasRenderingContext2D,
  kps: Keypoint[],
  tf: Xform,
  color: string,
) {
  for (const k of kps) {
    if (k[2] <= 0.05) continue;
    const x = toCanvasX(k[0], tf);
    const y = toCanvasY(k[1], tf);
    const r = (6 + 22 * k[2]) * Math.max(0.6, tf.scale);
    const grad = ctx.createRadialGradient(x, y, 0, x, y, r);
    grad.addColorStop(0, hexToRgba(color, 0.78));
    grad.addColorStop(1, hexToRgba(color, 0));
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }
}

export const PoseEstimationLab: React.FC = () => {
  const [step, setStep] = useState(3);
  const [asset, setAsset] = useState<PoseCompareAsset | null>(null);
  const [sampleId, setSampleId] = useState('person-2');
  const [imgData, setImgData] = useState<ImageData | null>(null);
  const [confThresh, setConfThresh] = useState(0.35);
  const [alphaIdx, setAlphaIdx] = useState(0);
  const [compareMode, setCompareMode] = useState<CompareMode>('side-by-side');
  const [auditModel, setAuditModel] = useState<ModelKey>('open');
  const [selectedJoint, setSelectedJoint] = useState<{ model: ModelKey; idx: number } | null>(
    null,
  );
  const [focusOverride, setFocusOverride] = useState<{ x: number; y: number } | null>(null);
  const [speed, setSpeed] = useState(1);
  const [darkSlot, setDarkSlot] = useState(true);

  const mainRef = useRef<HTMLCanvasElement | null>(null);
  const alphaRef = useRef<HTMLCanvasElement | null>(null);
  const openRef = useRef<HTMLCanvasElement | null>(null);
  const loupeRef = useRef<HTMLCanvasElement | null>(null);

  const assetNotice = useLabJson<PoseCompareAsset>('data/m6-video/pose_compare.json', setAsset);

  const sample = useMemo(() => {
    if (!asset) return null;
    return asset.samples.find((s) => s.id === sampleId) ?? asset.samples[0] ?? null;
  }, [asset, sampleId]);

  const imageNotice = useLabImage(sample?.imageUrl, 640, setImgData);

  // 离屏图像画布：主画布与 4× 放大镜共用同一份像素
  const imgCanvas = useMemo(() => {
    if (!imgData || typeof document === 'undefined') return null;
    const c = document.createElement('canvas');
    c.width = imgData.width;
    c.height = imgData.height;
    const ctx = c.getContext('2d');
    if (!ctx) return null;
    ctx.putImageData(imgData, 0, 0);
    return c;
  }, [imgData]);

  const safeAlphaIdx = sample
    ? Math.max(0, Math.min(alphaIdx, sample.alphaPose.length - 1))
    : 0;
  const alphaPerson = sample?.alphaPose[safeAlphaIdx] ?? null;

  // Top-Down 选中的人 ↔ Bottom-Up 共享解剖关节精准配对（超出人物尺度容差则视为 Bottom-Up 未检出）
  const openIdx = useMemo(() => {
    if (!sample || !alphaPerson) return null;
    return matchOpenPosePerson(alphaPerson, sample.openPose);
  }, [sample, alphaPerson]);
  const openPerson = openIdx !== null ? (sample?.openPose[openIdx] ?? null) : null;

  const autoFocus = useMemo(() => {
    if (!sample) return { x: 0, y: 0, note: '' };
    return computePersonFootFocus(
      alphaPerson,
      openPerson,
      {
        x: sample.focusSpot.x * sample.width,
        y: sample.focusSpot.y * sample.height,
        note: sample.focusSpot.note,
      },
      sample.width,
      sample.height,
      LOUPE_SIZE / LOUPE_ZOOM,
    );
  }, [sample, alphaPerson, openPerson]);

  const focus = useMemo(() => {
    if (focusOverride) return { ...focusOverride, note: '手动点击定位的 4× 放大焦点' };
    return autoFocus;
  }, [autoFocus, focusOverride]);

  const sampleItems = useMemo<SampleImageItem[]>(
    () =>
      (asset?.samples ?? []).map((s) => ({
        id: s.id,
        label: s.label,
        url: s.imageUrl,
        width: s.width,
        height: s.height,
      })),
    [asset],
  );

  const thumb = useMemo(() => (imgData ? imageDataToThumbDataUrl(imgData, 120) : ''), [imgData]);

  const keptCounts = useMemo(() => {
    const count = (kps: Keypoint[] | undefined) =>
      kps ? kps.filter((k) => k[2] >= confThresh).length : 0;
    return {
      alpha: count(alphaPerson?.keypoints),
      open: count(openPerson?.keypoints),
    };
  }, [alphaPerson, openPerson, confThresh]);

  // ------------------------------------------------------------------
  // 画布绘制
  // ------------------------------------------------------------------
  useEffect(() => {
    if (!imgCanvas || !sample || !asset) return;
    const W = sample.width;
    const H = sample.height;
    const identity: Xform = { scale: 1, offsetX: 0, offsetY: 0 };

    const paintModel = (
      ctx: CanvasRenderingContext2D,
      model: ModelKey,
      tf: Xform,
      opts: { boxes: boolean; heat: boolean; edges: boolean; points: boolean; radius: number },
    ) => {
      const isAlpha = model === 'alpha';
      const person = isAlpha ? alphaPerson : openPerson;
      if (!person) return;
      const color = isAlpha ? ALPHA_COLOR : OPEN_COLOR;
      const names = isAlpha ? asset.coco17Names : asset.body25Names;
      const edges = isAlpha ? asset.coco17Edges : asset.body25Edges;
      const hi = selectedJoint?.model === model ? selectedJoint.idx : null;

      if (opts.boxes && isAlpha && alphaPerson) {
        const [x1, y1, x2, y2] = alphaPerson.bbox;
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.8;
        ctx.setLineDash([6, 4]);
        ctx.strokeRect(
          toCanvasX(x1, tf),
          toCanvasY(y1, tf),
          (x2 - x1) * tf.scale,
          (y2 - y1) * tf.scale,
        );
        ctx.setLineDash([]);
        ctx.fillStyle = hexToRgba('#0F172A', 0.82);
        const tag = `YOLOv5 框 score=${alphaPerson.detectorScore.toFixed(2)}`;
        ctx.font = 'bold 11px monospace';
        const tw = ctx.measureText(tag).width + 8;
        const bx = toCanvasX(x1, tf);
        const by = Math.max(0, toCanvasY(y1, tf) - 16);
        ctx.fillRect(bx, by, tw, 15);
        ctx.fillStyle = color;
        ctx.fillText(tag, bx + 4, by + 11);
        ctx.restore();
      }

      if (opts.heat) drawHeatBlobs(ctx, person.keypoints, tf, color);
      if (opts.edges) {
        drawEdges(ctx, person.keypoints, edges, tf, color, confThresh, hi, 2.2 * Math.max(0.8, tf.scale * 0.6));
      }
      if (opts.points) {
        drawPoints(ctx, person.keypoints, tf, color, confThresh, hi, opts.radius);
      }

      // 高亮关节的名称标签
      if (hi !== null && person.keypoints[hi]) {
        const k = person.keypoints[hi];
        const label = `${names[hi]} ${k[2].toFixed(2)}`;
        ctx.save();
        ctx.font = 'bold 11px monospace';
        const tw = ctx.measureText(label).width + 8;
        const lx = Math.min(Math.max(0, toCanvasX(k[0], tf) + 8), ctx.canvas.width - tw);
        const ly = Math.max(14, toCanvasY(k[1], tf) - 8);
        ctx.fillStyle = 'rgba(15, 23, 42, 0.86)';
        ctx.fillRect(lx, ly - 12, tw, 15);
        ctx.fillStyle = '#F8FAFC';
        ctx.fillText(label, lx + 4, ly);
        ctx.restore();
      }
    };

    const paintScene = (
      canvas: HTMLCanvasElement | null,
      kind: 'main' | 'alpha' | 'open' | 'loupe' | null,
    ) => {
      if (!canvas || !kind) return;
      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      if (!ctx) return;

      if (kind === 'loupe') {
        canvas.width = LOUPE_SIZE;
        canvas.height = LOUPE_SIZE;
        const cropSide = LOUPE_SIZE / LOUPE_ZOOM;
        const cropX = Math.max(0, Math.min(W - cropSide, focus.x - cropSide / 2));
        const cropY = Math.max(0, Math.min(H - cropSide, focus.y - cropSide / 2));
        // 载入图像可能被缩放，源坐标需按「载入尺寸 / 标注尺寸」换算后再裁剪
        const kx = imgCanvas.width / W;
        const ky = imgCanvas.height / H;
        ctx.imageSmoothingEnabled = false;
        ctx.clearRect(0, 0, LOUPE_SIZE, LOUPE_SIZE);
        ctx.drawImage(
          imgCanvas,
          cropX * kx,
          cropY * ky,
          cropSide * kx,
          cropSide * ky,
          0,
          0,
          LOUPE_SIZE,
          LOUPE_SIZE,
        );
        const tf: Xform = {
          scale: LOUPE_ZOOM,
          offsetX: -cropX * LOUPE_ZOOM,
          offsetY: -cropY * LOUPE_ZOOM,
        };
        paintModel(ctx, 'alpha', tf, { boxes: false, heat: false, edges: true, points: true, radius: 4 });
        paintModel(ctx, 'open', tf, { boxes: false, heat: false, edges: true, points: true, radius: 4 });
        return;
      }

      canvas.width = W;
      canvas.height = H;
      ctx.clearRect(0, 0, W, H);
      // 显式传入目标尺寸：载入图像若被缩放，也能与标注坐标系严格对齐
      ctx.drawImage(imgCanvas, 0, 0, W, H);

      const showBoxes = step === 0;
      const showHeat = step === 0;
      const showEdges = step >= 2;
      const showPoints = step >= 1;

      if (kind === 'alpha') {
        paintModel(ctx, 'alpha', identity, {
          boxes: false,
          heat: false,
          edges: true,
          points: true,
          radius: 3.4,
        });
        return;
      }
      if (kind === 'open') {
        if (openPerson) {
          paintModel(ctx, 'open', identity, {
            boxes: false,
            heat: false,
            edges: true,
            points: true,
            radius: 3.4,
          });
        } else {
          ctx.save();
          const msg = `OpenPose 未检出人物 #${safeAlphaIdx + 1}（Bottom-Up 漏检）`;
          ctx.font = 'bold 12px sans-serif';
          const tw = ctx.measureText(msg).width + 16;
          const bx = Math.max(8, (W - tw) / 2);
          ctx.fillStyle = 'rgba(15, 23, 42, 0.82)';
          ctx.fillRect(bx, 10, tw, 24);
          ctx.fillStyle = OPEN_COLOR;
          ctx.fillText(msg, bx + 8, 26);
          ctx.restore();
        }
        return;
      }

      // main：步骤 0~2 单画布；步骤 3 叠层或放大镜定位框
      paintModel(ctx, 'alpha', identity, {
        boxes: showBoxes,
        heat: false,
        edges: showEdges,
        points: showPoints,
        radius: 3.4,
      });
      paintModel(ctx, 'open', identity, {
        boxes: false,
        heat: showHeat,
        edges: showEdges,
        points: showPoints,
        radius: 3,
      });

      if (step === 3 && compareMode === 'loupe') {
        const cropSide = LOUPE_SIZE / LOUPE_ZOOM;
        const cropX = Math.max(0, Math.min(W - cropSide, focus.x - cropSide / 2));
        const cropY = Math.max(0, Math.min(H - cropSide, focus.y - cropSide / 2));
        ctx.save();
        ctx.strokeStyle = '#FFFFFF';
        ctx.lineWidth = 2;
        ctx.strokeRect(cropX, cropY, cropSide, cropSide);
        ctx.strokeStyle = '#22D3EE';
        ctx.setLineDash([4, 3]);
        ctx.strokeRect(cropX - 2, cropY - 2, cropSide + 4, cropSide + 4);
        ctx.restore();
      }
    };

    const sideBySide = step === 3 && compareMode === 'side-by-side';
    paintScene(mainRef.current, 'main');
    paintScene(alphaRef.current, sideBySide ? 'alpha' : null);
    paintScene(openRef.current, sideBySide ? 'open' : null);
    paintScene(loupeRef.current, step === 3 && compareMode === 'loupe' ? 'loupe' : null);
  }, [
    imgCanvas,
    sample,
    asset,
    step,
    confThresh,
    alphaPerson,
    openPerson,
    safeAlphaIdx,
    compareMode,
    selectedJoint,
    focus,
  ]);

  // ------------------------------------------------------------------
  // 交互：点击画布选中最近关节 / 切换人物
  // ------------------------------------------------------------------
  const handleCanvasClick = (
    e: React.MouseEvent<HTMLCanvasElement>,
    models: ModelKey[],
    allowFocusMove: boolean,
  ) => {
    if (!sample) return;
    const canvas = e.currentTarget;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const ix = ((e.clientX - rect.left) / rect.width) * sample.width;
    const iy = ((e.clientY - rect.top) / rect.height) * sample.height;

    let best: { model: ModelKey; idx: number; dist: number } | null = null;
    for (const model of models) {
      const kps = model === 'alpha' ? alphaPerson?.keypoints : openPerson?.keypoints;
      if (!kps) continue;
      for (let idx = 0; idx < kps.length; idx++) {
        const k = kps[idx];
        if (k[2] <= 0.01) continue;
        const d = Math.hypot(k[0] - ix, k[1] - iy);
        if (!best || d < best.dist) best = { model, idx, dist: d };
      }
    }
    if (best && best.dist <= 16) {
      setSelectedJoint({ model: best.model, idx: best.idx });
      setAuditModel(best.model);
      return;
    }

    setSelectedJoint(null);
    if (allowFocusMove) {
      setFocusOverride({ x: ix, y: iy });
      return;
    }

    // 未点中关节：切换到点击处的人物
    const hit = sample.alphaPose.findIndex(
      (p) => ix >= p.bbox[0] && ix <= p.bbox[2] && iy >= p.bbox[1] && iy <= p.bbox[3],
    );
    if (hit >= 0) {
      setAlphaIdx(hit);
      setFocusOverride(null);
      return;
    }
    let nearest = -1;
    let nearestDist = Number.POSITIVE_INFINITY;
    sample.alphaPose.forEach((p, i) => {
      const c = keypointsCenter(p.keypoints);
      const d = Math.hypot(c.x - ix, c.y - iy);
      if (d < nearestDist) {
        nearestDist = d;
        nearest = i;
      }
    });
    if (nearest >= 0) {
      setAlphaIdx(nearest);
      setFocusOverride(null);
    }
  };

  const auditItems = useMemo<AuditFilterItem[]>(() => {
    if (!asset) return [];
    const kps = auditModel === 'alpha' ? alphaPerson?.keypoints : openPerson?.keypoints;
    const names = auditModel === 'alpha' ? asset.coco17Names : asset.body25Names;
    if (!kps) return [];
    return kps.map((k, idx) => {
      const detected = k[2] > 0.01;
      const kept = detected && k[2] >= confThresh;
      return {
        id: `${auditModel}-${idx}`,
        label: `${idx} · ${names[idx] ?? `关节${idx}`}`,
        status: kept ? ('kept' as const) : ('rejected' as const),
        metricText: `score=${k[2].toFixed(3)}`,
        reason: !detected
          ? '模型未检出该关节（score ≈ 0）'
          : kept
            ? `置信度 ${k[2].toFixed(3)} ≥ τ=${confThresh.toFixed(2)} → 保留并参与连线`
            : `置信度 ${k[2].toFixed(3)} < τ=${confThresh.toFixed(2)} → 被门控滤除`,
      };
    });
  }, [asset, auditModel, alphaPerson, openPerson, confThresh]);

  const liveSubstitution = useMemo<LiveSubstitutionBlock | undefined>(() => {
    if (!asset || !selectedJoint) return undefined;
    const isAlpha = selectedJoint.model === 'alpha';
    const kps = isAlpha ? alphaPerson?.keypoints : openPerson?.keypoints;
    const names = isAlpha ? asset.coco17Names : asset.body25Names;
    const k = kps?.[selectedJoint.idx];
    if (!k) return undefined;
    const detected = k[2] > 0.01;
    const kept = detected && k[2] >= confThresh;
    return {
      label: `${isAlpha ? 'AlphaPose · COCO-17' : 'OpenPose · BODY_25'} 关节「${names[selectedJoint.idx]}」实时代入`,
      expression: `(x, y, score) = (${k[0].toFixed(1)}, ${k[1].toFixed(1)}, ${k[2].toFixed(3)})`,
      result: `τ_conf = ${confThresh.toFixed(2)} → ${!detected ? '未检出' : kept ? '保留' : '被门控滤除'}`,
      verdict: !detected ? 'UNDETECTED' : kept ? 'KEPT ✓' : 'REJECTED ✗',
      verdictTone: !detected ? 'neutral' : kept ? 'success' : 'danger',
    };
  }, [asset, selectedJoint, alphaPerson, openPerson, confThresh]);

  const flowNodes = useMemo(
    () => [
      {
        id: 'detect',
        title: '检测框与热图',
        inputLabel: `${sample?.width ?? 0}×${sample?.height ?? 0}`,
        outputLabel: `Top-Down ${sample?.alphaPose.length ?? 0} 人 / Bottom-Up ${sample?.openPose.length ?? 0} 人`,
        metricLabel: '框 vs 热图',
        thumbnailUrl: thumb || undefined,
      },
      {
        id: 'gate',
        title: '置信度门控',
        inputLabel: `τ=${confThresh.toFixed(2)}`,
        outputLabel: `保留 ${keptCounts.alpha} / ${keptCounts.open} 点`,
        metricLabel: `${17 - keptCounts.alpha} / ${25 - keptCounts.open} 滤除`,
        thumbnailUrl: thumb || undefined,
        retentionPercent: (keptCounts.open / 25) * 100,
      },
      {
        id: 'edges',
        title: '骨架连线',
        inputLabel: 'COCO-17 / BODY_25',
        outputLabel: `${asset?.coco17Edges.length ?? 0} / ${asset?.body25Edges.length ?? 0} 条连线`,
        metricLabel: 'PAF 组装',
        thumbnailUrl: thumb || undefined,
      },
      {
        id: 'compare',
        title: '17 点 vs 25 点',
        inputLabel: compareMode,
        outputLabel: '足部 6 点细节',
        metricLabel: '焦点放大',
        thumbnailUrl: thumb || undefined,
      },
    ],
    [sample, confThresh, keptCounts, asset, compareMode, thumb],
  );

  const activeStep = STEPS[step];
  const sideBySide = step === 3 && compareMode === 'side-by-side';

  const handleSampleChange = (item: SampleImageItem) => {
    setSampleId(item.id);
    setAlphaIdx(0);
    setSelectedJoint(null);
    setFocusOverride(null);
  };

  return (
    <AlgorithmWorkbench
      resourceNotice={<>{assetNotice}{imageNotice}</>}
      title="人体姿态估计对比台：AlphaPose 17 点 vs OpenPose 25 点"
      subtitle="基于上机 7 真实双模型同图产物：Top-Down（COCO-17）与 Bottom-Up（BODY_25）关键点、置信度门控与足部细节对比"
      engine="L3+L1"
      steps={STEPS}
      currentStep={step}
      onStepChange={setStep}
      flowchartSlot={
        <AlgorithmFlowchartPanel
          spec={POSE_FLOWCHART}
          currentStep={step}
          onStepChange={setStep}
          liveMetrics={{ gate: `τ=${confThresh.toFixed(2)}` }}
        />
      }
      speed={speed}
      onSpeedChange={setSpeed}
      enableMacroTour
      onReset={() => {
        setConfThresh(0.35);
        setAlphaIdx(0);
        setSelectedJoint(null);
        setFocusOverride(null);
      }}
      toolbarExtra={
        <SamplePicker
          samples={sampleItems}
          selectedId={sample?.id ?? ''}
          onSelect={handleSampleChange}
          allowUpload={false}
        />
      }
      stageSlot={
        <CanvasViewport
          width={sample?.width ?? 640}
          height={sample?.height ?? 480}
          darkSlot={darkSlot}
          onDarkSlotChange={setDarkSlot}
          captionLeft={
            step === 3 && compareMode === 'loupe'
              ? '点击主画布任意位置可移动 4× 放大镜焦点；青色 = AlphaPose 17 点，琥珀 = OpenPose 25 点'
              : '点击关键点高亮其肢体连线；青色 = AlphaPose（Top-Down），琥珀 = OpenPose（Bottom-Up）'
          }
          captionRight={
            sample
              ? `${sample.label} · 选中人物 #${safeAlphaIdx + 1}/${sample.alphaPose.length}`
              : undefined
          }
        >
          {sideBySide ? (
            <div className="grid w-full grid-cols-1 gap-2 md:grid-cols-2">
              <div className="space-y-1">
                <canvas
                  ref={alphaRef}
                  onClick={(e) => handleCanvasClick(e, ['alpha'], false)}
                  className="mx-auto block max-h-[340px] w-auto max-w-full cursor-crosshair rounded-lg shadow-md"
                />
                <div
                  className="mono text-center text-[11px] font-semibold"
                  style={{ color: ALPHA_COLOR }}
                >
                  AlphaPose · COCO-17（Top-Down）
                </div>
              </div>
              <div className="space-y-1">
                <canvas
                  ref={openRef}
                  onClick={(e) => handleCanvasClick(e, ['open'], false)}
                  className="mx-auto block max-h-[340px] w-auto max-w-full cursor-crosshair rounded-lg shadow-md"
                />
                <div
                  className="mono text-center text-[11px] font-semibold"
                  style={{ color: OPEN_COLOR }}
                >
                  OpenPose · BODY_25（Bottom-Up）
                </div>
              </div>
            </div>
          ) : step === 3 && compareMode === 'loupe' ? (
            <div className="flex w-full flex-wrap items-start justify-center gap-3">
              <canvas
                ref={mainRef}
                onClick={(e) => handleCanvasClick(e, ['alpha', 'open'], true)}
                className="block max-h-[340px] w-auto max-w-full cursor-crosshair rounded-lg shadow-md"
              />
              <div className="space-y-1">
                <canvas
                  ref={loupeRef}
                  className="block rounded-lg shadow-md"
                  style={{ width: LOUPE_SIZE, height: LOUPE_SIZE }}
                />
                <div
                  className="mono text-center text-[11px] font-semibold"
                  style={{ color: 'var(--text-muted)' }}
                >
                  焦点 4× 局部放大
                </div>
              </div>
            </div>
          ) : (
            <canvas
              ref={mainRef}
              onClick={(e) => handleCanvasClick(e, ['alpha', 'open'], false)}
              className="block max-h-[340px] w-auto max-w-full cursor-crosshair rounded-lg shadow-md"
            />
          )}
        </CanvasViewport>
      }
      controlsSlot={
        <>
          <div className="spectral-panel space-y-3 p-3.5 text-xs">
            <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
              置信度门控与对比方式
            </div>

            <div>
              <div className="mb-1 flex justify-between">
                <span>关键点置信度阈值 τ_conf</span>
                <span className="mono font-bold" style={{ color: 'var(--accent-primary)' }}>
                  {confThresh.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0.05}
                max={0.85}
                step={0.01}
                value={confThresh}
                onChange={(e) => setConfThresh(Number(e.target.value))}
                aria-label="关键点置信度阈值"
              />
            </div>

            {step === 3 && (
              <div className="flex items-center justify-between gap-2">
                <span>同图对比方式</span>
                <div className="flex flex-wrap gap-1">
                  {(
                    [
                      ['side-by-side', '并排双画布'],
                      ['overlay', '同图叠层'],
                      ['loupe', '焦点 4× 放大'],
                    ] as const
                  ).map(([mode, label]) => (
                    <button
                      key={mode}
                      type="button"
                      onClick={() => setCompareMode(mode)}
                      className="cursor-pointer rounded-full border px-2.5 py-0.5 text-[11px] font-semibold"
                      style={
                        compareMode === mode
                          ? {
                              background: 'var(--accent-primary)',
                              color: '#fff',
                              borderColor: 'transparent',
                            }
                          : { background: '#fff', borderColor: 'var(--border-subtle)' }
                      }
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>
            )}

            <div className="flex items-center justify-between gap-2">
              <span>选中人物（Top-Down）</span>
              <div className="flex flex-wrap gap-1">
                {(sample?.alphaPose ?? []).map((p, i) => (
                  <button
                    key={i}
                    type="button"
                    onClick={() => {
                      setAlphaIdx(i);
                      setSelectedJoint(null);
                      setFocusOverride(null);
                    }}
                    className="mono cursor-pointer rounded-full border px-2 py-0.5 text-[11px] font-bold"
                    style={
                      i === safeAlphaIdx
                        ? {
                            background: ALPHA_COLOR,
                            color: '#0F172A',
                            borderColor: 'transparent',
                          }
                        : { background: '#fff', borderColor: 'var(--border-subtle)' }
                    }
                    title={`检测框置信度 ${p.detectorScore.toFixed(2)}`}
                  >
                    #{i + 1}
                  </button>
                ))}
              </div>
            </div>
          </div>

          <ScenarioPresetBar
            presets={[
              {
                id: 'feet',
                label: '脚部 25 点细节对比',
                badge: 'person-2 · 4× 放大',
                observation:
                  '已切到 person-2 的脚部焦点放大：AlphaPose 只有左右脚踝 2 个点，OpenPose 额外给出大趾 / 小趾 / 脚跟共 6 个足部点',
                onApply: () => {
                  setSampleId('person-2');
                  setAlphaIdx(0);
                  setSelectedJoint(null);
                  setFocusOverride(null);
                  setCompareMode('loupe');
                  setStep(3);
                },
              },
              {
                id: 'strict',
                label: '严格置信度 τ=0.60',
                badge: '看遮挡掉点',
                observation:
                  '已把 τ_conf 提到 0.60 并切到门控步骤：被遮挡的脚踝与手腕等低分点变灰虚线，直观看到门控剔除了哪些关节',
                onApply: () => {
                  setSampleId('person-2');
                  setAlphaIdx(0);
                  setSelectedJoint(null);
                  setConfThresh(0.6);
                  setStep(1);
                },
              },
              {
                id: 'crowd',
                label: '多人场景 Top-Down vs Bottom-Up',
                badge: 'pose.mp4 第 100 帧 · 并排',
                observation:
                  '已切到 pose.mp4 第 100 帧的并排对比：Top-Down 逐人裁剪回归，Bottom-Up 一次全图推理，多人场景下人数与定位差异一目了然',
                onApply: () => {
                  setSampleId('pose-f100');
                  setAlphaIdx(0);
                  setSelectedJoint(null);
                  setFocusOverride(null);
                  setCompareMode('side-by-side');
                  setStep(3);
                },
              },
            ]}
          />
        </>
      }
      analysisSlot={
        <>
          <div className="spectral-panel space-y-2 p-3.5 text-xs">
            <div className="flex items-center justify-between gap-2">
              <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                选中人物关键点明细
              </div>
              <div className="flex gap-1">
                {(
                  [
                    ['alpha', 'COCO-17'],
                    ['open', 'BODY_25'],
                  ] as const
                ).map(([model, label]) => (
                  <button
                    key={model}
                    type="button"
                    onClick={() => setAuditModel(model)}
                    className="mono cursor-pointer rounded-full border px-2 py-0.5 text-[10.5px] font-bold"
                    style={
                      auditModel === model
                        ? {
                            background: model === 'alpha' ? ALPHA_COLOR : OPEN_COLOR,
                            color: '#0F172A',
                            borderColor: 'transparent',
                          }
                        : { background: '#fff', borderColor: 'var(--border-subtle)' }
                    }
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-3 gap-1.5 text-center">
              <div className="rounded border px-1 py-1" style={{ borderColor: 'var(--border-subtle)' }}>
                <div className="text-[9px]" style={{ color: 'var(--text-muted)' }}>
                  保留 / 总数
                </div>
                <div className="mono font-bold">
                  {auditModel === 'alpha' ? keptCounts.alpha : keptCounts.open} /{' '}
                  {auditModel === 'alpha' ? 17 : 25}
                </div>
              </div>
              <div className="rounded border px-1 py-1" style={{ borderColor: 'var(--border-subtle)' }}>
                <div className="text-[9px]" style={{ color: 'var(--text-muted)' }}>
                  检测框置信度
                </div>
                <div className="mono font-bold">{alphaPerson?.detectorScore.toFixed(3) ?? '—'}</div>
              </div>
              <div className="rounded border px-1 py-1" style={{ borderColor: 'var(--border-subtle)' }}>
                <div className="text-[9px]" style={{ color: 'var(--text-muted)' }}>
                  配对 Bottom-Up
                </div>
                <div className="mono font-bold">
                  {openIdx !== null ? `#${openIdx + 1}` : '未检出'}
                </div>
              </div>
            </div>

            <div className="mono rounded bg-white/70 p-2 leading-relaxed">
              焦点 ({focus.x.toFixed(0)}, {focus.y.toFixed(0)}) · {focus.note}
            </div>
            {openIdx === null && (
              <div
                className="rounded-lg px-2 py-1.5 text-[11px] leading-relaxed"
                style={{ background: 'rgba(245,158,11,0.12)', color: 'var(--sem-anchor)' }}
              >
                OpenPose（Bottom-Up）未检出当前选中人物 #{safeAlphaIdx + 1}，可切换至 COCO-17 查看 AlphaPose 检出明细，或选择其他人物对比双模型差异。
              </div>
            )}
          </div>

          <AuditFilterPanel
            title={`${auditModel === 'alpha' ? 'COCO-17' : 'BODY_25'} 关节保留 / 滤除审计（点击高亮画布关节）`}
            items={auditItems}
            selectedId={
              selectedJoint && selectedJoint.model === auditModel
                ? `${auditModel}-${selectedJoint.idx}`
                : null
            }
            onSelect={(id) => {
              if (!id) {
                setSelectedJoint(null);
                return;
              }
              const [model, idx] = id.split('-');
              setSelectedJoint({ model: model as ModelKey, idx: Number(idx) });
            }}
            maxHeightClass="max-h-64"
          />
        </>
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
            Top-Down 与 Bottom-Up 的取舍
          </div>
          <div style={{ color: 'var(--text-secondary)' }}>
            Top-Down（AlphaPose）先用检测器框出每个人，再在框内回归 17 个关键点，精度高但依赖检测框；
            Bottom-Up（OpenPose）一次全图推理 25 通道热图 + 亲和场，再按肢体亲和度组装骨架，人数多时更稳。
          </div>
          <div style={{ color: 'var(--text-secondary)' }}>
            BODY_25 比 COCO-17 多出颈部、骨盆中心与 6 个足部点，因此脚部朝向、步态细节只能由 25 点给出；
            放大镜默认对准样例的脚部焦点，可直接对比两套骨架的足部覆盖差异。
          </div>
          <div
            className="mono rounded-md px-2 py-1.5 text-[11px]"
            style={{ background: 'var(--bg-surface-alt)', color: 'var(--text-muted)' }}
          >
            {asset?.note ?? '加载姿态资产中…'}
          </div>
        </div>
      }
      stageFooterSlot={
        <ProcessFlowStrip
          title="姿态估计分镜胶片带：定位 → 门控 → 连线 → 17 vs 25 对比"
          compact
          nodes={flowNodes}
          currentStep={step}
          onStepSelect={setStep}
        />
      }
    />
  );
};

export default PoseEstimationLab;
