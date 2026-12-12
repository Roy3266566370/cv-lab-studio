import { useLabImage, useLabJson } from '../../components/workbench/useLabResource';
import React, { useEffect, useMemo, useRef, useState } from 'react';
import { UserCheck, UserX } from 'lucide-react';
import { AlgorithmWorkbench } from '../../components/workbench/AlgorithmWorkbench';
import { AlgorithmFlowchartPanel } from '../../components/workbench/AlgorithmFlowchartPanel';
import { CanvasViewport } from '../../components/workbench/CanvasViewport';
import { AuditFilterPanel, type AuditFilterItem } from '../../components/workbench/AuditFilterPanel';
import { FormulaCodeCard, type LiveSubstitutionBlock } from '../../components/workbench/FormulaCodeCard';
import { ProcessFlowStrip } from '../../components/workbench/ProcessFlowStrip';
import { ScenarioPresetBar } from '../../components/workbench/ScenarioPresetBar';
import { MatrixHeatmap } from '../../components/charts/MatrixHeatmap';
import {
  createSyntheticCalibrationImageData,
  resolveAssetUrl,
} from '../../core/assetLoader';
import type { AlgorithmLabProps, PipelineStep } from '../../core/types';
import { FACE_FLOWCHART, FACENET_EMBED_FLOWCHART, RETINAFACE_ALIGN_FLOWCHART } from './flowcharts';

interface FaceRecord {
  id: string;
  sourceKey: string;
  sourceUrl: string;
  imageWidth: number;
  imageHeight: number;
  label: string;
  score: number;
  box_xyxy: [number, number, number, number];
  landmarks5: Array<[number, number]>;
  affineMatrix: [[number, number, number], [number, number, number]];
  proj2d: [number, number];
  distToRef: number;
  rawCropUrl: string;
  alignedCropUrl: string;
  embeddingPreview32: number[];
}

interface FaceRecognitionAsset {
  template5: Array<[number, number]>;
  defaultThreshold: number;
  faces: FaceRecord[];
  distanceMatrix: number[][];
}

const LANDMARK_NAMES = ['左眼', '右眼', '鼻尖', '左嘴角', '右嘴角'];
const LANDMARK_COLORS = ['#06B6D4', '#38BDF8', '#F59E0B', '#A855F7', '#EC4899'];

const STEPS: PipelineStep[] = [
  {
    id: 'retina-detect',
    title: '人脸框与 5 关键点检测',
    summary: 'RetinaFace 单阶段同步回归人脸边界框与双眼、鼻尖、双嘴角 5 个语义锚点；点击合影任意人脸可选中追踪',
    formulaTitle: 'RetinaFace 多任务联合监督损失',
    formulaLatex: 'L = L_cls(p_i, p_i*) + λ₁ p_i* L_box(t_i, t_i*) + λ₂ p_i* L_pts5(l_i, l_i*)',
  },
  {
    id: 'affine-align',
    title: '相似变换仿射对齐动画',
    summary: '求解最小二乘相似变换矩阵 M_2×3，将倾斜侧偏的 5 关键点旋转缩放矫正至 160×160 标准正面模板',
    formulaTitle: 'Umeyama / 最小二乘五点相似变换对齐',
    formulaLatex: 'min_{s, R, t} Σ_{k=1}^5 ‖ s · R · p_k + t - q_k^{template} ‖₂²',
    pseudoCode: [
      'TEMPLATE_160 = [[53,64], [107,64], [80,94], [60,120], [100,120]]',
      'M_2x3 = estimateAffinePartial2D(detected5Pts, TEMPLATE_160)',
      'alignedFace160 = warpAffine(image, M_2x3, size=(160, 160))',
    ],
    highlightLines: [0, 1, 2],
  },
  {
    id: 'facenet-emb',
    title: '128D Embedding 超球面簇',
    summary: 'FaceNet 将对齐人脸映射至 L2 单位超球面 ℝ^{128}，同一身份特征聚集、不同身份彼此推远',
    formulaTitle: 'Triplet Loss 三元组度量学习约束',
    formulaLatex: '‖f(x_a) - f(x_p)‖₂² + α < ‖f(x_a) - f(x_n)‖₂² ,   ‖f(x)‖₂ = 1',
  },
  {
    id: 'dist-reject',
    title: '欧氏距离矩阵与阈值拒识',
    summary: '拖动距离判定阈值 τ，实时刷新对称距离矩阵的绿色（同一身份通过）与红色（未知身份 Unknown 拒识）边界',
    formulaTitle: '开集人脸验证与最近邻拒识规则',
    formulaLatex: 'Identity(x) = argmin_k ‖f(x) - f(g_k)‖₂   if  d_min < τ   else  "Unknown"',
  },
  {
    id: 'system-integration',
    title: '选做 · 端到端系统联调输出',
    summary:
      '上机 6 选做要求的完整识别系统视角：输入图像经检测→对齐→嵌入→图库最近邻→τ 闸门输出最终身份标签。数线闸门实时显示每张待测脸的距离落点，终端式系统输出表复现 recognize.py 的检测置信度+距离+判定结果',
    formulaTitle: '完整系统判定链（开集最近邻 + 检测置信度门控）',
    formulaLatex: 'output(x) = [conf_det(x) ≥ τ_det] ∧ [d_min(x) < τ]  ⇒  "Hopkins"  else  "Unknown"',
    pseudoCode: [
      'for face in retinaface_detect(image, conf_thresh):',
      '  aligned = warpAffine(image, estimateAffinePartial2D(pts5, TEMPLATE))',
      '  emb128  = facenet_forward(aligned)           # L2 归一化',
      '  d_min   = min(||emb128 - g|| for g in gallery)',
      '  label   = "Anthony_Hopkins" if d_min < τ else "Unknown"',
      '  print(face.conf, round(d_min, 4), label)     # 终端系统输出',
    ],
    highlightLines: [4, 5],
  },
];

const RETINAFACE_STEPS = STEPS.slice(0, 2);
const FACENET_STEPS = STEPS.slice(2, 5);

/** 128D 特征向量的前端 32 维指纹色带 + 逐维 |e₁−e₂| 差异条形 */
const PairFingerprint: React.FC<{ a: number[]; b: number[] }> = ({ a, b }) => {
  const n = Math.min(a.length, b.length);
  const cellColor = (v: number) => {
    const t = Math.max(-1, Math.min(1, v));
    return t >= 0
      ? `rgba(5, 150, 105, ${0.15 + t * 0.75})`
      : `rgba(79, 70, 229, ${0.15 + -t * 0.75})`;
  };
  const diffs = Array.from({ length: n }, (_, i) => Math.abs(a[i] - b[i]));
  const maxDiff = Math.max(1e-6, ...diffs);
  return (
    <div className="space-y-1.5">
      {[a, b].map((emb, ri) => (
        <div key={ri} className="flex items-center gap-1.5">
          <span className="mono w-8 shrink-0 text-[10px]" style={{ color: 'var(--text-muted)' }}>
            e{ri + 1}
          </span>
          <div className="flex flex-1 gap-[1px]">
            {emb.slice(0, n).map((v, i) => (
              <div
                key={i}
                className="h-4 flex-1 rounded-[2px]"
                style={{ background: cellColor(v) }}
                title={`dim ${i}: ${v.toFixed(3)}`}
              />
            ))}
          </div>
        </div>
      ))}
      <div className="flex items-center gap-1.5">
        <span className="mono w-8 shrink-0 text-[10px]" style={{ color: 'var(--sem-outlier)' }}>
          |Δ|
        </span>
        <div className="flex h-5 flex-1 items-end gap-[1px]">
          {diffs.map((d, i) => (
            <div
              key={i}
              className="flex-1 rounded-[2px]"
              style={{
                height: `${Math.max(6, (d / maxDiff) * 100)}%`,
                background: d / maxDiff > 0.5 ? 'var(--sem-outlier)' : 'var(--accent-secondary)',
                opacity: 0.8,
              }}
              title={`dim ${i}: |Δ|=${d.toFixed(3)}`}
            />
          ))}
        </div>
      </div>
    </div>
  );
};

/** 配对距离分布直方图，含可拖拽 τ 竖线（接受/拒识分区着色） */
const DistHistogram: React.FC<{ values: number[]; tau: number; onTau: (t: number) => void }> = ({
  values,
  tau,
  onTau,
}) => {
  const W = 300;
  const H = 90;
  const lo = 0.3;
  const hi = 1.8;
  const bins = 12;
  const bw = (hi - lo) / bins;
  const counts = new Array(bins).fill(0);
  values.forEach((v) => {
    const i = Math.max(0, Math.min(bins - 1, Math.floor((v - lo) / bw)));
    counts[i] += 1;
  });
  const maxC = Math.max(1, ...counts);
  const x = (d: number) => ((d - lo) / (hi - lo)) * W;
  return (
    <svg width="100%" viewBox={`0 0 ${W} ${H}`} className="cursor-ew-resize">
      <rect x={0} y={0} width={x(tau)} height={H} fill="rgba(5,150,105,0.08)" />
      <rect x={x(tau)} y={0} width={W - x(tau)} height={H} fill="rgba(225,29,72,0.07)" />
      {counts.map((c, i) => {
        const center = lo + (i + 0.5) * bw;
        const h = (c / maxC) * (H - 16);
        return (
          <rect
            key={i}
            x={x(lo + i * bw) + 1}
            y={H - 12 - h}
            width={W / bins - 2}
            height={h}
            rx={1.5}
            fill={center < tau ? '#059669' : '#E11D48'}
            opacity={0.8}
          />
        );
      })}
      <line x1={x(tau)} y1={2} x2={x(tau)} y2={H - 10} stroke="#F59E0B" strokeWidth={2} strokeDasharray="4 3" />
      <text x={Math.min(W - 40, x(tau) + 3)} y={12} fontSize={10} fill="#F59E0B" className="mono">
        τ={tau.toFixed(2)}
      </text>
      <rect
        x={0}
        y={0}
        width={W}
        height={H}
        fill="transparent"
        onPointerDown={(e) => {
          const svg = e.currentTarget.ownerSVGElement;
          if (!svg) return;
          const move = (ev: PointerEvent) => {
            const r = svg.getBoundingClientRect();
            const rel = (ev.clientX - r.left) / r.width;
            onTau(Math.max(lo + 0.05, Math.min(hi - 0.05, lo + rel * (hi - lo))));
          };
          move(e.nativeEvent as PointerEvent);
          const up = () => {
            window.removeEventListener('pointermove', move);
            window.removeEventListener('pointerup', up);
          };
          window.addEventListener('pointermove', move);
          window.addEventListener('pointerup', up);
        }}
      />
    </svg>
  );
};

export const FaceRecognitionLab: React.FC<AlgorithmLabProps> = ({ initialView, focusMode }) => {
  const isRetinaFocus = focusMode === 'retinaface-align';
  const isFaceNetFocus = focusMode === 'facenet-embed';
  const visibleSteps = isRetinaFocus ? RETINAFACE_STEPS : isFaceNetFocus ? FACENET_STEPS : STEPS;
  const stepOffset = isFaceNetFocus ? 2 : 0;
  const [step, setStep] = useState(() => isRetinaFocus || isFaceNetFocus
    ? stepOffset
    : Math.max(0, STEPS.findIndex(({ id }) => id === initialView)));
  const localStep = step - stepOffset;
  const [asset, setAsset] = useState<FaceRecognitionAsset | null>(null);
  const [groupImg, setGroupImg] = useState<ImageData>(() =>
    createSyntheticCalibrationImageData(500, 375),
  );

  const [selectedFaceIdx, setSelectedFaceIdx] = useState(2);
  const [showLandmarks, setShowLandmarks] = useState(true);
  const [alignProgress, setAlignProgress] = useState(0.16);
  const [tau, setTau] = useState(0.95);
  const [pairCells, setPairCells] = useState<[number, number]>([0, 2]);

  const [isPlaying, setIsPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [darkSlot, setDarkSlot] = useState(true);

  const detectCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const alignCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const embCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const sysCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const assetNotice = useLabJson<FaceRecognitionAsset>('data/m5-face/face_recognition.json', (data) => {
    setAsset(data);
    setTau(data.defaultThreshold ?? 0.95);
    // 默认选中合影中与底库匹配的 Anthony Hopkins 人脸
    const groupMatchIdx = data.faces.findIndex(
      (f, idx) => idx >= 2 && f.distToRef < (data.defaultThreshold ?? 0.95),
    );
    if (groupMatchIdx >= 0) {
      setSelectedFaceIdx(groupMatchIdx);
      setPairCells([0, groupMatchIdx]);
    }
  });
  const imageNotice = useLabImage(asset ? 'data/m5-face/group_clean.jpg' : undefined, 540, setGroupImg);

  // 播放 5 关键点仿射对齐插值动画
  useEffect(() => {
    if (!isPlaying) return;
    const id = window.setInterval(() => {
      if (step === 1) {
        setAlignProgress((prev) => (prev >= 1 ? 0 : Number((prev + 0.04 * speed).toFixed(2))));
      } else {
        setStep((prev) => stepOffset + (prev - stepOffset + 1) % visibleSteps.length);
      }
    }, 55);
    return () => window.clearInterval(id);
  }, [isPlaying, step, speed, stepOffset, visibleSteps.length]);

  const selectedFace = asset?.faces?.[selectedFaceIdx] ?? asset?.faces?.[0] ?? null;

  // Step 0: 合影人脸框 + 5 关键点 + 阈值实时身份标签绘制
  useEffect(() => {
    if (step !== 0) return;
    const c = detectCanvasRef.current;
    if (!c) return;
    const w = groupImg.width;
    const h = groupImg.height;
    c.width = w;
    c.height = h;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;

    ctx.putImageData(groupImg, 0, 0);

    const groupFaces = (asset?.faces ?? [])
      .map((f, globalIdx) => ({ f, globalIdx }))
      .filter((item) => item.f.sourceKey === 'group');

    for (const { f, globalIdx } of groupFaces) {
      const sx = w / Math.max(1, f.imageWidth);
      const sy = h / Math.max(1, f.imageHeight);
      const [x1, y1, x2, y2] = f.box_xyxy;
      const rx = x1 * sx;
      const ry = y1 * sy;
      const rw = (x2 - x1) * sx;
      const rh = (y2 - y1) * sy;

      const isMatched = f.distToRef < tau;
      const isSel = globalIdx === selectedFaceIdx;
      const boxColor = isRetinaFocus ? '#0369A1' : isMatched ? '#059669' : '#E11D48';

      ctx.strokeStyle = isSel ? '#06B6D4' : boxColor;
      ctx.lineWidth = isSel ? 3 : 2;
      ctx.strokeRect(rx, ry, rw, rh);

      const tag = isRetinaFocus
        ? `s=${f.score.toFixed(2)}`
        : isMatched ? `Hopkins (d=${f.distToRef.toFixed(2)})` : `Unknown (d=${f.distToRef.toFixed(2)})`;
      ctx.font = 'bold 10px monospace';
      const tw = ctx.measureText(tag).width + 8;
      ctx.fillStyle = boxColor;
      ctx.fillRect(rx, Math.max(0, ry - 16), tw, 16);
      ctx.fillStyle = '#FFFFFF';
      ctx.fillText(tag, rx + 4, Math.max(11, ry - 4));

      if (showLandmarks) {
        f.landmarks5.forEach(([lx, ly], k) => {
          ctx.fillStyle = LANDMARK_COLORS[k % LANDMARK_COLORS.length];
          ctx.beginPath();
          ctx.arc(lx * sx, ly * sy, 3.2, 0, Math.PI * 2);
          ctx.fill();
        });
      }
    }
  }, [step, groupImg, asset, selectedFaceIdx, showLandmarks, tau, isRetinaFocus]);

  // Step 1: 5 关键点从原局部坐标向 160x160 标准正面模板插值对齐几何动画
  useEffect(() => {
    if (step !== 1 || !selectedFace || !asset) return;
    const c = alignCanvasRef.current;
    if (!c) return;
    c.width = 200;
    c.height = 200;
    const ctx = c.getContext('2d');
    if (!ctx) return;

    ctx.fillStyle = '#0F172A';
    ctx.fillRect(0, 0, 200, 200);

    // 160x160 标准模板坐标放置在 200x200 中央 (+20 偏移)
    const [bx1, by1, bx2, by2] = selectedFace.box_xyxy;
    const bw = Math.max(1, bx2 - bx1);
    const bh = Math.max(1, by2 - by1);

    const srcLocal = selectedFace.landmarks5.map(([px, py]) => [
      20 + ((px - bx1) / bw) * 160,
      20 + ((py - by1) / bh) * 160,
    ]);
    const dstLocal = asset.template5.map(([tx, ty]) => [20 + tx, 20 + ty]);

    // 标准框参考线
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.28)';
    ctx.strokeRect(20, 20, 160, 160);

    const t = Math.max(0, Math.min(1, alignProgress));
    const interp = srcLocal.map(([sx, sy], i) => [
      sx * (1 - t) + dstLocal[i][0] * t,
      sy * (1 - t) + dstLocal[i][1] * t,
    ]);

    // 绘制五官拓扑骨架线
    ctx.strokeStyle = 'rgba(6, 182, 212, 0.65)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(interp[0][0], interp[0][1]);
    ctx.lineTo(interp[1][0], interp[1][1]);
    ctx.lineTo(interp[2][0], interp[2][1]);
    ctx.closePath();
    ctx.moveTo(interp[3][0], interp[3][1]);
    ctx.lineTo(interp[2][0], interp[2][1]);
    ctx.lineTo(interp[4][0], interp[4][1]);
    ctx.stroke();

    // 5 关键点从源坐标到 160×160 模板坐标的位移轨迹虚线与箭头
    for (let i = 0; i < 5; i++) {
      const [sx0, sy0] = srcLocal[i];
      const [tx0, ty0] = dstLocal[i];
      ctx.save();
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = LANDMARK_COLORS[i];
      ctx.globalAlpha = 0.7;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(sx0, sy0);
      ctx.lineTo(tx0, ty0);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;
      // 终点箭头
      const ang = Math.atan2(ty0 - sy0, tx0 - sx0);
      ctx.fillStyle = LANDMARK_COLORS[i];
      ctx.beginPath();
      ctx.moveTo(tx0, ty0);
      ctx.lineTo(tx0 - Math.cos(ang - 0.4) * 6, ty0 - Math.sin(ang - 0.4) * 6);
      ctx.lineTo(tx0 - Math.cos(ang + 0.4) * 6, ty0 - Math.sin(ang + 0.4) * 6);
      ctx.closePath();
      ctx.fill();
      // 源点空心标记
      ctx.strokeStyle = LANDMARK_COLORS[i];
      ctx.beginPath();
      ctx.arc(sx0, sy0, 3, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }

    // 绘制目标靶环与当前动态关键点
    for (let i = 0; i < 5; i++) {
      ctx.strokeStyle = 'rgba(255,255,255,0.35)';
      ctx.beginPath();
      ctx.arc(dstLocal[i][0], dstLocal[i][1], 5.5, 0, Math.PI * 2);
      ctx.stroke();

      ctx.fillStyle = LANDMARK_COLORS[i];
      ctx.beginPath();
      ctx.arc(interp[i][0], interp[i][1], 4.2, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = '#E2E8F0';
      ctx.font = '10px sans-serif';
      ctx.fillText(LANDMARK_NAMES[i], interp[i][0] + 6, interp[i][1] - 4);
    }
  }, [step, selectedFace, asset, alignProgress]);

  // Step 2: 128D Embedding 的 2D PCA 散点分布与阈值同人半径圆
  useEffect(() => {
    if (step !== 2 || !asset) return;
    const c = embCanvasRef.current;
    if (!c) return;
    const W = 460;
    const H = 280;
    c.width = W;
    c.height = H;
    const ctx = c.getContext('2d');
    if (!ctx) return;

    ctx.fillStyle = darkSlot ? '#11162B' : '#F8FAFC';
    ctx.fillRect(0, 0, W, H);

    const mapPt = ([px, py]: [number, number]): [number, number] => [
      W * 0.5 + px * 165,
      H * 0.5 - py * 145,
    ];

    const refFace = asset.faces[0];
    if (refFace) {
      const [rx, ry] = mapPt(refFace.proj2d);
      ctx.strokeStyle = 'rgba(5, 150, 105, 0.45)';
      ctx.fillStyle = 'rgba(5, 150, 105, 0.09)';
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.arc(rx, ry, tau * 92, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.setLineDash([]);
    }

    asset.faces.forEach((f, idx) => {
      const [x, y] = mapPt(f.proj2d);
      const isSameAsRef = f.distToRef < tau;
      ctx.fillStyle = idx === 0 ? '#4F46E5' : isSameAsRef ? '#059669' : '#E11D48';
      ctx.beginPath();
      ctx.arc(x, y, idx === selectedFaceIdx ? 8 : 6, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = darkSlot ? '#E2E8F0' : '#1E293B';
      ctx.font = 'bold 10.5px sans-serif';
      ctx.fillText(`#${idx} ${f.label.split(' ')[0]}`, x + 10, y + 4);
    });
  }, [step, asset, tau, selectedFaceIdx, darkSlot]);

  // Step 4: 端到端系统联调 —— τ 闸门数线（每张待测脸的距离落点实时分区）
  useEffect(() => {
    if (step !== 4 || !asset) return;
    const c = sysCanvasRef.current;
    if (!c) return;
    const W = 480;
    const H = 190;
    c.width = W;
    c.height = H;
    const ctx = c.getContext('2d');
    if (!ctx) return;

    const dMin = 0.3;
    const dMax = 1.8;
    const mapX = (d: number) => 34 + ((d - dMin) / (dMax - dMin)) * (W - 54);
    const axisY = 118;

    ctx.fillStyle = darkSlot ? '#11162B' : '#F8FAFC';
    ctx.fillRect(0, 0, W, H);

    // 接受区 / 拒识区底色
    ctx.fillStyle = 'rgba(5, 150, 105, 0.10)';
    ctx.fillRect(mapX(dMin), 26, mapX(tau) - mapX(dMin), axisY - 26 + 24);
    ctx.fillStyle = 'rgba(225, 29, 72, 0.08)';
    ctx.fillRect(mapX(tau), 26, mapX(dMax) - mapX(tau), axisY - 26 + 24);

    // 区域标签
    ctx.font = 'bold 11px sans-serif';
    ctx.fillStyle = '#059669';
    ctx.fillText('接受区 · 判为底库身份', mapX(dMin) + 8, 44);
    ctx.fillStyle = '#E11D48';
    ctx.fillText('拒识区 · Unknown', mapX(tau) + 8, 44);

    // 数线轴与刻度
    ctx.strokeStyle = darkSlot ? 'rgba(226,232,240,0.5)' : 'rgba(30,41,59,0.5)';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(mapX(dMin), axisY);
    ctx.lineTo(mapX(dMax), axisY);
    ctx.stroke();
    ctx.font = '10px monospace';
    ctx.fillStyle = darkSlot ? '#94A3B8' : '#64748B';
    for (let d = 0.4; d <= 1.81; d += 0.2) {
      const x = mapX(d);
      ctx.beginPath();
      ctx.moveTo(x, axisY - 3);
      ctx.lineTo(x, axisY + 3);
      ctx.stroke();
      ctx.fillText(d.toFixed(1), x - 8, axisY + 16);
    }

    // τ 闸门竖线
    const gx = mapX(tau);
    ctx.strokeStyle = '#F59E0B';
    ctx.lineWidth = 2.2;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(gx, 26);
    ctx.lineTo(gx, axisY + 24);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#F59E0B';
    ctx.font = 'bold 11.5px monospace';
    ctx.fillText(`τ=${tau.toFixed(2)}`, gx - 22, 20);

    // 待测脸距离落点（底库 face-0 除外）——四槽交错避免近距标签重叠
    const queries = asset.faces.slice(1);
    queries.forEach((f, qi) => {
      const x = mapX(f.distToRef);
      const accepted = f.distToRef < tau;
      const color = accepted ? '#059669' : '#E11D48';
      const slot = qi % 4;
      const above = slot === 0 || slot === 2;
      const far = slot >= 2;
      const stemLen = far ? 48 : 28;
      const stemTop = above ? axisY - stemLen : axisY + 6;
      const stemBot = above ? axisY - 6 : axisY + stemLen;
      const textY = above ? stemTop - 6 : stemBot + 12;

      ctx.strokeStyle = color;
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.moveTo(x, stemTop);
      ctx.lineTo(x, stemBot);
      ctx.stroke();

      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(x, axisY, 5, 0, Math.PI * 2);
      ctx.fill();

      ctx.font = 'bold 10px sans-serif';
      const tag = `#${qi + 1} d=${f.distToRef.toFixed(2)}`;
      const tw = ctx.measureText(tag).width;
      const lx = Math.max(4, Math.min(W - tw - 4, x - tw / 2));
      ctx.fillText(tag, lx, textY);
    });

    // 底库参考点
    ctx.fillStyle = '#4F46E5';
    ctx.beginPath();
    ctx.arc(mapX(0.3) + 2, axisY, 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.font = '10px sans-serif';
    ctx.fillText('底库 d=0', mapX(0.3) - 4, axisY + 48);
  }, [step, asset, tau, darkSlot]);

  const handleGroupClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const c = detectCanvasRef.current;
    if (!c || !asset) return;
    const rect = c.getBoundingClientRect();
    const clickX = (e.clientX - rect.left) / rect.width;
    const clickY = (e.clientY - rect.top) / rect.height;

    asset.faces.forEach((f, idx) => {
      if (f.sourceKey !== 'group') return;
      const nx1 = f.box_xyxy[0] / f.imageWidth;
      const ny1 = f.box_xyxy[1] / f.imageHeight;
      const nx2 = f.box_xyxy[2] / f.imageWidth;
      const ny2 = f.box_xyxy[3] / f.imageHeight;
      if (clickX >= nx1 && clickX <= nx2 && clickY >= ny1 && clickY <= ny2) {
        setSelectedFaceIdx(idx);
        setPairCells([0, idx]);
      }
    });
  };

  const matrixLabels = useMemo(
    () =>
      (asset?.faces ?? []).map((_f, i) =>
        i === 0 ? '底库 Hopkins' : i === 1 ? '单人待测' : `合影 #${i - 1}`,
      ),
    [asset],
  );

  const pairDist = asset?.distanceMatrix?.[pairCells[0]]?.[pairCells[1]] ?? 0;
  const faceA = asset?.faces?.[pairCells[0]];
  const faceB = asset?.faces?.[pairCells[1]];
  const activeStep = STEPS[step];

  // ===== Phase 4.4：仿射参数分解 / 指纹对比 / 距离分布 / 审计判定 =====
  const affineParams = useMemo(() => {
    if (!selectedFace) return null;
    const [[a, b, c], [d, e, f]] = selectedFace.affineMatrix;
    const sx = Math.hypot(a, d);
    const sy = Math.hypot(b, e);
    const scale = (sx + sy) / 2;
    const theta = (Math.atan2(d, a) * 180) / Math.PI;
    return { scale, theta, tx: c, ty: f };
  }, [selectedFace]);

  const fpPair = useMemo(() => {
    if (!asset) return null;
    const a = asset.faces[pairCells[0]]?.embeddingPreview32;
    const b = asset.faces[pairCells[1]]?.embeddingPreview32;
    if (!a || !b) return null;
    return { a, b };
  }, [asset, pairCells]);

  const pairDistances = useMemo(() => {
    const m = asset?.distanceMatrix;
    if (!m) return [] as number[];
    const out: number[] = [];
    for (let i = 0; i < m.length; i++) {
      for (let j = i + 1; j < m.length; j++) out.push(m[i][j]);
    }
    return out;
  }, [asset]);

  const faceAuditItems: AuditFilterItem[] = useMemo(() => {
    if (!asset) return [];
    return asset.faces.slice(1).map((f, i) => {
      const accepted = f.distToRef < tau;
      return {
        id: String(i + 1),
        label: `待测脸 #${i + 1} · ${f.sourceKey === 'group' ? '合影' : '单人'}`,
        status: accepted ? ('kept' as const) : ('rejected' as const),
        metricText: `d = ${f.distToRef.toFixed(4)}`,
        reason: accepted
          ? `距底库 Hopkins 仅 ${f.distToRef.toFixed(3)} < τ=${tau.toFixed(2)} → 判为同一身份`
          : `距离 ${f.distToRef.toFixed(3)} ≥ τ=${tau.toFixed(2)} → 开集拒识 Unknown`,
      };
    });
  }, [asset, tau]);

  // τ 闸门分镜格：接受 / 拒识 数量（用于迷你柱状预览）
  const gateAcceptCount = faceAuditItems.filter((i) => i.status === 'kept').length;
  const gateRejectCount = faceAuditItems.filter((i) => i.status === 'rejected').length;
  const gateTotal = Math.max(1, gateAcceptCount + gateRejectCount);

  const faceLive: LiveSubstitutionBlock[] = useMemo(() => {
    if (!selectedFace) return [];
    if (step === 0 && isRetinaFocus) {
      return [{
        label: '当前选中人脸的检测结果',
        expression: `box_xyxy = [${selectedFace.box_xyxy.map(Math.round).join(', ')}]`,
        result: `置信度 ${selectedFace.score.toFixed(4)} · ${selectedFace.landmarks5.length} 个关键点`,
      }];
    }
    if (step === 1 && affineParams) {
      return [
        {
          label: `5 点相似变换 M₂ₓ₃ 分解（当前进度 ${(alignProgress * 100).toFixed(0)}%）`,
          expression: `s=${affineParams.scale.toFixed(3)}, θ=${affineParams.theta.toFixed(2)}°, t=(${affineParams.tx.toFixed(1)}, ${affineParams.ty.toFixed(1)})`,
          result: `qₖ = s·R(θ)·pₖ + t → 160×160 模板`,
          verdict: `旋转 ${affineParams.theta.toFixed(1)}° 已被矫正对齐`,
          verdictTone: alignProgress >= 0.98 ? 'success' : 'neutral',
        },
      ];
    }
    if ((step === 2 || step === 3) && fpPair) {
      const diff = Math.sqrt(
        fpPair.a.reduce((s, v, i) => s + (v - fpPair.b![i]) ** 2, 0),
      );
      return [
        {
          label: `‖e₁ − e₂‖₂ vs τ（前 32 维预览 · 实测全 128D）`,
          expression: `√Σ(e₁ᵢ−e₂ᵢ)² = ${diff.toFixed(3)}  vs  τ = ${tau.toFixed(2)}`,
          result: diff < tau ? `< τ → 同一身份 通过` : `≥ τ → 未知 拒识`,
          verdict: `d(实测) = ${pairDist.toFixed(4)}`,
          verdictTone: diff < tau ? 'success' : 'danger',
        },
      ];
    }
    return [
      {
        label: `开集最近邻拒识 · 待测脸 #${selectedFaceIdx}（底库 Hopkins）`,
        expression: `d_min = ‖f(x) − f(g)‖₂ = ${selectedFace.distToRef.toFixed(4)}  vs  τ = ${tau.toFixed(2)}`,
        result:
          selectedFace.distToRef < tau
            ? `< τ → 识别为 Anthony Hopkins`
            : `≥ τ → 判为 Unknown（拒识）`,
        verdict: `接受 ${asset?.faces.slice(1).filter((f) => f.distToRef < tau).length ?? 0} · 拒识 ${asset?.faces.slice(1).filter((f) => f.distToRef >= tau).length ?? 0}`,
        verdictTone: selectedFace.distToRef < tau ? 'success' : 'danger',
      },
    ];
  }, [selectedFace, step, isRetinaFocus, affineParams, alignProgress, fpPair, tau, pairDist, selectedFaceIdx, asset]);

  const handleStepChange = (localIndex: number) => {
    const rawIndex = localIndex + stepOffset;
    if (rawIndex === 1) setIsPlaying(false);
    setStep(rawIndex);
  };

  return (
    <AlgorithmWorkbench
      resourceNotice={<>{imageNotice}{assetNotice}</>}
      title={isRetinaFocus
        ? 'RetinaFace 人脸检测与 5 点相似变换对齐'
        : isFaceNetFocus
          ? 'FaceNet 128D 特征嵌入与欧氏距离拒识'
          : '端到端人脸识别系统：RetinaFace 检测对齐 → FaceNet 度量拒识（含选做联调）'}
      subtitle={isRetinaFocus
        ? '在合影中选择一张人脸，查看检测框和五官关键点，再对照相似变换前后的裁剪。'
        : isFaceNetFocus
          ? '比较归一化嵌入、配对欧氏距离与底库匹配结果，观察阈值变化引起的误识和误拒。'
          : '完整串联上机 6 人脸检测、五官相似变换正面矫正、128D 超球面嵌入、对称欧氏距离阈值判定与选做要求的端到端系统联调输出'}
      engine="L1+L3"
      steps={visibleSteps}
      currentStep={localStep}
      onStepChange={handleStepChange}
      flowchartSlot={
        <AlgorithmFlowchartPanel
          spec={isRetinaFocus ? RETINAFACE_ALIGN_FLOWCHART : isFaceNetFocus ? FACENET_EMBED_FLOWCHART : FACE_FLOWCHART}
          currentStep={localStep}
          onStepChange={handleStepChange}
          liveMetrics={{
            det: selectedFace ? `s=${selectedFace.score.toFixed(2)}` : undefined,
            sim: affineParams ? `θ=${affineParams.theta.toFixed(0)}°` : undefined,
            emb: '128D',
            th: `τ=${tau.toFixed(2)}`,
          }}
        />
      }
      isPlaying={isPlaying}
      onTogglePlay={() => setIsPlaying((p) => !p)}
      speed={speed}
      onSpeedChange={setSpeed}
      enableMacroTour
      defaultInspectorTab={isRetinaFocus ? 'formula' : undefined}
      onReset={() => {
        setIsPlaying(false);
        setTau(asset?.defaultThreshold ?? 0.95);
        setAlignProgress(1.0);
      }}
      toolbarExtra={
        <div className="flex flex-wrap items-center gap-1.5">
          {(asset?.faces ?? []).map((f, idx) => (!isRetinaFocus || f.sourceKey === 'group') && (
            <button
              key={f.id}
              type="button"
              onClick={() => {
                setSelectedFaceIdx(idx);
                setPairCells([0, idx]);
              }}
              className="cursor-pointer rounded-full border px-2.5 py-1 text-xs font-semibold"
              style={
                selectedFaceIdx === idx
                  ? {
                      borderColor: 'var(--accent-primary)',
                      background: 'var(--accent-primary-soft)',
                      color: 'var(--accent-primary)',
                    }
                  : { background: 'var(--bg-surface)', borderColor: 'var(--border-subtle)' }
              }
            >
              {matrixLabels[idx]}
            </button>
          ))}
        </div>
      }
      stageSlot={
        <CanvasViewport
          width={520}
          height={330}
          darkSlot={darkSlot}
          onDarkSlotChange={setDarkSlot}
          enableAutoCanvasProbe={step === 0}
          captionLeft={
            step === 0
              ? isRetinaFocus
                ? '点击合影中的人脸，查看检测置信度、边界框与五官关键点。'
                : '点击合影中任意一张人脸即可选中；绿框=与底库距离 < τ 识别通过，红框=超出阈值判为 Unknown'
              : step === 1
                ? '播放或拖动插值滑块，观察倾斜 5 关键点如何经相似变换对齐至 160×160 标准五官模板'
                : step === 4
                  ? '拖动 τ 闸门观察每张待测脸在数线上的接收/拒识落点实时迁移，下方终端表为完整系统输出'
                  : isFaceNetFocus && step === 2
                    ? '查看 128D 嵌入的二维投影，并选择一张人脸与底库核验。'
                    : '点击距离矩阵任意单元格对比两张人脸裁剪图及其实测 128D 欧氏距离'
          }
          captionRight={isRetinaFocus
            ? selectedFace ? `选中人脸置信度 ${selectedFace.score.toFixed(4)}` : undefined
            : `当前阈值 τ = ${tau.toFixed(2)} · 选中样本 d = ${(selectedFace?.distToRef ?? 0).toFixed(4)}`}
        >
          {step === 0 && (
            <canvas
              ref={detectCanvasRef}
              onClick={handleGroupClick}
              className="max-h-[340px] max-w-full cursor-pointer rounded-lg shadow-md"
            />
          )}

          {step === 1 && selectedFace && (
            <div className="flex flex-wrap items-center justify-center gap-5 py-2">
              <div className="text-center">
                <img
                  src={resolveAssetUrl(selectedFace.rawCropUrl)}
                  alt="矫正前原图裁剪"
                  className="h-36 w-36 rounded-xl border border-slate-500/40 object-cover shadow"
                />
                <div className="mono mt-1.5 text-[11px] text-slate-300">原始检测框裁剪</div>
              </div>

              <div className="text-center">
                <canvas
                  ref={alignCanvasRef}
                  className="h-40 w-40 rounded-xl border border-cyan-500/40 shadow"
                />
                <div className="mono mt-1 text-[11px] text-cyan-300">
                  5 点相似变换进度 {(alignProgress * 100).toFixed(0)}%
                </div>
              </div>

              <div className="text-center">
                <img
                  src={resolveAssetUrl(selectedFace.alignedCropUrl)}
                  alt="对齐后 160x160"
                  className="h-36 w-36 rounded-xl border-2 border-emerald-400/70 object-cover shadow"
                />
                <div className="mono mt-1.5 text-[11px] text-emerald-300">160×160 对齐输入</div>
              </div>
            </div>
          )}

          {step === 2 && (
            <canvas ref={embCanvasRef} className="max-w-full rounded-xl border border-slate-600/30 shadow" />
          )}

          {step === 3 && asset && (
            <div className="w-full rounded-xl bg-white/95 p-3">
              <MatrixHeatmap
                labels={matrixLabels}
                matrix={asset.distanceMatrix}
                mode="distance"
                threshold={tau}
                valueDigits={3}
                selectedCell={pairCells}
                onSelectCell={(r, c) => setPairCells([r, c])}
              />
            </div>
          )}

          {step === 4 && asset && (
            <div className="flex w-full flex-col items-center gap-3 py-1">
              {/* 系统架构数据流 */}
              <div className="flex flex-wrap items-center justify-center gap-1 text-[10.5px] font-semibold">
                {[
                  ['输入图像', '#64748B'],
                  ['RetinaFace 检测', '#06B6D4'],
                  ['5 点仿射对齐', '#38BDF8'],
                  ['FaceNet 128D', '#8B5CF6'],
                  ['图库最近邻', '#4F46E5'],
                  ['τ 闸门', '#F59E0B'],
                  ['身份标签', '#059669'],
                ].map(([name, color], i) => (
                  <span key={name} className="flex items-center gap-1">
                    <span
                      className="rounded-full px-2 py-0.5 text-white"
                      style={{ background: color }}
                    >
                      {name}
                    </span>
                    {i < 6 && <span style={{ color: 'var(--text-muted)' }}>→</span>}
                  </span>
                ))}
              </div>

              <canvas ref={sysCanvasRef} className="max-w-full rounded-xl border border-slate-600/30 shadow" />

              {/* 终端式系统输出表（复现 recognize.py 终端打印） */}
              <div
                className="mono w-full overflow-hidden rounded-xl border text-[11px]"
                style={{ borderColor: 'var(--border-subtle)', background: darkSlot ? '#0B1020' : '#FFFFFF' }}
              >
                <div
                  className="border-b px-2.5 py-1 font-bold"
                  style={{ borderColor: 'var(--border-subtle)', color: darkSlot ? '#94A3B8' : '#64748B' }}
                >
                  $ python recognize.py group.jpg --threshold {tau.toFixed(2)} · 系统终端输出
                </div>
                {asset.faces.slice(1).map((f, qi) => {
                  const accepted = f.distToRef < tau;
                  return (
                    <div
                      key={f.id}
                      className="flex items-center gap-2.5 border-b px-2.5 py-1.5 last:border-b-0"
                      style={{ borderColor: 'var(--border-subtle)' }}
                    >
                      <img
                        src={resolveAssetUrl(f.alignedCropUrl)}
                        alt={f.label}
                        className="h-9 w-9 rounded-md border object-cover"
                        style={{ borderColor: accepted ? '#059669' : '#E11D48' }}
                      />
                      <span className="w-24 truncate" style={{ color: darkSlot ? '#E2E8F0' : '#1E293B' }}>
                        face#{qi + 1} {f.sourceKey === 'group' ? '(合影)' : '(单人)'}
                      </span>
                      <span style={{ color: darkSlot ? '#94A3B8' : '#64748B' }}>
                        conf={f.score.toFixed(4)}
                      </span>
                      <span style={{ color: darkSlot ? '#94A3B8' : '#64748B' }}>
                        dist={f.distToRef.toFixed(4)}
                      </span>
                      <span
                        className="ml-auto flex items-center gap-1 font-bold"
                        style={{ color: accepted ? '#059669' : '#E11D48' }}
                      >
                        {accepted ? <UserCheck className="h-3.5 w-3.5" /> : <UserX className="h-3.5 w-3.5" />}
                        {accepted ? 'Anthony_Hopkins' : 'Unknown'}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </CanvasViewport>
      }
      controlsSlot={
        <>
          <div className="spectral-panel space-y-3 p-3.5 text-xs">
            <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
              {isRetinaFocus ? '关键点与对齐设置' : '开集识别欧氏距离阈值 τ 与配对核验'}
            </div>

            {!isRetinaFocus && <div>
              <div className="mb-1 flex justify-between">
                <span>欧氏距离判定阈值 τ</span>
                <span className="mono font-bold" style={{ color: 'var(--accent-primary)' }}>
                  τ = {tau.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0.4}
                max={1.45}
                step={0.02}
                value={tau}
                onChange={(e) => setTau(Number(e.target.value))}
              />
            </div>}

            {step === 0 && (
              <label className="flex cursor-pointer items-center gap-2">
                <input
                  type="checkbox"
                  checked={showLandmarks}
                  onChange={(e) => setShowLandmarks(e.target.checked)}
                />
                <span>显示 RetinaFace 5 语义关键点（眼/鼻/嘴角）</span>
              </label>
            )}

            {step === 1 && selectedFace && (
              <>
                <div>
                  <div className="mb-1 flex justify-between">
                    <span>手动拖动对齐插值进度</span>
                    <span className="mono font-bold">{(alignProgress * 100).toFixed(0)}%</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.02}
                    value={alignProgress}
                    onChange={(e) => {
                      setIsPlaying(false);
                      setAlignProgress(Number(e.target.value));
                    }}
                  />
                </div>
                <div className="mono grid grid-cols-3 gap-1 text-center text-[11px]">
                  {selectedFace.affineMatrix.flat().map((v, i) => (
                    <div key={i} className="rounded border bg-white py-1 font-semibold" style={{ borderColor: 'var(--border-subtle)' }}>
                      {v.toFixed(3)}
                    </div>
                  ))}
                </div>
              </>
            )}
          </div>

          <ScenarioPresetBar
            presets={isRetinaFocus ? [
              {
                id: 'retina-landmarks',
                label: '查看 5 个关键点',
                observation: '观察合影中人脸框与双眼、鼻尖、嘴角的定位。',
                onApply: () => {
                  handleStepChange(0);
                  setShowLandmarks(true);
                },
              },
              {
                id: 'retina-align',
                label: '比较对齐前后',
                observation: '拖动对齐进度，比较原始人脸裁剪与 160×160 模板中的五官位置。',
                onApply: () => {
                  handleStepChange(1);
                  setAlignProgress(0);
                },
              },
            ] : [
              {
                id: 'loose-gate',
                label: '宽松门禁 τ=1.25',
                badge: '易误识',
                observation:
                  '已将门禁放宽到 1.25：观察到更多待测脸被判为底库身份，陌生人也可能被误识为目标（FAR↑）',
                onApply: () => {
                  setStep(4);
                  setTau(1.25);
                },
              },
              {
                id: 'recommend',
                label: '推荐阈值 τ=0.95',
                badge: '精准',
                observation:
                  '已载入推荐阈值 0.95：准确识别底库本人并拒识陌生人，是样例数据的清水分界点',
                onApply: () => {
                  setStep(4);
                  setTau(0.95);
                },
              },
              {
                id: 'strict-gate',
                label: '严苛门禁 τ=0.65',
                badge: '易误拒',
                observation:
                  '已将门禁收紧到 0.65：观察到本人侧脸或光照变化也可能被误拒为 Unknown（FRR↑）',
                onApply: () => {
                  setStep(4);
                  setTau(0.65);
                },
              },
            ]}
          />
        </>
      }
      analysisSlot={isRetinaFocus ? undefined : (
        <>
          <div className="spectral-panel space-y-3 p-3.5 text-xs">

            {step === 4 && asset && (
              <div className="space-y-2 rounded-xl border bg-white p-2.5" style={{ borderColor: 'var(--border-subtle)' }}>
                <div className="font-semibold" style={{ color: 'var(--text-secondary)' }}>
                  当前 τ={tau.toFixed(2)} 下的系统级统计
                </div>
                <div className="grid grid-cols-2 gap-1.5 text-center">
                  <div className="rounded-lg py-1.5" style={{ background: 'rgba(5,150,105,0.08)' }}>
                    <div className="mono text-lg font-bold" style={{ color: '#059669' }}>
                      {asset.faces.slice(1).filter((f) => f.distToRef < tau).length}
                    </div>
                    <div className="text-[10px]" style={{ color: 'var(--text-muted)' }}>接受为 Hopkins</div>
                  </div>
                  <div className="rounded-lg py-1.5" style={{ background: 'rgba(225,29,72,0.07)' }}>
                    <div className="mono text-lg font-bold" style={{ color: '#E11D48' }}>
                      {asset.faces.slice(1).filter((f) => f.distToRef >= tau).length}
                    </div>
                    <div className="text-[10px]" style={{ color: 'var(--text-muted)' }}>拒识 Unknown</div>
                  </div>
                </div>
                <div className="text-[11px] leading-relaxed" style={{ color: 'var(--text-muted)' }}>
                  τ 越小越严格： Hopkins 待测（d=0.89）也可能被误拒（FRR↑）；τ 越大越宽松：
                  合影陌生人（d≈1.44–1.52）可能被误收（FAR↑）。τ=0.95 是本系统样例数据的清水分界点 ——
                  工程上需用大量同人/异人配对距离分布标定，而非单次演示拍脑袋。
                </div>
              </div>
            )}

            {/* 配对人脸直观对比卡片 */}
            {faceA && faceB && (
              <div className="rounded-xl border bg-white p-2.5" style={{ borderColor: 'var(--border-subtle)' }}>
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <img
                      src={resolveAssetUrl(faceA.alignedCropUrl)}
                      alt={faceA.label}
                      className="h-12 w-12 rounded-lg border object-cover"
                    />
                    <span className="mono text-xs font-bold">VS</span>
                    <img
                      src={resolveAssetUrl(faceB.alignedCropUrl)}
                      alt={faceB.label}
                      className="h-12 w-12 rounded-lg border object-cover"
                    />
                  </div>

                  <div className="text-right">
                    <div className="mono text-xs font-bold">
                      ‖e₁ - e₂‖₂ = {pairDist.toFixed(4)}
                    </div>
                    {pairDist < tau ? (
                      <span
                        className="mt-0.5 inline-flex items-center gap-1 text-[11px] font-bold"
                        style={{ color: 'var(--sem-inlier)' }}
                      >
                        <UserCheck className="h-3.5 w-3.5" /> 判定：同一身份 (&lt; τ)
                      </span>
                    ) : (
                      <span
                        className="mt-0.5 inline-flex items-center gap-1 text-[11px] font-bold"
                        style={{ color: 'var(--sem-outlier)' }}
                      >
                        <UserX className="h-3.5 w-3.5" /> 判定：未知拒识 (≥ τ)
                      </span>
                    )}
                  </div>
                </div>
              </div>
            )}
            {step !== 0 && step !== 1 && fpPair && (
              <div className="rounded-xl border bg-white p-2.5" style={{ borderColor: 'var(--border-subtle)' }}>
                <div className="mb-1.5 text-[11px] font-bold" style={{ color: 'var(--text-secondary)' }}>
                  FaceNet 128D 特征指纹对比（前 32 维）· 逐维 ‖Δ‖
                </div>
                <PairFingerprint a={fpPair.a} b={fpPair.b} />
                <div className="mono mt-1.5 text-[10.5px]" style={{ color: 'var(--text-muted)' }}>
                  {matrixLabels[pairCells[0]]} vs {matrixLabels[pairCells[1]]} · 绿=正分量 · 靛=负分量
                </div>
              </div>
            )}

            {(step === 3 || step === 4) && asset && (
              <div className="rounded-xl border bg-white p-2.5" style={{ borderColor: 'var(--border-subtle)' }}>
                <div className="mb-1 flex items-center justify-between">
                  <span className="text-[11px] font-bold" style={{ color: 'var(--text-secondary)' }}>
                    全部配对距离分布（拖动直方图移动 τ）
                  </span>
                  <span className="mono text-[11px]" style={{ color: 'var(--accent-primary)' }}>
                    τ={tau.toFixed(2)}
                  </span>
                </div>
                <DistHistogram values={pairDistances} tau={tau} onTau={(t) => setTau(Number(t.toFixed(2)))} />
                <div className="mt-1 flex justify-between text-[10px]" style={{ color: 'var(--text-muted)' }}>
                  <span style={{ color: '#059669' }}>左：同人/通过</span>
                  <span style={{ color: '#E11D48' }}>右：异人/拒识</span>
                </div>
              </div>
            )}

            {faceAuditItems.length > 0 && (
              <AuditFilterPanel
                title={`图库最近邻 · τ=${tau.toFixed(2)} 判定审计`}
                items={faceAuditItems}
                selectedId={selectedFaceIdx > 0 ? String(selectedFaceIdx) : null}
                onSelect={(id) => {
                  if (id == null) return;
                  const idx = Number(id);
                  setSelectedFaceIdx(idx);
                  setPairCells([0, idx]);
                }}
                maxHeightClass="max-h-52"
              />
            )}
          </div>
        </>
      )}
      formulaSlot={
        <FormulaCodeCard
          title={activeStep.formulaTitle ?? activeStep.title}
          description={activeStep.summary}
          formula={activeStep.formulaLatex ?? ''}
          pseudoCode={activeStep.pseudoCode}
          highlightLines={activeStep.highlightLines}
          liveSubstitution={faceLive}
        />
      }
      insightSlot={
        <div className="spectral-panel space-y-2.5 p-3.5 text-xs leading-relaxed">
          <div className="font-bold" style={{ color: 'var(--text-primary)' }}>
            {isRetinaFocus ? '检测与对齐观察要点' : '开集识别原理与观察要点'}
          </div>
          <div style={{ color: 'var(--text-secondary)' }}>
            {isRetinaFocus
              ? 'RetinaFace 同时预测人脸边界框与双眼、鼻尖、两侧嘴角的位置。点击人脸查看检测置信度，再对照人脸框内的五官分布。'
              : isFaceNetFocus
                ? 'FaceNet 将对齐人脸映射到 L2 单位超球面的 128D 嵌入。同一身份的样本通常比不同身份的样本更接近。'
                : 'RetinaFace 同步回归人脸框与 5 关键点；相似变换把倾斜五官对齐到 160×160 正面模板；FaceNet 将人脸映射到 L2 单位超球面的 128D 嵌入，同一身份特征聚拢。'}
          </div>
          <div style={{ color: 'var(--text-secondary)' }}>
            {isRetinaFocus
              ? '相似变换用同一旋转、尺度和平移将五官对齐到 160×160 正面模板。对比插值过程中的五个点与模板靶点。'
              : '最近邻距离 d 与阈值 τ 比较：d < τ 判为底库身份，否则拒识 Unknown。τ 越小越严格（FRR↑），越大越宽松（FAR↑），需用同人/异人距离分布标定。'}
          </div>
          <div
            className="mono rounded-md px-2 py-1.5 text-[11px]"
            style={{ background: 'var(--bg-surface-alt)', color: 'var(--text-muted)' }}
          >
            {isRetinaFocus
              ? `合影检出 ${(asset?.faces ?? []).filter((f) => f.sourceKey === 'group').length} 张人脸 · 每张 5 个关键点`
              : `当前 τ=${tau.toFixed(2)} · 接受 ${gateAcceptCount} · 拒识 ${gateRejectCount}`}
          </div>
        </div>
      }
      stageFooterSlot={
        <ProcessFlowStrip
          title={isRetinaFocus ? 'RetinaFace 检测与对齐流程' : isFaceNetFocus ? 'FaceNet 嵌入与距离拒识流程' : '人脸识别分镜胶片带：检测 → 对齐 → 嵌入 → 最近邻 → τ 闸门'}
          compact
          currentStep={localStep}
          onStepSelect={handleStepChange}
          nodes={[
            {
              id: 'detect',
              title: 'RetinaFace 检测',
              inputLabel: 'group.jpg',
              outputLabel: `${(asset?.faces ?? []).filter((f) => f.sourceKey === 'group').length} 张人脸 + 5 点`,
              thumbnailUrl: resolveAssetUrl('data/m5-face/group_clean.jpg'),
            },
            {
              id: 'align',
              title: '5 点仿射对齐',
              inputLabel: '倾斜五官',
              outputLabel: affineParams ? `θ=${affineParams.theta.toFixed(0)}°` : '160×160',
              thumbnailUrl: selectedFace ? resolveAssetUrl(selectedFace.alignedCropUrl) : '',
            },
            {
              id: 'embed',
              title: 'FaceNet 嵌入',
              inputLabel: '对齐脸 160²',
              outputLabel: '128D',
              thumbnailUrl: selectedFace ? resolveAssetUrl(selectedFace.alignedCropUrl) : '',
            },
            {
              id: 'nn',
              title: '图库最近邻',
              inputLabel: 'd=‖e−e_ref‖₂',
              outputLabel: `d=${(selectedFace?.distToRef ?? 0).toFixed(3)}`,
              thumbnailUrl: asset?.faces[0] ? resolveAssetUrl(asset.faces[0].alignedCropUrl) : '',
            },
            {
              id: 'gate',
              title: 'τ 闸门',
              inputLabel: `τ=${tau.toFixed(2)}`,
              outputLabel: `${gateAcceptCount} 接受 / ${gateRejectCount} 拒`,
              previewNode: (
                <div className="flex h-full w-full items-end justify-center gap-3 pb-1">
                  <div className="flex flex-col items-center gap-0.5">
                    <div
                      className="w-4 rounded-t"
                      style={{
                        height: `${Math.max(4, (gateAcceptCount / gateTotal) * 34)}px`,
                        background: 'var(--sem-inlier)',
                      }}
                    />
                    <span className="mono text-[9px]" style={{ color: 'var(--sem-inlier)' }}>
                      {gateAcceptCount}
                    </span>
                  </div>
                  <div className="flex flex-col items-center gap-0.5">
                    <div
                      className="w-4 rounded-t"
                      style={{
                        height: `${Math.max(4, (gateRejectCount / gateTotal) * 34)}px`,
                        background: 'var(--sem-outlier)',
                      }}
                    />
                    <span className="mono text-[9px]" style={{ color: 'var(--sem-outlier)' }}>
                      {gateRejectCount}
                    </span>
                  </div>
                </div>
              ),
            },
          ].slice(stepOffset, stepOffset + visibleSteps.length)}
        />
      }
    />
  );
};

export default FaceRecognitionLab;
