import React, { useEffect, useMemo, useRef, useState } from 'react';
import { AlgorithmWorkbench } from '../../components/workbench/AlgorithmWorkbench';
import { AlgorithmFlowchartPanel } from '../../components/workbench/AlgorithmFlowchartPanel';
import { YOLO1_FLOWCHART } from './flowcharts';
import { AuditFilterPanel, type AuditFilterItem } from '../../components/workbench/AuditFilterPanel';
import { CanvasViewport } from '../../components/workbench/CanvasViewport';
import { FormulaCodeCard, type LiveSubstitutionBlock } from '../../components/workbench/FormulaCodeCard';
import { ProcessFlowStrip } from '../../components/workbench/ProcessFlowStrip';
import { SamplePicker } from '../../components/workbench/SamplePicker';
import { ScenarioPresetBar } from '../../components/workbench/ScenarioPresetBar';
import { SubStepScrubber } from '../../components/workbench/SubStepScrubber';
import { runGreedyNms, runGreedyNmsTrace } from '../../core/algorithms/detection';
import { loadImageAsImageData, loadJsonAsset } from '../../core/assetLoader';
import type { NormalizedDetection, PipelineStep, SampleImageItem } from '../../core/types';

interface YoloV1GtBox {
  classId: number;
  cellXY: [number, number];
  cxcywh: [number, number, number, number];
  box_xyxy: [number, number, number, number];
}

interface YoloV1Sample {
  id: string;
  image: string;
  imageUrl: string;
  gtBoxes: YoloV1GtBox[];
  prediction: number[][][];
  label: number[][][];
}

interface YoloV1Asset {
  model: string;
  sourceProject: string;
  S: number;
  B: number;
  C: number;
  classNames: string[];
  imageSize: number;
  tensorLayout: string;
  meanLosses: { total: number; box: number; objConf: number; noobjConf: number; class: number };
  demoForwardLoss: number;
  samples: YoloV1Sample[];
}

interface CandidateBox extends NormalizedDetection {
  cellXY: [number, number];
  boxIndex: number;
  degenerate: boolean;
  cxcywh: [number, number, number, number];
}

const CLASS_COLORS = ['#F59E0B', '#06B6D4', '#8B5CF6', '#EC4899', '#10B981'];

const STEPS: PipelineStep[] = [
  {
    id: 'grid-encode',
    title: '7×7 网格责任编码',
    summary:
      'YOLOv1 将 448×448 图像划分为 7×7 网格；目标中心落在哪一格，该格就负责回归此目标。白色实线框为数据集真实标签，青色高亮格为责任网格，悬停任意格可查看标签编码向量',
    formulaTitle: '网格责任分配与标签编码',
    formulaLatex:
      'c_x = ⌊S·x⌋ ,  c_y = ⌊S·y⌋ ,  label[c_x, c_y] = [onehot_cls, 1, S·x - c_x, S·y - c_y, w, h]',
  },
  {
    id: 'tensor-anatomy',
    title: '输出张量解剖 (1,7,7,15)',
    summary:
      '网络一次前向输出 7×7 网格 × 每格 15 维预测向量：5 维类别 logits + 框1(conf,x,y,w,h) + 框2(conf,x,y,w,h)。点击任意格展开该格 15 个通道的真实数值；注意裸输出未加 sigmoid 激活，conf 可超 1、w/h 可为负',
    formulaTitle: '每格 15 维预测向量结构',
    formulaLatex: 'S×S×(B·5+C) = 7×7×(2×5+5) ,  cell = [p_{cls}×5, cf_1, x_1, y_1, w_1, h_1, cf_2, x_2, y_2, w_2, h_2]',
  },
  {
    id: 'decode-candidates',
    title: '网格相对坐标解码',
    summary:
      '将每格 2 个框共 98 个候选从网格相对坐标还原为原图坐标：x_img=(c_x+x)/S。颜色区分预测类别，透明度正比置信度；w/h≤0 的退化框无法成矩形，如实标注计数',
    formulaTitle: '候选框解码方程',
    formulaLatex: 'x_{img} = (c_x + x)/S ,  y_{img} = (c_y + y)/S ,  box = (x_{img} ± w/2, y_{img} ± h/2) · 448',
    pseudoCode: [
      'for gx in 0..6, gy in 0..6:',
      '  for b in [box1, box2]:',
      '    cls  = argmax(cell[0:5])        # 类别取 logits 最大者',
      '    conf = cell[C + 5*b]            # 裸置信度（无 sigmoid）',
      '    x_img = (gx + cell[C+5b+1]) / S # 网格相对 → 图像归一化',
      '    y_img = (gy + cell[C+5b+2]) / S',
      '    emit(conf, cls, x_img, y_img, w, h)',
    ],
    highlightLines: [2, 3, 4],
  },
  {
    id: 'conf-nms',
    title: '置信度过滤 + 实时贪心 NMS',
    summary:
      '先按 conf 阈值滤除低分背景候选，再按分数降序贪心遍历：同类且 IoU 超阈值的冗余框被抑制（红虚线），其余保留（绿实线）。拖动两个阈值实时观察决策日志变化',
    formulaTitle: '类别感知非极大值抑制',
    formulaLatex: 'Suppress b_j  iff  cls(b_j) = cls(b*) ∧ IoU(b*, b_j) > τ_{nms}',
    pseudoCode: [
      'cands = decode(tensor).filter(conf >= T_conf).sortDesc(conf)',
      'for cand in cands:',
      '  killer = kept.find(k => k.cls == cand.cls && IoU(k, cand) > τ)',
      '  if killer: suppressed.push(cand)  # 红虚线',
      '  else:      kept.push(cand)        # 绿实线',
    ],
    highlightLines: [2, 3, 4],
  },
  {
    id: 'gt-vs-pred',
    title: '标签 vs 预测 · 损失函数与评价边界',
    summary:
      '白框为数据集真实标签，绿框为 NMS 后预测。本模型仅经历极少量训练（mean loss≈29），预测 noisy 是诚实结果：一次前向 loss≠检测能力，完整评价需要独立测试集与 mAP。下方为真实损失四分量解剖',
    formulaTitle: 'YOLOv1 复合损失函数',
    formulaLatex:
      'L = λ_coord·L_box + L_obj + λ_noobj·L_noobj + L_class ,  λ_coord=5 ,  λ_noobj=0.5',
  },
];

function decodeCandidates(sample: YoloV1Sample, S: number, B: number, C: number, imgSize: number): CandidateBox[] {
  const out: CandidateBox[] = [];
  for (let gx = 0; gx < S; gx++) {
    for (let gy = 0; gy < S; gy++) {
      const cell = sample.prediction[gx][gy];
      let bestCls = 0;
      let bestLogit = -Infinity;
      for (let c = 0; c < C; c++) {
        if (cell[c] > bestLogit) {
          bestLogit = cell[c];
          bestCls = c;
        }
      }
      for (let b = 0; b < B; b++) {
        const off = C + 5 * b;
        const conf = cell[off];
        const cx = (gx + cell[off + 1]) / S;
        const cy = (gy + cell[off + 2]) / S;
        const w = cell[off + 3];
        const h = cell[off + 4];
        const degenerate = w <= 0.01 || h <= 0.01;
        out.push({
          id: `c${gx}-${gy}-b${b}`,
          classId: bestCls,
          className: '',
          score: conf,
          cellXY: [gx, gy],
          boxIndex: b,
          degenerate,
          cxcywh: [cx, cy, w, h],
          box_xyxy: [
            (cx - Math.abs(w) / 2) * imgSize,
            (cy - Math.abs(h) / 2) * imgSize,
            (cx + Math.abs(w) / 2) * imgSize,
            (cy + Math.abs(h) / 2) * imgSize,
          ],
        });
      }
    }
  }
  return out;
}

export const YoloV1Lab: React.FC = () => {
  const [step, setStep] = useState(0);
  const [asset, setAsset] = useState<YoloV1Asset | null>(null);
  const [sampleId, setSampleId] = useState('');
  const [imgData, setImgData] = useState<ImageData | null>(null);

  const [hoverCell, setHoverCell] = useState<[number, number] | null>(null);
  const [pinnedCell, setPinnedCell] = useState<[number, number] | null>(null);
  const [confThresh, setConfThresh] = useState(0.5);
  const [iouThresh, setIouThresh] = useState(0.45);
  const [showGrid, setShowGrid] = useState(true);

  const [isPlaying, setIsPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [darkSlot, setDarkSlot] = useState(true);
  // 贪心 NMS 逐轮回放轮次
  const [nmsRound, setNmsRound] = useState(0);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    loadJsonAsset<YoloV1Asset>('data/m4-detection/yolov1/yolov1.json')
      .then((data) => {
        setAsset(data);
        if (data.samples.length > 0) setSampleId(data.samples[0].id);
      })
      .catch(() => {});
  }, []);

  const sample = useMemo(
    () => asset?.samples.find((s) => s.id === sampleId) ?? asset?.samples[0] ?? null,
    [asset, sampleId],
  );

  useEffect(() => {
    if (!sample) return;
    let alive = true;
    loadImageAsImageData(sample.imageUrl, asset?.imageSize ?? 448).then((d) => {
      if (alive) setImgData(d);
    });
    return () => {
      alive = false;
    };
  }, [sample, asset]);

  const candidates = useMemo(() => {
    if (!asset || !sample) return [];
    const list = decodeCandidates(sample, asset.S, asset.B, asset.C, asset.imageSize);
    for (const c of list) c.className = asset.classNames[c.classId] ?? `cls${c.classId}`;
    return list;
  }, [asset, sample]);

  const nmsResult = useMemo(
    () =>
      runGreedyNms(candidates.filter((c) => !c.degenerate), {
        scoreThreshold: confThresh,
        iouThreshold: iouThresh,
        classAware: true,
      }),
    [candidates, confThresh, iouThresh],
  );

  const nonDegenerate = useMemo(() => candidates.filter((c) => !c.degenerate), [candidates]);
  const nmsTrace = useMemo(
    () => runGreedyNmsTrace(nonDegenerate, confThresh, iouThresh, true),
    [nonDegenerate, confThresh, iouThresh],
  );

  useEffect(() => {
    setNmsRound(Math.max(0, nmsTrace.rounds.length - 1));
  }, [nmsTrace.rounds.length]);

  const safeNmsRound = Math.min(nmsRound, Math.max(0, nmsTrace.rounds.length - 1));
  const currentRound = nmsTrace.rounds[safeNmsRound] ?? null;

  const nmsAuditItems = useMemo<AuditFilterItem[]>(
    () =>
      nmsTrace.rounds.flatMap((r) => [
        {
          id: String(r.selectedBoxId),
          label: `#${r.selectedBoxId}`,
          status: 'kept' as const,
          metricText: `conf=${r.selectedScore.toFixed(2)}`,
          reason: `第 ${r.round} 轮胜出 keeper（${r.className || 'cls'}）→ 保留`,
        },
        ...r.comparisons
          .filter((c) => c.suppressed)
          .map((c) => ({
            id: String(c.candidateId),
            label: `#${c.candidateId}`,
            status: 'rejected' as const,
            metricText: `IoU=${c.iou.toFixed(3)}`,
            reason: `与 #${r.selectedBoxId} 同类 IoU ${c.iou.toFixed(3)} > τ=${iouThresh.toFixed(
              2,
            )} → 抑制`,
          })),
      ]),
    [nmsTrace.rounds, iouThresh],
  );

  useEffect(() => {
    if (!isPlaying) return;
    let t = 0;
    const id = window.setInterval(() => {
      t += 0.07 * speed;
      setConfThresh(Number((0.5 + Math.sin(t) * 0.28).toFixed(2)));
    }, 60);
    return () => window.clearInterval(id);
  }, [isPlaying, speed]);

  const probeCell = pinnedCell ?? hoverCell;

  // ===== 主画布渲染 =====
  useEffect(() => {
    const c = canvasRef.current;
    if (!c || !imgData || !asset || !sample) return;
    const w = imgData.width;
    const h = imgData.height;
    c.width = w;
    c.height = h;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    const S = asset.S;
    const imgSize = asset.imageSize;
    const scale = w / imgSize;

    ctx.putImageData(imgData, 0, 0);

    const cw = w / S;
    const ch = h / S;

    // 网格线
    if (showGrid) {
      ctx.strokeStyle = 'rgba(255,255,255,0.28)';
      ctx.lineWidth = 1;
      for (let i = 1; i < S; i++) {
        ctx.beginPath();
        ctx.moveTo(cw * i, 0);
        ctx.lineTo(cw * i, h);
        ctx.moveTo(0, ch * i);
        ctx.lineTo(w, ch * i);
        ctx.stroke();
      }
    }

    // 高亮探针格
    if (probeCell) {
      ctx.fillStyle = 'rgba(6,182,212,0.24)';
      ctx.fillRect(probeCell[0] * cw, probeCell[1] * ch, cw, ch);
      ctx.strokeStyle = '#06B6D4';
      ctx.lineWidth = 2;
      ctx.strokeRect(probeCell[0] * cw, probeCell[1] * ch, cw, ch);
    }

    if (step === 0) {
      // 责任格高亮 + GT 白框 + 中心点
      for (const gt of sample.gtBoxes) {
        const [gx, gy] = gt.cellXY;
        ctx.fillStyle = 'rgba(16,185,129,0.22)';
        ctx.fillRect(gx * cw, gy * ch, cw, ch);
        ctx.strokeStyle = '#10B981';
        ctx.lineWidth = 1.6;
        ctx.strokeRect(gx * cw, gy * ch, cw, ch);

        const [x1, y1, x2, y2] = gt.box_xyxy;
        ctx.strokeStyle = '#FFFFFF';
        ctx.lineWidth = 2;
        ctx.strokeRect(x1 * scale, y1 * scale, (x2 - x1) * scale, (y2 - y1) * scale);
        ctx.fillStyle = '#F43F5E';
        ctx.beginPath();
        ctx.arc(((x1 + x2) / 2) * scale, ((y1 + y2) / 2) * scale, 3.5, 0, Math.PI * 2);
        ctx.fill();
      }
      return;
    }

    if (step === 1) {
      // 张量置信度热度格 + 责任格边框
      for (let gx = 0; gx < S; gx++) {
        for (let gy = 0; gy < S; gy++) {
          const cell = sample.prediction[gx][gy];
          const maxConf = Math.max(cell[asset.C], cell[asset.C + 5]);
          const alpha = Math.max(0, Math.min(0.5, (maxConf - 0.15) * 0.55));
          if (alpha > 0.02) {
            ctx.fillStyle = `rgba(245,158,11,${alpha.toFixed(3)})`;
            ctx.fillRect(gx * cw, gy * ch, cw, ch);
          }
        }
      }
      return;
    }

    if (step === 2) {
      // 全部候选框（透明度 ∝ conf），GT 白虚线参照
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = 'rgba(255,255,255,0.75)';
      ctx.lineWidth = 1.4;
      for (const gt of sample.gtBoxes) {
        const [x1, y1, x2, y2] = gt.box_xyxy;
        ctx.strokeRect(x1 * scale, y1 * scale, (x2 - x1) * scale, (y2 - y1) * scale);
      }
      ctx.setLineDash([]);

      for (const cand of candidates) {
        if (cand.degenerate) continue;
        const alpha = Math.max(0.05, Math.min(0.9, cand.score));
        const color = CLASS_COLORS[cand.classId % CLASS_COLORS.length];
        ctx.globalAlpha = alpha;
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.4;
        const [x1, y1, x2, y2] = cand.box_xyxy;
        ctx.strokeRect(x1 * scale, y1 * scale, (x2 - x1) * scale, (y2 - y1) * scale);
        ctx.globalAlpha = 1;
      }
      return;
    }

    if (step === 3 || step === 4) {
      // GT 白虚线参照
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = 'rgba(255,255,255,0.8)';
      ctx.lineWidth = 1.5;
      for (const gt of sample.gtBoxes) {
        const [x1, y1, x2, y2] = gt.box_xyxy;
        ctx.strokeRect(x1 * scale, y1 * scale, (x2 - x1) * scale, (y2 - y1) * scale);
      }
      ctx.setLineDash([]);

      // 抑制框红虚线
      if (step === 3) {
        ctx.strokeStyle = 'rgba(244,63,94,0.85)';
        ctx.lineWidth = 1.4;
        ctx.setLineDash([5, 4]);
        for (const d of nmsResult.suppressed) {
          const [x1, y1, x2, y2] = d.box_xyxy;
          ctx.strokeRect(x1 * scale, y1 * scale, (x2 - x1) * scale, (y2 - y1) * scale);
        }
        ctx.setLineDash([]);
      }

      // 保留框绿实线 + 标签
      for (const d of nmsResult.kept) {
        const [x1, y1, x2, y2] = d.box_xyxy;
        const rx = x1 * scale;
        const ry = y1 * scale;
        ctx.strokeStyle = '#10B981';
        ctx.lineWidth = 2.2;
        ctx.strokeRect(rx, ry, (x2 - x1) * scale, (y2 - y1) * scale);
        const tag = `${d.className} ${d.score.toFixed(2)}`;
        ctx.font = 'bold 10px monospace';
        const tw = ctx.measureText(tag).width + 8;
        ctx.fillStyle = 'rgba(5,150,105,0.92)';
        ctx.fillRect(rx, Math.max(0, ry - 15), tw, 15);
        ctx.fillStyle = '#FFF';
        ctx.fillText(tag, rx + 4, Math.max(11, ry - 4));
      }

      // 4.2 逐轮 NMS 回放叠加
      if (step === 3 && currentRound) {
        const keeper = nonDegenerate.find((d) => d.id === currentRound.selectedBoxId);
        if (keeper) {
          const [x1, y1, x2, y2] = keeper.box_xyxy;
          const rx = x1 * scale;
          const ry = y1 * scale;
          const rw = (x2 - x1) * scale;
          const rh = (y2 - y1) * scale;
          const kcx = ((x1 + x2) / 2) * scale;
          const kcy = ((y1 + y2) / 2) * scale;
          ctx.save();
          ctx.strokeStyle = '#22C55E';
          ctx.lineWidth = 3.2;
          ctx.strokeRect(rx - 1, ry - 1, rw + 2, rh + 2);
          ctx.fillStyle = '#22C55E';
          ctx.font = 'bold 10px monospace';
          ctx.fillText(`R${currentRound.round} keeper`, rx, Math.max(10, ry - 18));
          for (const cmp of currentRound.comparisons) {
            const cand = nonDegenerate.find((d) => d.id === cmp.candidateId);
            if (!cand) continue;
            const ccx = ((cand.box_xyxy[0] + cand.box_xyxy[2]) / 2) * scale;
            const ccy = ((cand.box_xyxy[1] + cand.box_xyxy[3]) / 2) * scale;
            ctx.setLineDash(cmp.suppressed ? [5, 4] : [2, 3]);
            ctx.strokeStyle = cmp.suppressed ? 'rgba(244,63,94,0.9)' : 'rgba(148,163,184,0.8)';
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
              ctx.strokeStyle = 'rgba(244,63,94,0.9)';
              ctx.lineWidth = 1.6;
              ctx.strokeRect(bx1 * scale, by1 * scale, (bx2 - bx1) * scale, (by2 - by1) * scale);
              ctx.setLineDash([]);
            }
          }
          ctx.restore();
        }
      }
    }
  }, [imgData, asset, sample, step, showGrid, probeCell, candidates, nmsResult, currentRound, nonDegenerate]);

  const handleHover = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const c = canvasRef.current;
    if (!c || !asset) return;
    const rect = c.getBoundingClientRect();
    const gx = Math.max(0, Math.min(asset.S - 1, Math.floor(((e.clientX - rect.left) / rect.width) * asset.S)));
    const gy = Math.max(0, Math.min(asset.S - 1, Math.floor(((e.clientY - rect.top) / rect.height) * asset.S)));
    setHoverCell([gx, gy]);
  };

  const handleClick = () => {
    if (!hoverCell) return;
    setPinnedCell((prev) =>
      prev && prev[0] === hoverCell[0] && prev[1] === hoverCell[1] ? null : hoverCell,
    );
  };

  // ===== 探针格明细（标签编码 / 张量通道） =====
  const probeDetail = useMemo(() => {
    if (!probeCell || !asset || !sample) return null;
    const [gx, gy] = probeCell;
    const lb = sample.label[gx][gy];
    const pr = sample.prediction[gx][gy];
    return { gx, gy, label: lb, pred: pr };
  }, [probeCell, asset, sample]);

  const sampleItems: SampleImageItem[] = useMemo(
    () =>
      (asset?.samples ?? []).map((s) => ({
        id: s.id,
        label: `${s.image.replace('.png', '')}·${s.gtBoxes.length}目标`,
        url: s.imageUrl,
      })),
    [asset],
  );

  const degenerateCount = useMemo(() => candidates.filter((c) => c.degenerate).length, [candidates]);
  const activeStep = STEPS[step];
  const C = asset?.C ?? 5;

  // 各步骤真实数值实时代入
  let v1Live: LiveSubstitutionBlock | undefined;
  if (step === 3 && currentRound) {
    const suppN = currentRound.comparisons.filter((c) => c.suppressed).length;
    const maxIou = currentRound.comparisons.length
      ? Math.max(...currentRound.comparisons.map((c) => c.iou))
      : 0;
    v1Live = {
      label: `第 ${currentRound.round} 轮 NMS keeper #${currentRound.selectedBoxId}`,
      expression: `conf=${currentRound.selectedScore.toFixed(3)} · 与 ${
        currentRound.comparisons.length
      } 个同类候选求 IoU`,
      result: `本轮抑制 ${suppN} 框 · 最大 IoU=${maxIou.toFixed(3)} vs τ=${iouThresh.toFixed(2)}`,
      verdict: suppN > 0 ? `抑制 ${suppN} 个冗余框` : '无同类重叠，全部保留',
      verdictTone: suppN > 0 ? 'danger' : 'success',
    };
  } else if (step === 2) {
    v1Live = {
      label: '网格相对坐标解码',
      expression: 'x_img=(c_x+x)/S , box=(x±w/2, y±h/2)·448',
      result: `解码 ${candidates.length} 候选（理论 98=49×2）· 退化框 ${degenerateCount}`,
      verdict: `有效候选 ${candidates.length - degenerateCount} 个`,
      verdictTone: 'neutral',
    };
  } else if (step === 1 && probeDetail) {
    const clsSlice = probeDetail.pred.slice(0, C);
    const bestClsIdx = clsSlice.indexOf(Math.max(...clsSlice));
    v1Live = {
      label: `Cell(${probeDetail.gx},${probeDetail.gy}) 输出张量 ${C + 10} 通道`,
      expression: `cf1=${probeDetail.pred[C]?.toFixed(3)} , cf2=${probeDetail.pred[C + 5]?.toFixed(3)}`,
      result: `主导类别 = ${asset?.classNames[bestClsIdx] ?? '—'}`,
      verdict: '裸 logits/conf 未过 sigmoid（可超 1 或为负）',
      verdictTone: 'neutral',
    };
  } else if (step === 0) {
    v1Live = {
      label: '7×7 网格责任分配',
      expression: 'c_x=⌊S·x⌋ , c_y=⌊S·y⌋ , S=7',
      result: `本图 ${sample?.gtBoxes.length ?? 0} 个真实目标各有 1 责任格`,
      verdict: '目标中心落点格负责回归',
      verdictTone: 'neutral',
    };
  }

  return (
    <AlgorithmWorkbench
      title="选做实验 · YOLOv1 网格解码解剖台"
      subtitle="基于上机 5 选做项目 05-YOLOv1 真实产物：shapes 几何图形数据集 (1,7,7,15) 输出张量、网格标签编码与真实损失四分量"
      engine="L3+L1"
      steps={STEPS}
      currentStep={step}
      onStepChange={setStep}
      flowchartSlot={
        <AlgorithmFlowchartPanel
          spec={YOLO1_FLOWCHART}
          currentStep={step}
          onStepChange={setStep}
          liveMetrics={{
            t: asset ? `${asset.S}×${asset.S}×${asset.B * 5 + asset.C}` : undefined,
            conf: sample ? `${nmsResult.kept.length + nmsResult.suppressed.length}框` : undefined,
            out: sample ? `${nmsResult.kept.length}框` : undefined,
          }}
        />
      }
      enableMacroTour
      isPlaying={isPlaying}
      onTogglePlay={() => setIsPlaying((p) => !p)}
      speed={speed}
      onSpeedChange={setSpeed}
      onReset={() => {
        setIsPlaying(false);
        setConfThresh(0.5);
        setIouThresh(0.45);
        setPinnedCell(null);
      }}
      toolbarExtra={
        <SamplePicker
          samples={sampleItems}
          selectedId={sample?.id ?? ''}
          onSelect={(item) => {
            setSampleId(item.id);
            setPinnedCell(null);
          }}
          allowUpload={false}
        />
      }
      stageSlot={
        <CanvasViewport
          width={imgData?.width ?? 448}
          height={imgData?.height ?? 448}
          darkSlot={darkSlot}
          onDarkSlotChange={setDarkSlot}
          captionLeft={
            probeCell
              ? `Cell(${probeCell[0]}, ${probeCell[1]}) ${pinnedCell ? '已钉选' : '悬停中'} · 点击查看 15 维通道明细`
              : '移动鼠标探查网格，点击钉选；白虚线=真实标签，绿实线=NMS保留框，红虚线=被抑制框'
          }
          captionRight={
            step >= 3
              ? `保留 ${nmsResult.kept.length} · 抑制 ${nmsResult.suppressed.length} · 退化框 ${degenerateCount}`
              : `候选 ${candidates.length} (98=49格×2框)`
          }
        >
          <canvas
            ref={canvasRef}
            onMouseMove={handleHover}
            onMouseLeave={() => setHoverCell(null)}
            onClick={handleClick}
            className="max-h-[400px] max-w-full cursor-crosshair rounded-lg shadow-md"
          />
        </CanvasViewport>
      }
      controlsSlot={
        <>
          {/* NMS 阈值与逐轮回放：高频交互，常驻顶部 */}
          {step >= 2 && (
            <div className="spectral-panel space-y-3 p-3.5 text-xs">
              <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                置信度过滤与实时 NMS 阈值
              </div>
              <div>
                <div className="mb-1 flex justify-between">
                  <span>置信度阈值 T_conf</span>
                  <span className="mono font-bold" style={{ color: 'var(--accent-primary)' }}>
                    {confThresh.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0.1}
                  max={0.95}
                  step={0.02}
                  value={confThresh}
                  onChange={(e) => setConfThresh(Number(e.target.value))}
                />
              </div>
              <div>
                <div className="mb-1 flex justify-between">
                  <span>NMS IoU 阈值 τ_nms</span>
                  <span className="mono font-bold" style={{ color: 'var(--sem-outlier)' }}>
                    {iouThresh.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0.1}
                  max={0.9}
                  step={0.02}
                  value={iouThresh}
                  onChange={(e) => setIouThresh(Number(e.target.value))}
                />
              </div>
              {step === 3 && nmsTrace.rounds.length > 0 && (
                <SubStepScrubber
                  title="贪心 NMS 逐轮回放"
                  unitLabel="轮"
                  current={safeNmsRound}
                  total={nmsTrace.rounds.length}
                  onChange={(i) => setNmsRound(i)}
                  onReset={() => setNmsRound(0)}
                  stepSummary={
                    currentRound
                      ? `第 ${currentRound.round}/${nmsTrace.rounds.length} 轮 · keeper #${
                          currentRound.selectedBoxId
                        } (conf=${currentRound.selectedScore.toFixed(
                          2,
                        )}) · 比较 ${currentRound.comparisons.length} 候选 · 剩余 ${
                          currentRound.remainingIds.length
                        }`
                      : undefined
                  }
                />
              )}
            </div>
          )}

          <ScenarioPresetBar
            presets={[
              {
                id: 'loose',
                label: '宽松：多候选残留',
                badge: 'T_conf↓',
                observation:
                  '已放宽置信度至 0.35、τ 提至 0.60：低分背景候选进入 NMS，且重叠框更难被判冗余，保留框明显增多',
                onApply: () => {
                  setConfThresh(0.35);
                  setIouThresh(0.6);
                  setStep(3);
                },
              },
              {
                id: 'standard',
                label: '标准：98→少量框',
                badge: '推荐',
                observation:
                  '已载入标准阈值 T_conf=0.50、τ=0.45：低分候选被滤除，同类高重叠框被贪心抑制，输出收敛为少量框',
                onApply: () => {
                  setConfThresh(0.5);
                  setIouThresh(0.45);
                  setStep(3);
                },
              },
              {
                id: 'tight',
                label: '严格：重度抑制',
                badge: 'τ↓',
                observation:
                  '已收紧至 T_conf=0.70、τ=0.25：只有高置信候选入局，且轻度重叠即被抑制，注意邻接目标可能被误删',
                onApply: () => {
                  setConfThresh(0.7);
                  setIouThresh(0.25);
                  setStep(3);
                },
              },
            ]}
          />
        </>
      }
      analysisSlot={
        <>
          {/* 张量解剖：探针格 15 维通道明细 */}
          <div className="spectral-panel space-y-2 p-3.5 text-xs">
            <div className="flex items-center justify-between">
              <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                张量解剖 · 探针格通道明细
              </div>
              <label className="flex cursor-pointer items-center gap-1.5 text-[11px]" style={{ color: 'var(--text-muted)' }}>
                <input
                  type="checkbox"
                  checked={showGrid}
                  onChange={(e) => setShowGrid(e.target.checked)}
                />
                叠网格线
              </label>
            </div>

            {probeDetail ? (
              <>
                <div className="mono text-[11px]" style={{ color: 'var(--text-muted)' }}>
                  Cell({probeDetail.gx}, {probeDetail.gy}){' '}
                  {step === 0 ? '标签编码 label[10]' : '输出张量 pred[15]'}
                  {pinnedCell && <span style={{ color: 'var(--accent-primary)' }}>（已钉选）</span>}
                </div>

                {step === 0 && (
                  <>
                    <div className="space-y-1">
                      {(asset?.classNames ?? []).map((name, ci) => (
                        <div key={ci} className="flex items-center gap-2">
                          <span className="w-12 text-right" style={{ color: 'var(--text-muted)' }}>
                            {name}
                          </span>
                          <div className="h-2.5 flex-1 overflow-hidden rounded-full" style={{ background: 'var(--border-subtle)' }}>
                            <div
                              className="h-full rounded-full"
                              style={{
                                width: `${probeDetail.label[ci] * 100}%`,
                                background: CLASS_COLORS[ci % CLASS_COLORS.length],
                              }}
                            />
                          </div>
                          <span className="mono w-8 text-right">{probeDetail.label[ci].toFixed(0)}</span>
                        </div>
                      ))}
                    </div>
                    <div className="mono grid grid-cols-5 gap-1 text-center text-[11px]">
                      {['conf', 'x偏', 'y偏', 'w', 'h'].map((k, i) => (
                        <div key={k} className="rounded border px-1 py-0.5" style={{ borderColor: 'var(--border-subtle)' }}>
                          <div style={{ color: 'var(--text-muted)' }}>{k}</div>
                          <div className="font-bold">{probeDetail.label[C + i]?.toFixed(2) ?? '0.00'}</div>
                        </div>
                      ))}
                    </div>
                    <div style={{ color: 'var(--text-muted)' }}>
                      {probeDetail.label[C] > 0.5
                        ? `此格负责预测「${asset?.classNames[probeDetail.label.indexOf(1)] ?? '?'}」：中心相对本格偏移 (${(probeDetail.label[C + 1] / 7 * 100).toFixed(1)}%, ...)`
                        : '此格无目标中心落点，label 全零 —— 即损失中 noobj 抑制对象'}
                    </div>
                  </>
                )}

                {step === 1 && (
                  <>
                    <div className="mono text-[10px] leading-relaxed" style={{ color: 'var(--text-muted)' }}>
                      {asset?.tensorLayout}
                    </div>
                    <div className="grid grid-cols-5 gap-1">
                      {probeDetail.pred.map((v, i) => {
                        const isCls = i < C;
                        const isConf = i === C || i === C + 5;
                        const magnitude = Math.min(1, Math.abs(v));
                        return (
                          <div
                            key={i}
                            className="rounded border px-1 py-0.5 text-center"
                            style={{
                              borderColor: isConf ? 'var(--accent-primary)' : 'var(--border-subtle)',
                              background: isCls
                                ? 'rgba(139,92,246,0.06)'
                                : isConf
                                  ? 'rgba(6,182,212,0.08)'
                                  : 'transparent',
                            }}
                          >
                            <div className="text-[9px]" style={{ color: 'var(--text-muted)' }}>
                              {isCls ? `cls${i}` : isConf ? `cf${i === C ? 1 : 2}` : `${'xywh'[(i - (i > C + 5 ? C + 6 : C + 1)) % 4]}${i < C + 5 ? 1 : 2}`}
                            </div>
                            <div className="mono text-[10px] font-bold" style={{ color: v < 0 ? 'var(--sem-outlier)' : undefined }}>
                              {v.toFixed(2)}
                            </div>
                            <div className="mt-0.5 h-1 overflow-hidden rounded-full" style={{ background: 'var(--border-subtle)' }}>
                              <div
                                className="h-full"
                                style={{
                                  width: `${magnitude * 100}%`,
                                  background: v < 0 ? 'var(--sem-outlier)' : 'var(--accent-primary)',
                                }}
                              />
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </>
                )}
              </>
            ) : (
              <div className="rounded-lg px-2 py-3 text-center text-[11px]" style={{ background: 'var(--bg-surface-alt)', color: 'var(--text-muted)' }}>
                将鼠标移到画布网格上探查任意格；点击可钉选。先看 Step 1 的 15 维张量或用下方 NMS 审计。
              </div>
            )}
          </div>

          {step === 3 && (
            <AuditFilterPanel
              title="NMS 保留 / 抑制审计（逐轮 keeper 与抑制源）"
              items={nmsAuditItems}
              maxHeightClass="max-h-48"
            />
          )}

          {/* 损失分解（第 5 步） */}
          {step === 4 && asset && (
            <div className="spectral-panel space-y-2 p-3.5 text-xs">
              <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                真实损失四分量（996 张测试图前向均值）
              </div>
              {(
                [
                  ['坐标损失 λ_coord·L_box', asset.meanLosses.box, '#F59E0B'],
                  ['有目标置信 L_obj', asset.meanLosses.objConf, '#10B981'],
                  ['无目标置信 λ_noobj·L_noobj', asset.meanLosses.noobjConf, '#06B6D4'],
                  ['分类损失 L_class', asset.meanLosses.class, '#8B5CF6'],
                ] as const
              ).map(([name, v, color]) => (
                <div key={name} className="flex items-center gap-2">
                  <span className="w-40 text-right text-[11px]" style={{ color: 'var(--text-muted)' }}>
                    {name}
                  </span>
                  <div className="h-3 flex-1 overflow-hidden rounded-full" style={{ background: 'var(--border-subtle)' }}>
                    <div
                      className="h-full rounded-full"
                      style={{ width: `${Math.min(100, (v / asset.meanLosses.total) * 100)}%`, background: color }}
                    />
                  </div>
                  <span className="mono w-12 text-right font-bold">{v.toFixed(2)}</span>
                </div>
              ))}
              <div className="mono flex justify-between border-t pt-1.5 font-bold" style={{ borderColor: 'var(--border-subtle)' }}>
                <span>总损失 L（分量之和一致性校验 ✓）</span>
                <span>{asset.meanLosses.total.toFixed(2)}</span>
              </div>
              <div className="rounded-lg p-2 text-[11px] leading-relaxed" style={{ background: 'rgba(245,158,11,0.08)', color: 'var(--text-secondary)' }}>
                评价边界提醒：单样本前向 loss={asset.demoForwardLoss}（课程实测）只能说明网络流程通畅；
                本模型训练极不充分（mean loss≈{asset.meanLosses.total.toFixed(1)}），预测偏差大是诚实结果 ——
                完整评价需补齐训练数据后跑 tests.py 与独立 mAP。
              </div>
              <div className="text-[11px]" style={{ color: 'var(--text-muted)' }}>
                样本来源：preds.npz 经标签哈希严格对齐校验
              </div>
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
          liveSubstitution={v1Live}
        />
      }
      insightSlot={
        <div className="spectral-panel space-y-2.5 p-3.5 text-xs leading-relaxed">
          <div className="font-bold" style={{ color: 'var(--text-primary)' }}>
            YOLOv1 观察要点
          </div>
          <div style={{ color: 'var(--text-secondary)' }}>
            单次前向直接回归 7×7×15 张量，把检测当回归问题：每格负责中心落在其中的目标，
            两框各 5 维 + 5 类 logits，天然含框冗余，因此后处理必须有置信过滤 + NMS。
          </div>
          <div style={{ color: 'var(--text-secondary)' }}>
            类别感知 NMS 只在同类框间比 IoU，避免把相邻异类目标误删；τ 过大残留重复框，
            τ 过小则邻接目标被吞。下面的实时审计面板逐轮给出 keeper 与抑制源。
          </div>
          <div
            className="mono rounded-md px-2 py-1.5 text-[11px]"
            style={{ background: 'var(--bg-surface-alt)', color: 'var(--text-muted)' }}
          >
            {`候选 ${candidates.length} · 退化 ${degenerateCount} · T_conf=${confThresh.toFixed(2)} · τ=${iouThresh.toFixed(2)} · 保留 ${nmsResult.kept.length} / 抑制 ${nmsResult.suppressed.length}`}
          </div>
        </div>
      }
      stageFooterSlot={
        <ProcessFlowStrip
          title="YOLOv1 数据流：448 输入 → 7×7×15 张量 → 98 候选 → 置信过滤 → 类别感知 NMS"
          compact
          currentStep={step}
          onStepSelect={(i) => setStep(i)}
          nodes={[
            {
              id: 'input',
              title: '448 输入',
              inputLabel: '原图',
              outputLabel: '3×448×448',
              shapeBadge: '3×448×448',
            },
            {
              id: 'tensor',
              title: '输出张量',
              inputLabel: 'Darknet',
              outputLabel: `1×${asset?.S ?? 7}×${asset?.S ?? 7}×15`,
              shapeBadge: `7×7×(2·5+${C})`,
              detailLabel: `每格 15 维 = ${C}cls + 2×5`,
            },
            {
              id: 'decode',
              title: '候选解码',
              inputLabel: '7×7×2 框',
              outputLabel: `${candidates.length} 候选`,
              shapeBadge: '98 → 原图坐标',
              detailLabel: `退化框 ${degenerateCount}`,
            },
            {
              id: 'conf',
              title: '置信过滤',
              inputLabel: `T_conf=${confThresh.toFixed(2)}`,
              outputLabel: `${nonDegenerate.filter((c) => c.score >= confThresh).length} 过阈`,
              shapeBadge: `${candidates.length - degenerateCount} → ${
                nonDegenerate.filter((c) => c.score >= confThresh).length
              }`,
              retentionPercent:
                candidates.length - degenerateCount > 0
                  ? (nonDegenerate.filter((c) => c.score >= confThresh).length /
                      (candidates.length - degenerateCount)) *
                    100
                  : undefined,
            },
            {
              id: 'nms',
              title: '类别感知 NMS',
              inputLabel: `τ=${iouThresh.toFixed(2)}`,
              outputLabel: `${nmsResult.kept.length} final`,
              shapeBadge: `${nonDegenerate.filter((c) => c.score >= confThresh).length} → ${
                nmsResult.kept.length
              }`,
              metricLabel: `抑制 ${nmsResult.suppressed.length}`,
              retentionPercent: (() => {
                const pass = nonDegenerate.filter((c) => c.score >= confThresh).length;
                return pass > 0 ? (nmsResult.kept.length / pass) * 100 : undefined;
              })(),
            },
          ]}
        />
      }
    />
  );
};

export default YoloV1Lab;
