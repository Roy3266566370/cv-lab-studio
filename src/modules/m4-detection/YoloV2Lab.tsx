import { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { MetricChart } from '../../components/charts/MetricChart';
import { AlgorithmFlowchartPanel } from '../../components/workbench/AlgorithmFlowchartPanel';
import { AlgorithmWorkbench } from '../../components/workbench/AlgorithmWorkbench';
import { FormulaCodeCard, type LiveSubstitutionBlock } from '../../components/workbench/FormulaCodeCard';
import { ProcessFlowStrip } from '../../components/workbench/ProcessFlowStrip';
import { chapterPath } from '../../core/registry';
import {
  computeAnchorElbowCurve, computeDarknet19Profile, decodeYoloV2Box, generateBenchmarkBoxes,
  mapPassthroughCoord, runAnchorKMeans, YOLO_GENERATION_MATRIX, YOLOV2_ABLATION_PATH as path,
  type AnchorDistanceMetric, type AnchorKMeansStep, type YoloV2DecodeResult, type YoloV2InputSize,
} from '../../core/algorithms/yolov2';
import { YOLO2_FLOWCHART as chart } from './flowcharts';

const tensor = (s: number, c: number) => `${s}×${s}×${c}`;
export const reorgFormula = (s: number) =>
  `S = InputSize / 32, \\newline Reorg: ℝ^{${tensor(s * 2, 64)}} → ℝ^{${tensor(s, 256)}} ⊕ ℝ^{${tensor(s, 1024)}}`;
export const EUCLIDEAN_FORMULA = 'd = √((w − w_c)^2 + (h − h_c)^2)';

export const YOLO2_STEPS = [
  {
    id: 'darknet-passthrough', formulaTitle: '下采样与重排', node: 'reorg',
    summary: '改变分辨率，追踪一个浅层像素如何进入检测头。',
    formulaLatex: reorgFormula(13),
  },
  {
    id: 'kmeans-anchor', formulaTitle: '先验框聚类', node: 'cluster',
    summary: '切换距离度量，比较同一批标注框的覆盖率。',
    formulaLatex: 'd(box, centroid) = 1 − IoU(box, centroid)',
  },
  {
    id: 'direct-location', formulaTitle: '位置解码', node: 'decode',
    summary: '拖动偏移量，比较两种预测中心能否离开责任格。',
    formulaLatex: 'b_x = σ(t_x) + c_x, b_y = σ(t_y) + c_y, \\newline b_w = p_w e^{t_w}, b_h = p_h e^{t_h}',
  },
  {
    id: 'ablation-evolve', formulaTitle: '消融与演进', node: 'voc',
    summary: '点击柱体，查看每项改进带来的净增量。',
    formulaLatex: 'mAP_{VOC2007}: 63.4 (v1) → 78.6 (v2), \\newline Recall: 81% → 88%',
  },
].map(step => ({ ...step, title: chart.nodes.find(n => n.id === step.node)!.stepName }));

const amber = '#D97706';
const indigo = '#4F46E5';
const green = '#059669';
const red = '#E11D48';
const cyan = '#06B6D4';
const colors = [amber, indigo, green, cyan, red, '#9333EA', '#0284C7', '#65A30D', '#0F766E', '#BE185D', '#EA580C', '#334155'];
const button = 'cursor-pointer rounded-lg border border-amber-200 bg-white px-3 py-1.5 text-xs font-semibold text-amber-800 hover:bg-amber-50 aria-pressed:bg-amber-600 aria-pressed:text-white';
const panel = 'rounded-xl border border-slate-200 bg-white/80 p-3';
const pct = (n: number) => (n * 100).toFixed(1) + '%';
const signed = (n: number) => (n > 0 ? '+' : '') + n.toFixed(1);
const fmt = (n: number) => n.toLocaleString('en-US');
const boxes = generateBenchmarkBoxes();
const anchors = runAnchorKMeans(boxes, 5, 'iou').centroids.map(({ w, h }) => ({ pw: w * 13, ph: h * 13 }));
const defaults = { tx: 0.25, ty: 0.2, tw: 0, th: 0, to: 1 };

function Slider({ name, value, min, max, step = 1, onChange }: {
  name: string; value: number; min: number; max: number; step?: number; onChange: (n: number) => void;
}) {
  return <label className="block text-xs font-semibold text-slate-700">
    <span className="flex justify-between">{name}<span className="mono text-amber-700">{value}</span></span>
    <input type="range" className="mt-1 w-full cursor-pointer accent-amber-600" aria-label={name}
      {...{ value, min, max, step }} onChange={e => onChange(e.currentTarget.valueAsNumber)} />
  </label>;
}

function Stats({ items }: { items: [string, string][] }) {
  return <dl className="flex flex-wrap gap-x-5 gap-y-2 rounded-xl border border-amber-200 bg-amber-50/80 px-4 py-2">
    {items.map(([label, value]) => <div key={label} className="grow">
      <dt className="text-[11px] text-slate-600">{label}</dt>
      <dd className="mono text-sm font-bold text-amber-800">{value}</dd>
    </div>)}
  </dl>;
}

function Backbone({ profile, pixel, select }: {
  profile: ReturnType<typeof computeDarknet19Profile>; pixel: number; select: (i: number) => void;
}) {
  const { gridS: s, stages, candidateCount, outputChannels } = profile;
  const cells = Array.from({ length: 16 }, (_, i) => mapPassthroughCoord(i % 4, Math.floor(i / 4)));
  const { srcX, srcY, dstX, dstY, subChannelSlot } = cells[pixel];
  return <>
    <Stats items={[
      ['VOC 预测张量', tensor(s, outputChannels)], ['候选框 · v1 → v2', `98 → ${candidateCount}`],
      ['检测器 MACs', (profile.detectorMacs / 1e9).toFixed(2) + ' G'],
    ]} />
    <div className="grid grid-cols-2 gap-2">
      {stages.map(stage => <div key={stage.id} className="rounded-lg border border-slate-200 bg-white/80 p-2">
        <div className="flex flex-wrap justify-between gap-x-1">
          <b style={{ color: stage.isPassthroughSource ? amber : indigo }}>{stage.name} · /{stage.stride}</b>
          <b className="mono">{tensor(stage.outW, stage.outC)}</b>
        </div>
        <div className="mono text-[11px] text-slate-500">{stage.layersSummary}</div>
        <div>{fmt(stage.params)} 权重 · {(stage.macs / 1e9).toFixed(2)} G MACs</div>
      </div>)}
    </div>
    <p>每两阶段间做一次 2×2 最大池化。Darknet-19 用 18 层卷积提取特征，第 19 层为 1×1 分类卷积，检测时替换为全卷积检测头。</p>
    <section className={panel}>
      <h3 className="font-bold text-slate-800">Passthrough · 悬停或选择浅层像素</h3>
      <p>阶段 5 先用 1×1 卷积降至 64 通道。下图以 4×4 的单通道为例，数字表示元素编号。</p>
      <div className="my-3 flex flex-wrap items-center justify-center gap-3">
        <div className="grid grid-cols-4 gap-0.5">
          {cells.map(({ subChannelSlot: slot }, i) => <button key={i} type="button"
            className="mono size-7 cursor-pointer rounded border font-bold" aria-label={`浅层像素 ${i}`}
            onMouseEnter={() => select(i)} onFocus={() => select(i)} onClick={() => select(i)}
            aria-pressed={pixel === i} style={{ background: pixel === i ? colors[slot] : colors[slot] + '12',
              color: pixel === i ? 'white' : '#334155', borderColor: colors[slot] }}>{i}</button>)}
        </div>
        <span className="text-xl text-amber-600">→</span>
        <div className="flex flex-wrap justify-center gap-2">
          {[0, 1, 2, 3].map(slot => <div key={slot}>
            <div className="mb-1 text-center font-bold" style={{ color: colors[slot] }}>槽 {slot}</div>
            <div className="grid grid-cols-2 gap-0.5">
              {cells.map((cell, i) => cell.subChannelSlot === slot &&
                <span key={i} className="mono grid size-6 place-items-center rounded font-bold"
                  style={{ background: pixel === i ? colors[slot] : colors[slot] + '16',
                    color: pixel === i ? 'white' : '#475569' }}>{i}</span>)}
            </div>
          </div>)}
        </div>
      </div>
      <p className="mono text-center font-bold text-indigo-700">({srcX}, {srcY}) → ({dstX}, {dstY}) · 通道槽 {subChannelSlot}</p>
      <p className="mt-2">{tensor(2 * s, 64)} → {tensor(s, 256)}，共 {fmt(s * s * 256)} 个元素。拼接深层 {tensor(s, 1024)}，得到 <b>{tensor(s, 1280)}</b>。</p>
    </section>
  </>;
}

function ClusterView({ frame, k, metric }: { frame: AnchorKMeansStep; k: number; metric: AnchorDistanceMetric }) {
  const curves = useMemo(() => (['iou', 'euclidean'] as const).map(m => computeAnchorElbowCurve(boxes, 12, m)), []);
  const [iou, euclidean] = curves.map(curve => curve[k - 1].avgIoU);
  return <>
    <div className={panel}>
      <div className="flex justify-between font-bold">
        <h3>宽高聚类 · 十字为中心</h3><h3>同心先验框 · K={k}</h3>
      </div>
      <svg viewBox="0 0 480 188" role="img" aria-label="归一化宽高散点与同心先验框" className="mx-auto max-h-56 w-full">
        {[0, 0.2, 0.4, 0.6, 0.8].map(t => <g key={t} fontSize="10" fill="#64748B">
          <path d={`M32 ${164 - t * 188}H183 M${32 + t * 188} 164V13`} stroke="#E2E8F0" />
          <text x="24" y={167 - t * 188} textAnchor="end">{t}</text>
          <text x={32 + t * 188} y="178" textAnchor="middle">{t}</text>
        </g>)}
        <text x="30" y="10" fontSize="11">h</text><text x="193" y="168" fontSize="11">w</text>
        <path d="M240 8V180 M267 94H465 M366 5V183" stroke="#CBD5E1" strokeDasharray="4 3" />
        {boxes.map(({ w, h }, i) => <circle key={i} cx={32 + 188 * w} cy={164 - 188 * h} r={2.6}
          fill={colors[frame.assignments[i]]} opacity=".6" />)}
        {frame.centroids.map(({ w, h }, i) => <g key={i} stroke={colors[i]} fill="none" strokeWidth="2">
          <path d="M-6 0H6 M0 -6V6" transform={`translate(${32 + w * 188},${164 - h * 188})`}
            style={{ filter: 'drop-shadow(0 0 1px white)' }} />
          <rect x={366 - 110 * w} y={94 - 110 * h} width={220 * w} height={220 * h}>
            <title>{w.toFixed(3)} × {h.toFixed(3)}</title>
          </rect>
        </g>)}
      </svg>
      <p>{boxes.length} 个合成标注框 · 小目标、行人、车辆与大前景。第 {frame.iter} 轮平均 IoU <b>{pct(frame.avgIoU)}</b>。</p>
    </div>
    <div className={panel}>
      <h3 className="font-bold">肘部曲线 · 最终平均 IoU 随 K 的变化</h3>
      <MetricChart height={204} option={{
        animation: false, tooltip: { trigger: 'axis', valueFormatter: (v: number) => v + '%' },
        legend: { top: 2, selectedMode: false }, grid: { top: 44, bottom: 26, left: 42, right: 22 },
        xAxis: { type: 'category', data: curves[0].map(p => String(p.k)), name: 'K', nameGap: 7 },
        yAxis: { type: 'value', max: 100, axisLabel: { formatter: '{value}%' } },
        series: curves.map((curve, i) => ({
          type: 'line', name: i ? '欧氏距离' : '1 − IoU', color: i ? indigo : amber,
          lineStyle: { width: (metric === 'iou') === (i === 0) ? 3 : 1.5 },
          data: curve.map(p => ({ value: +(100 * p.avgIoU).toFixed(2), symbolSize: p.k === k ? 10 : 4 })),
          markLine: i ? undefined : { symbol: 'none', label: { formatter: '推荐 K=5' }, data: [{ xAxis: '5' }] },
        })),
      }} />
      <Stats items={[[`K=${k} · IoU 距离`, pct(iou)], ['欧氏距离', pct(euclidean)], ['差值（百分点）', signed((iou - euclidean) * 100)]]} />
    </div>
    <p className="rounded-lg bg-emerald-50 p-3 text-emerald-800"><b>VOC2007 · Recall 81% → 88%</b>　引入 Anchor 后召回率提高了 7 个百分点。416 输入每格取 5 个先验框，共 845 个候选框。</p>
  </>;
}

function LocationView({ box }: { box: YoloV2DecodeResult }) {
  const { bx, by, bw, bh, unboundedBx: ux, unboundedBy: uy, unboundedEscaped } = box;
  // 自动扩展观察范围，保证极端线性偏移及大框仍在视野内。
  const left = Math.min(0, Math.min(bx, ux) - bw / 2) - 0.5;
  const top = Math.min(0, Math.min(by, uy) - bh / 2) - 0.5;
  const width = Math.max(13, Math.max(bx, ux) + bw / 2) - left + 0.5;
  const height = Math.max(13, Math.max(by, uy) + bh / 2) - top + 0.5;
  const point = (x: number, y: number, color: string, dashed = false) => <g stroke={color}>
    <rect x={x - bw / 2} y={y - bh / 2} width={bw} height={bh} strokeWidth={2.2} vectorEffect="non-scaling-stroke"
      strokeDasharray={dashed ? '6 4' : undefined} fill={color} fillOpacity=".05" />
    <circle cx={x} cy={y} r={Math.max(width, height) / 82} fill={color} stroke="white" strokeWidth=".04" />
  </g>;
  return <>
    <Stats items={[[ '预测宽 × 高', `${bw.toFixed(2)} × ${bh.toFixed(2)}` ], ['置信度 σ(tₒ)', pct(box.confidence)], ['线性中心', unboundedEscaped ? '已越界' : '格内']]} />
    <div className={panel}>
      <h3 className="font-bold">13×13 网格 · 青色责任格 (6, 6)</h3>
      <div className="flex items-center gap-2">
        <svg viewBox={`${left} ${top} ${width} ${height}`} className="h-72 w-2/3" role="img" aria-label="有界和无界预测框对比">
          {Array.from({ length: 14 }, (_, i) => <path key={i} d={`M0 ${i}H13 M${i} 0V13`}
            stroke="#CBD5E1" vectorEffect="non-scaling-stroke" />)}
          <rect x="6" y="6" width="1" height="1" fill={cyan} fillOpacity=".25" stroke={cyan} strokeWidth=".09" />
          <path d={`M${bx} ${by}L${ux} ${uy}`} stroke={red} strokeWidth=".05" strokeDasharray=".18 .14" />
          {point(ux, uy, red, true)}{point(bx, by, green)}
        </svg>
        <div className="w-1/3 text-center">
          <b className="text-cyan-700">责任格放大</b>
          <svg viewBox="5.9 5.9 1.2 1.2" className="my-2 w-full" role="img" aria-label="中心偏移局部放大">
            <rect x="6" y="6" width="1" height="1" fill={cyan} fillOpacity=".08" stroke={cyan} strokeWidth=".015" />
            <path d={`M6 ${by}H${bx}V6`} fill="none" stroke={green} strokeWidth=".012" strokeDasharray=".03 .02" />
            {!unboundedEscaped && <circle cx={ux} cy={uy} r=".04" fill={red} />}
            <circle cx={bx} cy={by} r=".032" fill={green} />
          </svg>
          <span className="mono">σ = ({box.sigmaTx.toFixed(3)}, {box.sigmaTy.toFixed(3)})</span>
        </div>
      </div>
      <div className="flex flex-wrap justify-between gap-1 font-bold">
        <span style={{ color: green }}>━ Sigmoid ({bx.toFixed(2)}, {by.toFixed(2)})</span>
        <span style={{ color: red }}>┄ 线性 ({ux.toFixed(2)}, {uy.toFixed(2)})</span>
      </div>
    </div>
    <p>红框用 c + t × p 预测中心，先验框越大，相同偏移越容易使中心离开责任格，导致训练震荡。绿框的中心始终留在格内，宽高可以跨格。维度聚类与有界定位合计提升 <b>4.8 个 mAP 点</b>。</p>
  </>;
}

function Ablation({ index, select }: { index: number; select: (i: number) => void }) {
  const item = path[index];
  return <>
    <div className={panel}>
      <h3 className="font-bold">VOC2007 · 逐项改进后的 mAP</h3>
      <MetricChart height={245} onDataClick={select} option={{
        animation: false, tooltip: { trigger: 'item' }, grid: { left: 30, right: 6, top: 26, bottom: 36 },
        xAxis: { type: 'category', data: path.map(p => p.label), axisLabel: { interval: 0, fontSize: 11 } },
        yAxis: { type: 'value', min: 60, max: 80, interval: 5 },
        series: [{ type: 'bar', name: 'mAP', barMaxWidth: 42, label: { show: true, position: 'top', fontSize: 11 },
          data: path.map((p, i) => ({ value: p.map, itemStyle: {
            color: index === i ? indigo : p.delta < 0 ? red : '#F59E0B', borderRadius: [5, 5, 0, 0],
          } })),
        }],
      }} />
      <div className="rounded-lg bg-indigo-50 p-3" aria-live="polite">
        <h4 className="mb-1 font-bold text-indigo-800">{index + 1} / 9　{item.name} · {item.map} mAP　{index ? signed(item.delta) : '基线'}</h4>
        {item.detail}
      </div>
    </div>
    <p><b>Better</b>　改进定位和召回，mAP 从 63.4 提高到 78.6。</p>
    <p><b>Faster</b>　Darknet-19 减少计算量，按速度需求调节输入尺寸。</p>
    <p><b>Stronger</b>　YOLO9000 进一步联合分类和检测数据训练，扩展到九千多类目标。</p>
  </>;
}

function Generations() {
  const rows = [
    ['input', '输入边长'], ['backbone', '骨干网络'], ['scales', '预测网格'], ['anchors', '先验框'],
    ['candidates', '候选框数'], ['location', '位置解码'], ['small', '小目标'],
  ] as const;
  return <section className="spectral-card p-4 text-sm text-slate-700">
    <h3 className="font-bold">从单尺度检测到三尺度预测</h3>
    <p className="my-2">YOLOv2 训练时轮换输入分辨率，每次推理仍只在一个尺度输出，小目标容易漏检。YOLOv3 用 FPN 融合深浅特征，在三种网格上同时预测。</p>
    <div className="overflow-x-auto">
      <table className="w-full min-w-[640px] text-left text-xs leading-6">
        <thead><tr><th className="p-2">对比项</th>
          {YOLO_GENERATION_MATRIX.map(({ name }, i) => <th key={name} className="p-2">
            {i === 1 ? <span className="text-amber-700">{name}</span> :
              <Link className="text-indigo-700 underline" to={chapterPath('ch5-detection', i ? 'yolov3-nms' : 'yolov1-decode')}>{name}</Link>}
          </th>)}
        </tr></thead>
        <tbody>{rows.map(([key, title]) => <tr key={key} className="border-t border-slate-200">
          <th className="px-2 py-1">{title}</th>
          {YOLO_GENERATION_MATRIX.map((generation, i) => <td key={generation.name} className={i === 1 ? 'bg-amber-50 px-2' : 'px-2'}>{generation[key]}</td>)}
        </tr>)}</tbody>
      </table>
    </div>
  </section>;
}

export default function YoloV2Lab() {
  const [step, setStep] = useState(0);
  const [size, setSize] = useState<YoloV2InputSize>(416);
  const [pixel, setPixel] = useState(6);
  const [k, setK] = useState(5);
  const [metric, setMetric] = useState<AnchorDistanceMetric>('iou');
  const [iteration, setIteration] = useState<number | null>(null);
  const [anchor, setAnchor] = useState(1);
  const [offsets, setOffsets] = useState(defaults);
  const [index, setIndex] = useState(path.length - 1);
  const profile = computeDarknet19Profile(size);
  const { gridS: s, candidateCount } = profile;
  const result = useMemo(() => runAnchorKMeans(boxes, k, metric), [k, metric]);
  const frame = result.steps[iteration ?? result.iter];
  const { pw, ph } = anchors[anchor];
  const box = decodeYoloV2Box({ cx: 6, cy: 6, pw, ph, ...offsets, gridS: 13 });
  const item = path[index];
  const active = YOLO2_STEPS[step];
  const { python, pythonHighlight } = chart.nodes.find(n => n.id === active.node)!.code;
  const metrics: Record<string, string> = {
    scale: `${size}×${size}`, darknet: `${s}×${s}`, reorg: tensor(s, 1280),
    cluster: `K=${k} · ${pct(frame.avgIoU)}`, tensor: tensor(s, profile.outputChannels),
    decode: `(${box.bx.toFixed(2)}, ${box.by.toFixed(2)})`, voc: `${item.map} mAP`,
  };
  const reset = () => {
    setSize(416); setPixel(6); setK(5); setMetric('iou'); setIteration(null);
    setAnchor(1); setOffsets(defaults); setIndex(path.length - 1);
  };

  let stage, controls;
  let live: LiveSubstitutionBlock | LiveSubstitutionBlock[];
  let formula = active.formulaLatex;
  let code = python;
  if (step === 0) {
    stage = <Backbone profile={profile} pixel={pixel} select={setPixel} />;
    controls = <>
      <Slider name="输入分辨率" min={320} max={608} step={32} value={size} onChange={n => setSize(n as YoloV2InputSize)} />
      <p>训练每 10 个批次重选输入尺寸。448 改为 416 时，13×13 奇数网格有唯一中心格。</p>
      <Stats items={[['Darknet-19 卷积权重', fmt(profile.totalParams)], ['全宽 3×3 对照', fmt(profile.paramsWithoutBottlenecks)]]} />
      <p>同深度下，1×1 瓶颈节省 {pct(1 - profile.totalParams / profile.paramsWithoutBottlenecks)} 权重。两组均含原分类层，忽略偏置与 BN。换用检测头后有 {fmt(profile.detectorParams)} 个卷积权重。</p>
    </>;
    formula = reorgFormula(s);
    live = {
      label: '每格 5 个先验框 · VOC 20 类',
      expression: `S = ${size} / 32 = ${s}，C = 5 × (20 + 5) = 125`,
      result: `${s} × ${s} × 5 = ${candidateCount} 个候选框`,
    };
  } else if (step === 1) {
    stage = <ClusterView frame={frame} k={k} metric={metric} />;
    controls = <>
      <Slider name="聚类数 K" min={1} max={12} value={k} onChange={n => { setK(n); setIteration(null); }} />
      <div className="flex flex-wrap gap-2">
        {(['iou', 'euclidean'] as const).map(m => <button type="button" key={m} aria-pressed={m === metric} className={button}
          onClick={() => { setMetric(m); setIteration(null); }}>{m === 'iou' ? '1 - IoU 距离' : '欧氏距离'}</button>)}
      </div>
      <Slider name="迭代回放" min={0} max={result.iter} value={frame.iter} onChange={setIteration} />
      <p>第 0 轮显示初始中心。按最近中心分组，取各组宽高均值，直到分组稳定。相同的绝对误差对小框影响更大，IoU 距离能反映这一点。</p>
    </>;
    if (metric === 'euclidean') {
      formula = EUCLIDEAN_FORMULA;
      code = python.map(line => line.replace('1 - aligned_iou', 'euclidean_distance'));
    }
    live = {
      label: `第 ${frame.iter} / ${result.iter} 轮 · ${boxes.length} 个样本`,
      expression: `平均距离 = ${frame.meanDistance.toFixed(4)}`,
      result: `平均 IoU = ${pct(frame.avgIoU)}`,
      verdict: frame.iter === result.iter ? '分组已稳定' : '回放中',
    };
  } else if (step === 2) {
    stage = <LocationView box={box} />;
    controls = <>
      <label className="block font-bold">固定 416 输入 · IoU 聚类的 5 个先验框
        <select aria-label="选择先验框" className="mt-1 block w-full rounded-lg border border-amber-200 bg-white p-2"
          value={anchor} onChange={e => setAnchor(Number(e.target.value))}>
          {anchors.map((a, i) => <option key={i} value={i}>Anchor {i + 1} · {a.pw.toFixed(2)} × {a.ph.toFixed(2)} 格</option>)}
        </select>
      </label>
      <div className="grid grid-cols-2 gap-2">
        {(['tx', 'ty', 'tw', 'th', 'to'] as const).map(key => {
          const max = key === 'tw' || key === 'th' ? 1.5 : 4;
          return <Slider key={key} name={key === 'to' ? '目标置信度 to' : key} min={-max} max={max} step={0.05}
            value={offsets[key]} onChange={n => setOffsets({ ...offsets, [key]: n })} />;
        })}
        <button type="button" className={button} onClick={() => setOffsets({ ...offsets, tx: 3.5 })}>测试极端值 tx=3.5</button>
      </div>
    </>;
    live = [
      { label: '中心坐标 · 网格单位', expression: `(6 + σ(${offsets.tx}), 6 + σ(${offsets.ty}))`,
        result: `= ${metrics.decode}`, verdict: box.unboundedEscaped ? '线性中心越界，Sigmoid 留在格内' : '两者均在格内',
        verdictTone: box.unboundedEscaped ? 'danger' : 'success' },
      { label: '宽高缩放', expression: `(${pw.toFixed(3)} × exp(${offsets.tw}), ${ph.toFixed(3)} × exp(${offsets.th}))`,
        result: `= (${box.bw.toFixed(3)}, ${box.bh.toFixed(3)})` },
    ];
  } else {
    stage = <Ablation index={index} select={setIndex} />;
    controls = <>
      <Slider name="消融步骤" min={1} max={9} value={index + 1} onChange={n => setIndex(n - 1)} />
      <Stats items={[[item.name, metrics.voc], ['累计提升', signed(item.map - path[0].map)]]} />
    </>;
    live = {
      label: 'VOC2007 · 相对上一步',
      expression: index ? `${item.map} − ${path[index - 1].map} = ${signed(item.delta)}` : '7 × 7 × 2 = 98',
      result: index ? `净变化 ${signed(item.delta)} 个 mAP 点` : '基线 63.4 mAP',
    };
  }

  return <AlgorithmWorkbench title="YOLOv2 改进：Darknet-19 与先验框聚类" subtitle="Better · Faster · Stronger"
    engine="L1" steps={YOLO2_STEPS} currentStep={step} onStepChange={setStep}
    toolbarExtra={<button type="button" className={button} onClick={reset}>重置参数</button>}
    flowchartSlot={<AlgorithmFlowchartPanel spec={chart} currentStep={step} onStepChange={setStep} liveMetrics={metrics} />}
    stageSlot={<div className="space-y-3 text-xs leading-relaxed text-slate-600">{stage}</div>}
    controlsSlot={<div className="space-y-3 text-xs leading-relaxed text-slate-600">{controls}</div>}
    defaultInspectorTab="formula"
    formulaSlot={<FormulaCodeCard title={active.formulaTitle} formula={formula} pseudoCode={code}
      highlightLines={pythonHighlight} liveSubstitution={live} />}
    insightSlot={chart.nodes.filter(n => n.stepIndex === step).map(n => <div key={n.id} className="text-sm leading-relaxed text-slate-600">
      <h3 className="mb-1 font-bold text-indigo-700">{n.label}</h3>{n.explanation}
    </div>)}
    stageFooterSlot={<ProcessFlowStrip compact title="实验步骤" currentStep={step} onStepSelect={setStep}
      nodes={YOLO2_STEPS.map(({ id, node, formulaTitle }) => {
        const spec = chart.nodes.find(n => n.id === node)!;
        return { id, title: formulaTitle, inputLabel: spec.label, outputLabel: metrics[node],
          previewNode: <svg viewBox="0 0 216 80" className="h-12 w-full" aria-hidden="true">{spec.visual?.renderSvg(id)}</svg> };
      })} />}
    bottomSlot={step === 3 && <Generations />} />;
}
