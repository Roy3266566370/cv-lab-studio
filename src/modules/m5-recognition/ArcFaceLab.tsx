import { useEffect, useMemo, useState } from 'react';
import { MetricChart } from '../../components/charts/MetricChart';
import {
  computeUnitCircleZones, evaluateArcFaceStepByStep, FACE_LOSS_COMPARISON, l2NormalizeVec, LFW_BENCHMARK_TIMELINE,
  LOSS_NAMES, sampleLossCurves, simulateHypersphereTraining, type MarginLossParams,
} from '../../core/algorithms/arcface';
import { ARCFACE_FLOWCHART as chart } from './flowcharts';
import { amber, button, card, cyan, FaceLesson, green, indigo, lessonSteps, Range, red, Stats } from './FaceLesson';

export const ARC_STEPS = lessonSteps(chart, [
  ['why-margin', 'feature', '开集挑战', '分对不等于分得开。观察同一个贴边样本在两种目标下的状态。',
    'x̂ = x / ‖x‖₂, Ŵ_j = W_j / ‖W_j‖₂, \\newline Ŵ_jᵀ x̂ = cos(θ_j)'],
  ['angular-margin', 'margin', '角度间隔', '移动样本，观察真实类在增加角度间隔后还能否胜出。',
    'θ_{y_i} = arccos(Ŵ_{y_i}ᵀ x̂) ⇒ θ_{y_i} + m, \\newline z_{y_i} = s · cos(θ_{y_i} + m)'],
  ['loss-compare', 'scale', '损失对比', '固定竞争类夹角，比较真实类得分与交叉熵随夹角的变化。',
    'SphereFace: cos(m₁θ), \\newline CosFace: cos(θ) − m₃, \\newline ArcFace: cos(θ + m₂)'],
  ['cluster-sim', 'train', '类内紧致', '固定四个类别中心，同一组样本分别按两种损失更新方向。',
    'L_{ArcFace} = −log [exp(z_{y_i}) / \\newline (exp(z_{y_i}) + Σ_{j ≠ y_i} exp(s · cos(θ_j)))], \\newline z_{y_i} = s · cos(θ_{y_i} + m)'],
]);

const radians = Math.PI / 180;
const fmt = (n: number) => n.toFixed(3);
const point = (angle: number, radius = 82) =>
  [108 + radius * Math.cos(angle * radians), 108 - radius * Math.sin(angle * radians)] as const;
const zoneColor = { class1: green, margin: amber, class2: red };
const curveColors = [indigo, amber, cyan, red];
const trainingColors = [indigo, green, red, amber];

function Circle({ params, separation, theta, move }: {
  params: MarginLossParams; separation: number; theta: number; move?: (angle: number) => void;
}) {
  const { sectors, totalMarginDeg } = useMemo(() => computeUnitCircleZones(0, separation, params),
    [separation, params.kind, params.marginM, params.scaleS]);
  const [x, y] = point(theta);
  const update = (e: React.PointerEvent<SVGSVGElement>) => {
    const bounds = e.currentTarget.getBoundingClientRect();
    const dx = e.clientX - bounds.left - bounds.width / 2;
    const dy = bounds.top + bounds.height / 2 - e.clientY;
    move?.(Math.round(Math.atan2(Math.max(0, dy), dx) / radians));
  };
  return <figure className="text-center">
    <h4 className="font-bold">{LOSS_NAMES[params.kind]}</h4>
    <svg viewBox="0 0 216 216" role="img" aria-label={LOSS_NAMES[params.kind] + ' 单位圆决策区'}
      className={`mx-auto aspect-square w-full ${move ? 'max-w-[326px] cursor-crosshair touch-none' : 'max-w-[220px]'}`}
      onPointerDown={e => { if (move) { e.currentTarget.setPointerCapture(e.pointerId); update(e); } }}
      onPointerMove={e => { if (move && e.currentTarget.hasPointerCapture(e.pointerId)) update(e); }}>
      {sectors.map(({ startDeg, endDeg, zone }, i) => <path key={i}
        d={`M108 108L${point(startDeg)}A82 82 0 ${endDeg - startDeg > 180 ? 1 : 0} 0 ${point(endDeg)}Z`}
        fill={zoneColor[zone]} fillOpacity={zone === 'margin' ? 0.35 : 0.12} stroke={zoneColor[zone]} strokeWidth=".6" />)}
      <path d="M18 108H198 M108 18V198" stroke="#94A3B8" strokeDasharray="2 3" strokeWidth=".6" />
      {[0, separation].map((a, i) => {
        const [cx, cy] = point(a);
        const [tx, ty] = point(a, 97);
        return <g key={a} fill={i ? red : green}>
          <line x1={108} y1={108} x2={cx} y2={cy} stroke={i ? red : green} strokeWidth={2} />
          <circle cx={cx} cy={cy} r={3.5} />
          <text x={tx} y={ty + 4} textAnchor="middle" fontWeight="bold" fontSize={11}>{i ? 'W₂' : 'W₁'}</text>
        </g>;
      })}
      <path d={`M${point(separation / 2)}L${point(separation / 2 + 180)}`} stroke="#64748B" strokeDasharray="4 3" />
      <path d={`M134 108A26 26 0 0 0 ${point(theta, 26)}`} fill="none" stroke={indigo} />
      <line x1={108} y1={108} x2={x} y2={y} stroke={indigo} strokeWidth={2} />
      <circle cx={x} cy={y} r={5} fill={indigo} stroke="white" strokeWidth="1.5" />
      <circle cx={108} cy={108} r={2} fill="#334155" />
    </svg>
    <figcaption className="mono font-semibold" style={{ color: totalMarginDeg ? amber : indigo }}>
      空带合计 {totalMarginDeg.toFixed(1)}°
    </figcaption>
  </figure>;
}

function ZoneLegend() {
  return <div className="flex flex-wrap justify-center gap-x-4 gap-y-1 font-semibold">
    <span style={{ color: green }}>● 类 1 达标</span><span style={{ color: amber }}>● 间隔惩罚</span>
    <span style={{ color: red }}>● 类 2 达标</span><span style={{ color: indigo }}>● 样本 x</span>
  </div>;
}

function Timeline() {
  return <div className={card}>
    <h3 className="font-bold">LFW 人脸验证准确率 · 课件基准</h3>
    <MetricChart height={178} option={{
      animation: false, tooltip: { trigger: 'axis', valueFormatter: (v: number) => v + '%' },
      grid: { left: 32, top: 24, bottom: 40, right: 8 },
      xAxis: { type: 'category', data: LFW_BENCHMARK_TIMELINE.map(p => p.name + '\n' + p.year), axisLabel: { interval: 0, fontSize: 10 } },
      yAxis: { type: 'value', min: 97, max: 100, interval: 1 },
      series: [{ type: 'line', symbolSize: 7, color: indigo,
        data: LFW_BENCHMARK_TIMELINE.map(p => p.accuracy), label: { show: true, formatter: '{c}%', fontSize: 11 } }],
    }} />
  </div>;
}

function Comparison({ scale, margin, theta, separation }: { scale: number; margin: number; theta: number; separation: number }) {
  const other = Math.abs(separation - theta);
  const curves = useMemo(() => sampleLossCurves({ kind: 'arcface', marginM: margin, scaleS: scale }, other), [margin, scale, other]);
  return <>
    <div className={card}>
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        {curves.map(({ kind, marginM }) => <Circle key={kind} params={{ kind, marginM, scaleS: scale }} theta={theta} separation={separation} />)}
      </div>
      <ZoneLegend />
    </div>
    {(['marginModifiedCos', 'crossEntropyLoss'] as const).map(key => <div className={card} key={key}>
      <h3 className="font-bold">{key === 'marginModifiedCos' ? '目标余弦变换 ψ(θ)' : '交叉熵损失 L'} · 竞争类夹角 {other}°</h3>
      <MetricChart height={217} option={{
        animation: false, color: curveColors, legend: { top: 0, itemWidth: 16, textStyle: { fontSize: 10 } },
        grid: { top: 46, bottom: 28, left: 42, right: 26 },
        tooltip: { trigger: 'axis', valueFormatter: (v: number) => fmt(v) },
        xAxis: { type: 'value', min: 0, max: 180, interval: 30, axisLabel: { formatter: '{value}°' } },
        yAxis: { type: 'value' },
        series: curves.map(({ kind, points }, i) => ({
          name: LOSS_NAMES[kind], type: 'line', showSymbol: false, data: points.map(p => [p.thetaDeg, p[key]]),
          markLine: i ? undefined : { symbol: 'none', label: { formatter: theta + '°' }, data: [{ xAxis: theta }] },
        })),
      }} />
    </div>)}
  </>;
}

function LossTable() {
  return <div className="spectral-card overflow-x-auto p-4">
    <table className="w-full min-w-[580px] text-left text-sm leading-7 text-slate-700">
      <caption className="mb-2 text-left font-bold">人脸识别损失函数的演进</caption>
      <thead><tr><th>方法</th><th>核心改进</th><th>局限与取舍</th></tr></thead>
      <tbody>{FACE_LOSS_COMPARISON.map(([name, gain, cost]) => <tr key={name} className="border-t border-slate-200">
        <th className="pr-3 text-indigo-700">{name}</th><td className="pr-3">{gain}</td><td>{cost}</td>
      </tr>)}</tbody>
    </table>
  </div>;
}

function TrainingCircle({ name, frame }: { name: string; frame: ReturnType<typeof simulateHypersphereTraining>[number] }) {
  return <div className={card}>
    <h3 className="text-center font-bold">{name}</h3>
    <svg viewBox="0 0 216 216" className="mx-auto w-full max-w-72" role="img" aria-label={name + ' 四类特征'}>
      <circle cx={108} cy={108} r={82} fill="#F8FAFC" stroke="#CBD5E1" />
      {trainingColors.map((color, i) => {
        const [x, y] = point(i * 90, 72);
        return <g key={color}>
          <line x1={108} y1={108} x2={x} y2={y} stroke={color} strokeDasharray="3 3" />
          <rect x={x - 3} y={y - 3} width={6} height={6} fill={color} />
        </g>;
      })}
      {frame.points.map(({ x, y, classId }, i) => <circle key={i} r={3.6} cx={108 + 82 * x} cy={108 - 82 * y}
        fill={trainingColors[classId]} stroke="white" strokeWidth=".6" opacity=".85" />)}
    </svg>
    <Stats items={[['类内平均角偏差', frame.meanSpreadDeg.toFixed(2) + '°'], ['最小类间空带', frame.minGapDeg.toFixed(2) + '°']]} />
  </div>;
}

export default function ArcFaceLab() {
  const [step, setStep] = useState(0);
  const [theta, setTheta] = useState(40);
  const [separation, setSeparation] = useState(90);
  const [margin, setMargin] = useState(0.5);
  const [scale, setScale] = useState(30);
  const [iter, setIter] = useState(0);
  const [playing, setPlaying] = useState(false);
  useEffect(() => {
    if (!playing) return;
    if (iter >= 20) { setPlaying(false); return; }
    const timer = window.setTimeout(() => setIter(i => i + 1), 340);
    return () => window.clearTimeout(timer);
  }, [playing, iter]);
  const reset = () => {
    setTheta(40); setSeparation(90); setMargin(0.5); setScale(30); setIter(0); setPlaying(false);
  };
  const arc: MarginLossParams = { kind: 'arcface', scaleS: scale, marginM: margin };
  const soft: MarginLossParams = { kind: 'softmax', scaleS: scale, marginM: 0 };
  const other = Math.abs(theta - separation);
  const a = evaluateArcFaceStepByStep(theta, other, arc);
  const b = evaluateArcFaceStepByStep(theta, other, soft);
  const x = l2NormalizeVec([3 * Math.cos(theta * radians), 3 * Math.sin(theta * radians)]);
  const w = l2NormalizeVec([2, 0]);
  const dot = x[0] * w[0] + x[1] * w[1];
  const softFrames = useMemo(() => simulateHypersphereTraining('softmax', 0, scale), [scale]);
  const arcFrames = useMemo(() => simulateHypersphereTraining('arcface', margin, scale), [scale, margin]);
  const frame = arcFrames[iter];
  const metrics = {
    feature: `θ₁ = ${theta}°`, unit: '‖x̂‖ = 1', theta: fmt(a.thetaTargetRad) + ' rad',
    margin: `m = ${margin}`, scale: `s = ${scale}`, train: `第 ${iter} 步`,
  };
  const controls = <>
    {step !== 3 && <>
      <Range label="样本夹角 θ₁" unit="°" min={0} max={180} value={theta} change={setTheta} />
      <Range label="类中心夹角 Δφ" unit="°" min={45} max={150} value={separation} change={setSeparation} />
    </>}
    <Range label="角度间隔 m" unit=" rad" min={0} max={0.7} step={0.01} value={margin} change={setMargin} />
    <Range label="缩放因子 s" min={4} max={64} value={scale} change={setScale} />
    {step === 3 && <>
      <Range label="训练迭代" min={0} max={20} value={iter} change={n => { setPlaying(false); setIter(n); }} />
      <button className={button} onClick={() => { if (iter === 20) setIter(0); setPlaying(!playing); }}>
        {playing ? '暂停' : iter === 20 ? '重新播放' : '播放迭代'}
      </button>
    </>}
  </>;
  let stage, live;
  if (step === 0) {
    stage = <>
      <div className={card}>
        <div className="grid grid-cols-2">
          <Circle params={soft} theta={theta} separation={separation} />
          <Circle params={arc} theta={theta} separation={separation} />
        </div>
        <ZoneLegend />
      </div>
      <Stats items={[['真实类 1 概率 · Softmax', (b.softmaxProb * 100).toFixed(2) + '%'],
        ['真实类 1 概率 · ArcFace', (a.softmaxProb * 100).toFixed(2) + '%']]} />
      <p>虚线平分两类方向。样本靠近边界时，侧脸或遮挡带来的小扰动就可能改变分类。开集识别还要区分训练时没见过的人，因此需要留出角度裕度。</p>
      <Timeline />
    </>;
    live = { label: '同一个类 1 样本', expression: `θ₁ = ${theta}°，θ₂ = ${other}°，m ≈ ${(margin / radians).toFixed(1)}°`,
      result: `Softmax 损失 ${fmt(b.crossEntropyLoss)} → ArcFace 损失 ${fmt(a.crossEntropyLoss)}` };
  } else if (step === 1) {
    stage = <>
      <div className={card}>
        <h3 className="font-bold">拖动上半圆的样本方向 · 真实类为 W₁</h3>
        <Circle params={arc} theta={theta} separation={separation} move={setTheta} />
        <ZoneLegend />
      </div>
      <Stats items={[[ 'θ₁ + m', (theta + margin / radians).toFixed(1) + '°' ], ['θ₂', other + '°'],
        ['类 1 概率', (a.softmaxProb * 100).toFixed(2) + '%'], ['交叉熵', fmt(a.crossEntropyLoss)]]} />
      <p>两类方向固定时，增加 m 会收窄达标区。s 同时放大两类得分，改变置信度和梯度，边界位置保持不变。琥珀区表示训练时仍有额外惩罚。</p>
      {theta + margin / radians > 180 && <p className="text-amber-700">θ₁ + m 超过 π，使用单调延拓 cos(θ₁) − m sin(m)，防止得分回升。</p>}
    </>;
    live = [
      { label: '① 特征和权重归一化', expression: 'x̂ = x / 3，Ŵ₁ = (2, 0) / 2',
        result: `x̂ = (${fmt(x[0])}, ${fmt(x[1])})，Ŵ₁ = (1, 0)` },
      { label: '② 点积转夹角', expression: `θ₁ = arccos(${fmt(dot)})`, result: `= ${fmt(a.thetaTargetRad)} rad = ${theta}°` },
      { label: '③ 只惩罚真实类', expression: `θ₁ + m = ${fmt(a.thetaTargetRad)} + ${margin} rad`,
        result: `ψ(θ₁) = ${fmt(a.marginModifiedCos)}` },
      { label: '④ 缩放、Softmax 和交叉熵', expression: `z₁ = ${scale} × ${fmt(a.marginModifiedCos)} = ${fmt(a.targetLogit)}，z₂ = ${fmt(a.otherLogit)}`,
        result: `P₁ = ${a.softmaxProb.toPrecision(4)}，−log P₁ = ${fmt(a.crossEntropyLoss)}` },
    ];
  } else if (step === 2) {
    stage = <>
      <Comparison scale={scale} margin={margin} theta={theta} separation={separation} />
      <p>SphereFace 取 m₁ = 2，展示原始乘角余弦的周期性。CosFace 取 m₃ = 0.35。ArcFace 取 m₂ = {margin} rad，超过 π 时启用单调延拓。</p>
    </>;
    live = { label: `当前采样 θ = ${theta}°，竞争类固定为 ${other}°`,
      expression: `目标得分 = ${scale} × ${fmt(a.marginModifiedCos)} = ${fmt(a.targetLogit)}`,
      result: `竞争得分 ${fmt(a.otherLogit)} · 损失 ${fmt(a.crossEntropyLoss)}` };
  } else {
    stage = <>
      <div className="grid grid-cols-2 gap-2">
        <TrainingCircle name="Softmax" frame={softFrames[iter]} />
        <TrainingCircle name="ArcFace" frame={frame} />
      </div>
      <p>方块标出四个固定类中心的方向，每种颜色有 10 个单位向量。角偏差取样本与所属中心夹角的平均值，空带取异类样本间的最小夹角。</p>
      <div className={card}>
        <h3 className="font-bold">类内平均角偏差随迭代的变化</h3>
        <MetricChart height={190} option={{
          animation: false, legend: { top: 0 }, grid: { left: 42, top: 36, bottom: 26, right: 14 },
          tooltip: { trigger: 'axis' }, xAxis: { type: 'category', data: arcFrames.map(f => f.iter) },
          yAxis: { type: 'value', axisLabel: { formatter: '{value}°' } },
          series: [softFrames, arcFrames].map((frames, i) => ({
            type: 'line', name: i ? 'ArcFace' : 'Softmax', color: i ? red : indigo,
            data: frames.slice(0, iter + 1).map(f => +f.meanSpreadDeg.toFixed(2)),
          })),
        }} />
      </div>
    </>;
    live = { label: `第 ${iter} 步 · ArcFace`, expression: `类内角方差 ${arcFrames[0].angleVariance.toFixed(1)} → ${frame.angleVariance.toFixed(1)} 平方度`,
      result: `最小类间空带 ${frame.minGapDeg.toFixed(2)}°`, verdict: '四类交叉熵解析梯度 · 单位范数保持为 1' };
  }
  return <FaceLesson chart={chart} steps={ARC_STEPS} title="ArcFace 加性角度间隔损失"
    step={step} select={n => { setPlaying(false); setStep(n); }} reset={reset}
    metrics={metrics} stage={stage} controls={controls} live={live} bottom={step === 2 && <LossTable />} />;
}
