import { useMemo, useState } from 'react';
import { MetricChart } from '../../components/charts/MetricChart';
import {
  compareDepthwiseSeparable, computeAsppProfile, computeCascadedDilationCoverage, computeDilatedKernelGrid,
  DEEPLAB_EVOLUTION_SPECS as versions, simulateCrfBoundaryRefinement, type AsppVariant, type DilationRates,
} from '../../core/algorithms/deeplab';
import { DEEPLAB_FLOWCHART as chart } from './flowcharts';
import {
  action, amber, Bars, cyan, fmt, green, indigo, makeSteps, panel, percent, purple, red,
  SegmentationLesson, Slider, Stats, violet,
} from './SegmentationLesson';

export const DEEPLAB_STEPS = makeSteps(chart, [
  ['atrous-grid', 'atrous', '调节采样间距，再比较两种级联方案的覆盖率。',
    'k_{eff}=k+(k-1)(r-1), \\newline Params=k^2 C_{in} C_{out}, \\newline k_{cascade}=1+2Σ_l r_l'],
  ['os-crf', 'stride', '先比较输出网格，再调节双边核观察颜色边界处的概率变化。',
    'E(X)=Σ_i ψ_u(x_i)+Σ_{i<j} ψ_p(x_i,x_j), \\newline ψ_u(x_i)=-log P_{CNN}(x_i)'],
  ['aspp-pyramid', 'aspp', '选择分支，观察哪些采样点落在图外，以及全局池化如何补充上下文。',
    'ASPP_{v3}(F)=Conv_{1×1}(Concat( \\newline B_{1×1}, B_{r=6}, B_{r=12}, B_{r=18}, \\newline Up(GAP(F))))'],
  ['v1-v3plus', 'output', '对照课件中的版本演进，计算逐通道卷积与逐点卷积的总成本。',
    'Ratio_{DW}=(k^2 C_{in}+C_{in} C_{out}) \\newline /(k^2 C_{in} C_{out})=1/C_{out}+1/k^2'],
]);

export const ASPP_V2_FORMULA = 'ASPP_{v2}(F)=Σ_{r ∈ R} B_r(F), \\newline B_r(F)=Conv_{3×3,r}(F)';
const rates = [1, 2, 3, 4, 6];
const modes = ['单层空洞卷积', '两层 r=[2,2]', 'Multi-Grid [1,2,4]'];
const cascades: DilationRates[] = [[2, 2], [1, 2, 4]];
const variants: [AsppVariant, string][] = [['v2-s', 'v2 · ASPP-S'], ['v2-l', 'v2 · ASPP-L'], ['v3', 'v3 · 5 分支含 GAP']];
const colors = [indigo, cyan, purple, amber, green];

function SamplingGrid({ rate, coverage }: {
  rate: number; coverage?: ReturnType<typeof computeCascadedDilationCoverage>;
}) {
  const kernel = computeDilatedKernelGrid(3, rate);
  const { gridSize, center, effectiveKernel } = coverage ?? kernel;
  const start = center - (effectiveKernel - 1) / 2;
  const maxHits = coverage ? Math.max(...coverage.hitCounts.flat()) : 1;
  const side = gridSize * 20;
  return <svg className="mx-auto w-full max-w-[360px]" viewBox={'0 0 ' + side + ' ' + side} role="img"
    aria-label={gridSize + '×' + gridSize + ' 采样网格'}>
    {Array.from({ length: gridSize ** 2 }, (_, i) => {
      const x = i % gridSize;
      const y = Math.floor(i / gridSize);
      const inside = x >= start && y >= start && x < start + effectiveKernel && y < start + effectiveKernel;
      const hits = coverage ? coverage.hitCounts[y][x] : Number(kernel.points.some(p => p.x === x && p.y === y));
      const color = hits ? (coverage ? green : violet) : inside ? (coverage ? red : '#DDD6FE') : '#E2E8F0';
      return <g key={i} transform={'translate(' + x * 20 + ' ' + y * 20 + ')'}>
        <title>({x}, {y}) · {hits} 次</title>
        <rect x="1" y="1" width="18" height="18" rx="3" fill={color}
          opacity={hits ? 0.34 + 0.66 * hits / maxHits : inside && coverage ? 0.26 : 0.68} />
        {inside && coverage && <text x="10" y="14" fontSize="11" textAnchor="middle"
          fill={!hits ? '#9F1239' : hits / maxHits > 0.4 ? 'white' : '#064E3B'}>{hits}</text>}
        {!coverage && hits > 0 && <circle cx="10" cy="10" r="3" fill="white" />}
      </g>;
    })}
    <rect x={start * 20} y={start * 20} width={effectiveKernel * 20} height={effectiveKernel * 20}
      stroke={amber} strokeWidth="2.5" rx="4" fill="none" />
  </svg>;
}

function StridePanel({ stride, change }: { stride: number; change: (n: number) => void }) {
  return <div className="grid grid-cols-3 gap-2">
    {[32, 16, 8].map(os => {
      const size = 512 / os;
      return <button key={os} className={action} aria-pressed={os === stride} onClick={() => change(os)}>
        OS = {os}
        <svg viewBox="0 0 128 128" aria-hidden="true" className="mx-auto my-1 w-full max-w-24 rounded-md">
          <defs>
            <pattern id={'stride-' + os} width={128 / size} height={128 / size} patternUnits="userSpaceOnUse">
              <rect width={128 / size} height={128 / size} fill="none" stroke="white" strokeWidth="0.65" />
            </pattern>
          </defs>
          <rect width="128" height="128" fill="#CBD5E1" />
          {Array.from({ length: size }, (_, i) => {
            const width = Math.round(size * (0.52 + 0.17 * Math.sin((i + 0.5) / size * 7)));
            return <rect key={i} x="0" y={i * 128 / size} width={width * 128 / size} height={128 / size} fill={purple} />;
          })}
          <rect width="128" height="128" fill={'url(#stride-' + os + ')'} />
        </svg>
        {size}×{size}
      </button>;
    })}
  </div>;
}

function CrfChart({ model }: { model: ReturnType<typeof simulateCrfBoundaryRefinement> }) {
  return <div className={panel}>
    <h3 className="font-bold">Dense CRF · 沿边界法线的一维切片</h3>
    <MetricChart height={218} option={{
      animation: false, color: [amber, indigo, green], legend: { top: 4, textStyle: { fontSize: 11 } },
      tooltip: { trigger: 'axis', valueFormatter: (n: number) => n.toFixed(3) },
      grid: { left: 4, right: 14, top: 41, bottom: 8, containLabel: true },
      xAxis: { type: 'value', min: -24, max: 24, interval: 8 },
      yAxis: { type: 'value', min: 0, max: 1 },
      series: [model.intensity, model.cnn, model.crf].map((ys, i) => ({
        type: 'line', name: ['亮度', 'CNN 前景概率', 'CRF 后验'][i], showSymbol: false,
        lineStyle: { width: 2.5, type: i ? 'solid' : 'dashed' }, data: ys.map((v, j) => [model.x[j], v]),
      })),
    }} />
    <p>横轴为距真实边界的像素偏移，左暗右亮。清晰度取边界两侧相邻像素的前景概率差。</p>
  </div>;
}

type Branch = ReturnType<typeof computeAsppProfile>['branches'][number];

function FieldScene({ branch, size }: { branch: Branch; size: number }) {
  const gap = branch.kind === 'gap';
  const field = branch.effectiveKernel;
  const start = (size - field) / 2;
  const samples = branch.kind === 'atrous' ? computeDilatedKernelGrid(3, branch.rate, size).points :
    [{ x: Math.floor(size / 2), y: Math.floor(size / 2) }];
  return <svg className="mx-auto w-full max-w-[332px]" viewBox="-9 -9 51 51" role="img" aria-label={branch.label + ' 感受野'}>
    <defs><pattern id="aspp-cells" width="1" height="1" patternUnits="userSpaceOnUse">
      <path d="M0 1V0H1" fill="none" stroke="white" strokeWidth=".09" />
    </pattern></defs>
    <rect x="-9" y="-9" width="51" height="51" fill="#F1F5F9" rx="1.5" />
    <rect width={size} height={size} fill="#DBEAFE" />
    <path d="M0 21L7 12L15 22L24 9L33 20V33H0Z" fill="#94A3B8" />
    <path d="M0 24Q16 20 33 25V33H0Z" fill="#99F6E4" />
    <g fill="#5B21B6">
      <path d="M11 16L16.5 11L22 16V23H11Z" />
      <path d="M4 25V20H3L5 15L7 20H6V25Z" />
      <circle cx="26" cy="26" r="1.6" />
    </g>
    <rect width={size} height={size} fill="url(#aspp-cells)" stroke="#475569" strokeWidth=".18" />
    <rect x={start} y={start} width={field} height={field} fill={gap ? green : amber} fillOpacity=".14"
      stroke={gap ? green : amber} strokeWidth=".35" />
    {!gap && samples.map(p => <circle key={p.x + '-' + p.y} cx={p.x + 0.5} cy={p.y + 0.5} r=".51"
      fill={red} stroke="white" strokeWidth=".14" />)}
  </svg>;
}

function Timeline() {
  const rows: [string, (s: typeof versions[number]) => string][] = [
    ['发表', s => s.publication], ['主干', s => s.backbone], ['空洞卷积', s => s.dilation],
    ['多尺度融合', s => s.aspp], ['全局上下文', s => s.gap ? '全局平均池化' : '无'],
    ['Batch Norm', s => s.bn ? '各分支均有' : '无'], ['CRF 后处理', s => s.crf ? '必须' : '已去除'],
    ['端到端训练', s => s.crf ? '否' : '是'], ['输出步幅', s => s.outputStride],
    ['VOC 2012 mIoU', s => s.miou === null ? '未列出' : s.miou + '%'],
  ];
  const scored = versions.slice(0, 3);
  return <div className={panel}>
    <h3 className="font-bold">VOC 2012 · mIoU (%)</h3>
    <MetricChart height={142} option={{
      animation: false, tooltip: { trigger: 'axis' }, grid: { left: 38, right: 12, top: 24, bottom: 24 },
      xAxis: { type: 'category', data: scored.map(s => s.version) }, yAxis: { type: 'value', min: 65, max: 90 },
      series: [{ type: 'line', color: violet, symbolSize: 7, label: { show: true, formatter: '{c}%' },
        data: scored.map(s => s.miou) }],
    }} />
    <div className="overflow-x-auto">
      <table className="w-full min-w-[490px] text-left text-[11px]">
        <caption className="mb-1 text-left text-slate-500">课件 P53 · v1–v3 对照，P63 补充 v3+ 结构</caption>
        <thead className="bg-violet-100 text-violet-900"><tr><th className="p-1.5">特性</th>
          {versions.map(s => <th className="p-1.5" key={s.version}>{s.version}</th>)}</tr></thead>
        <tbody>{rows.map(([label, value]) => <tr className="even:bg-slate-50" key={label}>
          <th className="px-1.5 py-1">{label}</th>
          {versions.map(s => <td key={s.version} className="px-1.5 py-1">{value(s)}</td>)}
        </tr>)}</tbody>
      </table>
    </div>
  </div>;
}

const defaults = {
  mode: 0, rateIndex: 1, stride: 16, spatial: 5, color: 0.24, sharpness: 5,
  variant: 'v3' as AsppVariant, branchIndex: 2, inC: 256, outC: 256,
};

export default function DeepLabLab() {
  const [step, select] = useState(0);
  const [params, set] = useState(defaults);
  const update = (patch: Partial<typeof defaults>) => set(old => ({ ...old, ...patch }));
  const { mode, rateIndex, stride, spatial, color, sharpness, variant, branchIndex, inC, outC } = params;
  const rate = rates[rateIndex];
  const kernel = computeDilatedKernelGrid(3, rate);
  const coverage = mode ? computeCascadedDilationCoverage(cascades[mode - 1]) : undefined;
  const crf = useMemo(() => simulateCrfBoundaryRefinement(sharpness, spatial, color), [sharpness, spatial, color]);
  const aspp = computeAsppProfile(variant);
  const branch = aspp.branches[branchIndex];
  const cost = compareDepthwiseSeparable(inC, outC);
  const side = 512 / stride;
  const field = coverage?.effectiveKernel ?? kernel.effectiveKernel;
  const metrics = {
    stride: side + '×' + side, atrous: 'r=' + rate + ' · ' + kernel.effectiveKernel + '×' + kernel.effectiveKernel,
    multi: coverage ? percent(coverage.coverage) : '切换级联', aspp: aspp.branches.length + ' 分支',
    gap: aspp.hasBN ? 'GAP + BN' : '无全局分支', output: '节省 ' + percent(cost.savings),
  };
  const controls = [
    <>
      <div className="flex flex-wrap gap-2">{modes.map((label, i) => <button key={label} className={action}
        aria-pressed={mode === i} onClick={() => update({ mode: i })}>{label}</button>)}</div>
      {!coverage ? <>
        <Slider label="膨胀率 r" min={0} max={4} value={rateIndex} display={String(rate)} change={rateIndex => update({ rateIndex })} />
        <p>可选间距 1、2、3、4、6。紫色格为实际采样位置，琥珀框为感受野包络。改变间距时，逐通道对的核权重数量始终为 9。</p>
      </> : <p>每格数字表示从中心输出反向追溯到该位置的路径数。绿色越深，覆盖次数越多。红色零值表示包络内的死角。</p>}
    </>,
    <>
      <Slider label="颜色尺度 σ_color" value={color} min={0.04} max={1} step={0.02} change={color => update({ color })} />
      <Slider label="空间尺度 σ_spatial" value={spatial} min={1} max={12} change={spatial => update({ spatial })} />
      <Slider label="亮度阶跃陡度" value={sharpness} min={0.5} max={10} step={0.5} change={sharpness => update({ sharpness })} />
      <p>一元势来自固定的 CNN 概率。颜色尺度越小，跨越亮度边界的邻居影响越弱。空间尺度越大，距离较远的像素也参与平滑。</p>
      <p>这里单独演示 {crf.iterations} 轮平均场迭代。v3 用多尺度上下文替代独立的 CRF 后处理，实现端到端训练。</p>
    </>,
    <>
      <div className="flex flex-wrap gap-2">{variants.map(([key, name]) =>
        <button key={key} className={action} aria-pressed={variant === key}
          onClick={() => update({ variant: key, branchIndex: key === 'v3' ? 3 : 2 })}>{name}</button>)}</div>
      <p>输入 {aspp.featureSize}×{aspp.featureSize}×{aspp.inC}，每路输出 {aspp.outC} 通道。
        {aspp.hasBN ? 'v3 每路包含 BN，拼接后经 1×1 投影。' : 'v2 将各分支得分相加，拼接宽度仅用于对比。'}
        参数量统计各分支卷积权重与 BN 缩放、平移项。</p>
      <div className={panel}>
        <h3 className="mb-2 font-bold text-violet-800">{branch.label} · {fmt(branch.params)} 个参数</h3>
        <Stats items={[[ '感受野边长', branch.effectiveKernel ], ['全图平均有效权重', percent(branch.validWeightRatio)],
          ['中心有效采样', branch.kind === 'gap' ? '全部位置' : branch.centerWeights + ' / ' + branch.kernel ** 2]]} />
        <p className="mt-2">{branch.kind === 'gap' ? 'Image Pooling 汇总整幅特征图，投影后再上采样，为每个位置提供全局语义。'
          : branch.degenerationRisk ? '感受野达到或超过特征图边长，外围权重可能落入填充区。'
          : '彩色区域表示原特征图，外圈为填充区。红点表示中心输出实际用到的图内位置。'}</p>
      </div>
    </>,
    <>
      <h3 className="font-bold text-violet-800">v3+ 深度可分离卷积 · 32×32 特征图</h3>
      <Slider label="输入通道 C_in" min={32} max={1024} step={32} value={inC} change={inC => update({ inC })} />
      <Slider label="输出通道 C_out" min={32} max={1024} step={32} value={outC} change={outC => update({ outC })} />
      <Stats items={[[ '参数与 MACs 节省', percent(cost.savings) ], ['保留比例', percent(cost.ratio)]]} />
      <div className={panel}>
        <h3 className="font-semibold">3×3 权重数</h3>
        <Bars height={116} items={[[ '标准卷积', cost.standardParams, indigo ], ['深度可分离', cost.separableParams, green]]} />
        <p>逐通道 {fmt(cost.depthwiseParams)} + 逐点 {fmt(cost.pointwiseParams)}</p>
        <p>乘加次数从 {fmt(cost.standardMacs)} 降至 {fmt(cost.separableMacs)}。</p>
      </div>
    </>,
  ];
  const live = [
    coverage ? { label: '包络内覆盖率', expression: coverage.covered + ' / ' + coverage.area,
      result: percent(coverage.coverage) + '，未覆盖 ' + coverage.deadZones + ' 格' }
      : { label: '单层 3×3 核', expression: '3 + 2 × (' + rate + ' − 1)', result: '有效边长 ' + field + '，权重 9 个' },
    { label: '边界两侧概率差', expression: crf.before.toFixed(3) + ' → ' + crf.after.toFixed(3),
      result: '变化量 ' + crf.improvement.toFixed(3) },
    { label: '分支联合宽度', expression: aspp.branches.length + ' × ' + aspp.outC,
      result: aspp.concatChannels + ' 通道，分支共 ' + fmt(aspp.totalParams) + ' 个参数' },
    { label: '计算量比例', expression: '1 / ' + outC + ' + 1 / 9', result: percent(cost.ratio) },
  ];
  const code = [
    coverage ? chart.nodes.find(n => n.id === 'multi')!.code.python : undefined,
    ['unary = -log(p_cnn)', 'q = p_cnn', 'for _ in range(5):', '    message = bilateral(2*q-1, spatial, color)',
      '    q = sigmoid(-log(1-p_cnn) - unary + 3*message)'],
    aspp.hasBN ? [...chart.nodes.find(n => n.id === 'aspp')!.code.python, ...chart.nodes.find(n => n.id === 'gap')!.code.python]
      : ['rates = [' + aspp.rates.join(', ') + ']', 'scores = []', 'for r in rates:',
        '    scores.append(conv(x, 3, dilation=r))', 'out = sum(scores)'],
    undefined,
  ];
  return <SegmentationLesson title="DeepLab 空洞卷积与 ASPP" chart={chart} steps={DEEPLAB_STEPS} step={step}
    select={select} reset={() => set(defaults)} metrics={metrics} controls={controls[step]} live={live[step]} code={code[step]}
    formula={step === 2 && !aspp.hasBN ? ASPP_V2_FORMULA : undefined}>
    {step === 0 && <>
      <Stats items={coverage ? [[ '感受野', field + '×' + field ], ['覆盖格数', coverage.covered + ' / ' + coverage.area],
        ['覆盖率', percent(coverage.coverage)], ['零覆盖死角', coverage.deadZones]]
        : [[ '有效感受野', field + '×' + field ], ['采样点', kernel.points.length], ['单通道核参数', kernel.params]]} />
      <div className={panel}><SamplingGrid rate={rate} coverage={coverage} />
        <p className="mt-2 text-center">{coverage ? coverage.deadZones
          ? '相同间距连续采样，奇数偏移始终无法到达。' : '间距 1、2、4 组合后，包络内每个位置都有采样路径。'
          : '17×17 网格 · 采样间距 ' + rate + ' · 琥珀框内共 ' + field ** 2 + ' 格'}</p>
      </div>
    </>}
    {step === 1 && <>
      <h3 className="font-bold">512×512 输入 · 当前输出 {side}×{side}，共 {fmt(side ** 2)} 个位置</h3>
      <StridePanel stride={stride} change={stride => update({ stride })} />
      <CrfChart model={crf} />
      <Stats items={[[ 'CNN 清晰度', crf.before.toFixed(3) ], ['CRF 清晰度', crf.after.toFixed(3)],
        ['变化量', crf.improvement.toFixed(3)]]} />
    </>}
    {step === 2 && <>
      <Stats items={[[ '分支数', aspp.branches.length ], ['拼接宽度', aspp.concatChannels], ['分支参数总量', fmt(aspp.totalParams)]]} />
      <div className="grid gap-3 sm:grid-cols-[1.25fr_1fr]">
        <div className={panel}>
          <FieldScene branch={branch} size={aspp.featureSize} />
          <p className="mt-2 text-center">{branch.kind === 'gap' ? '绿色覆盖全图' : '琥珀框为感受野，红点为有效采样点'}</p>
        </div>
        <div className={panel}>
          <h3 className="mb-2 font-bold">选择分支 · 参数占比</h3>
          <div className="space-y-1">{aspp.branches.map((b, i) =>
            <button key={b.label} className={action + ' flex w-full flex-wrap justify-between gap-1'} aria-pressed={branchIndex === i}
              onMouseEnter={() => update({ branchIndex: i })} onClick={() => update({ branchIndex: i })}>
              <span>{b.label}</span><span>{percent(b.paramShare)}</span>
            </button>)}</div>
          <Bars height={105} items={aspp.branches.map((b, i) =>
            [b.kind === 'gap' ? 'GAP' : b.kernel === 1 ? '1×1' : 'r' + b.rate, +(b.paramShare * 100).toFixed(1), colors[i]])} />
        </div>
      </div>
      <p className="rounded-lg bg-amber-50 p-3 text-amber-900">
        {branch.centerWeights === 1 && branch.kernel === 3 ? '此分支在中心只用到 1 个权重，退化为 1×1。' :
          '在 33×33 特征图上，r ≥ 17 时中心位置的 3×3 核退化为 1×1。'}
        v3 加入 Image Pooling，补充稀疏采样容易漏掉的全局信息。
      </p>
    </>}
    {step === 3 && <Timeline />}
  </SegmentationLesson>;
}
