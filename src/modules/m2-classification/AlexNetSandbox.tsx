import { useState } from 'react';
import { MetricChart } from '../../components/charts/MetricChart';
import { computeAlexNetProfile, simulateActivationSaturation, simulateDropoutGrid } from '../../core/algorithms/classicCnn';
import { button, fmt, palette, pct, Range, Stats, type SandboxProps } from './ClassicCnnUi';

const precise = (n: number) => n === 0 || n === 1 ? String(n) : n.toExponential(3);
const shape = (h: number, w: number, c: number) => h === 1 ? fmt(c) : [h, w, c].join('×');

function ActivationPlots({ model }: { model: ReturnType<typeof simulateActivationSaturation> }) {
  const { samples, decay, point, names } = model;
  return <>
    <MetricChart height={280} option={{
      animation: false, color: palette, legend: { top: 0, data: names },
      tooltip: { trigger: 'axis' },
      grid: [{ top: 42, left: 36, bottom: 156, right: 18 }, { top: 176, left: 36, bottom: 24, right: 18 }],
      xAxis: [{ type: 'value', min: -6, max: 6 }, { gridIndex: 1, type: 'category', data: decay.map((_, i) => i + 1) }],
      yAxis: [{ type: 'value' }, { gridIndex: 1, type: 'value', min: 0, max: 1, interval: 0.5 }],
      series: names.flatMap((name, i) => [
        { name, type: 'line', showSymbol: false, data: samples.map(s => [s.z, s.values[i]]),
          markPoint: { symbol: 'circle', symbolSize: 9, label: { show: false }, data: [{ coord: [point.z, point.values[i]] }] } },
        { name, type: 'line', xAxisIndex: 1, yAxisIndex: 1, data: decay.map(d => d[i]) },
      ]),
    }} />
    <p>上图为激活值随输入 z 的变化，圆点标出测试位置。下图为梯度残留随深度 L 的变化。</p>
    <div className="grid grid-cols-4 gap-y-1.5 text-right">
      <span className="text-left">函数</span><span>激活值</span><span>一阶导数</span><span>梯度残留</span>
      {names.map((name, i) => <div className="mono contents" key={name}>
        <strong className="text-left" style={{ color: palette[i] }}>{name}</strong>
        <span>{point.values[i].toFixed(4)}</span><span>{point.derivative[i].toFixed(4)}</span>
        <strong>{precise(point.gradient[i])}</strong>
      </div>)}
    </div>
    <p>ReLU 在正半轴保持单位梯度，能缓解饱和并加快训练。负半轴梯度为零，这里零点也取零。试把 z 调到 0，检查 Sigmoid 的最大斜率。</p>
  </>;
}

export function AlexNetSandbox({ step, render }: SandboxProps) {
  const [size, setSize] = useState<224 | 227>(224);
  const [index, select] = useState(0);
  const [compare, setCompare] = useState(false);
  const [z, setZ] = useState(1);
  const [depth, setDepth] = useState(8);
  const [p, setP] = useState(0.5);
  const [seed, setSeed] = useState(42);
  const [training, setTraining] = useState(true);
  const [cell, setCell] = useState(1);
  const profile = computeAlexNetProfile(size);
  const { layers, fc6, lenet } = profile;
  const layer = layers[index];
  const model = simulateActivationSaturation(-6, 6, 121, depth, z);
  const grid = simulateDropoutGrid(4, 8, p, seed, training);
  const selected = grid.cells[cell];
  const metrics = {
    stem: size + '×' + size, pool: shape(fc6.inH, fc6.inW, fc6.inC),
    relu: 'z = ' + z, grad: depth + ' 层连乘',
    drop: '保留 ' + grid.retained + '/32', fc: 'FC6 占 ' + pct(fc6.paramSharePct),
  };

  if (step === 0) return render({
    metrics,
    controls: <div className="flex flex-wrap items-center gap-2 text-xs">
      <strong>输入边长</strong>
      {([224, 227] as const).map(n => <button className={button} key={n} aria-pressed={size === n} onClick={() => setSize(n)}>{n}</button>)}
      <button className={button} aria-pressed={compare} onClick={() => setCompare(!compare)}>对比 LeNet-5</button>
    </div>,
    stage: <>
      <Stats items={[[layer.name + ' 输出', shape(layer.outH, layer.outW, layer.outC)], ['感受野边长', layer.receptiveField],
        ['累计步长', layer.jump], ['参数占比', pct(layer.paramSharePct)], ['MACs 占比', pct(layer.macSharePct)]]} />
      <div className="overflow-x-auto">
        <div className="min-w-[445px]">
          <div className="grid grid-cols-[1.2fr_1.4fr_1.2fr_1.3fr] px-2 pb-1 text-right text-slate-500">
            <span className="text-left">层 / 核大小</span><span>输出张量</span><span>参数量</span><span>MACs</span>
          </div>
          {layers.map((l, i) => <button key={l.id} aria-pressed={i === index} onClick={() => select(i)}
            className="mono grid w-full cursor-pointer grid-cols-[1.2fr_1.4fr_1.2fr_1.3fr] rounded-md px-2 py-1 text-right hover:bg-indigo-50 aria-pressed:bg-indigo-600 aria-pressed:text-white">
            <span className="text-left font-bold">{l.name} {l.kernel > 0 && <small>{l.kernel}×{l.kernel}</small>}</span>
            <span>{shape(l.outH, l.outW, l.outC)}</span>
            <span className={l.id === 'fc6' && i !== index ? 'font-bold text-amber-700' : ''}>{fmt(l.params)}</span><span>{fmt(l.macs)}</span>
          </button>)}
        </div>
      </div>
      <p>ImageNet 单流全通道，5 Conv + 3 FC，含偏置。MaxPool 与激活忽略乘加。理论感受野包含填充区域。</p>
      <Stats items={compare ? [['LeNet-5 · 28×28', fmt(lenet.totalParams) + ' 参数'], ['基准 MACs', fmt(lenet.totalMacs)],
        ['参数倍数', profile.paramRatio.toFixed(1) + '×'], ['乘加倍数', profile.macRatio.toFixed(1) + '×']]
        : [['总参数', fmt(profile.totalParams)], ['总 MACs', fmt(profile.totalMacs)]]} />
    </>,
    live: {
      label: layer.name + ' · ' + shape(layer.inH, layer.inW, layer.inC) + ' 输入',
      expression: layer.kind === 'fc' ? '(' + [layer.inH, layer.inW, layer.inC].join(' × ') + ' + 1) × ' + layer.outC
        : `⌊(${layer.inH} + 2 × ${layer.padding} − ${layer.kernel}) / ${layer.stride}⌋ + 1`,
      result: layer.kind === 'fc' ? fmt(layer.params) + ' 个参数' : '输出边长 = ' + layer.outH,
      verdict: '当前层占全网参数的 ' + pct(layer.paramSharePct),
    },
  });

  if (step === 1) return render({
    metrics,
    controls: <>
      <Range label="测试输入 z₀" min={-6} max={6} step={0.1} value={z} change={setZ} />
      <Range label="网络深度 L" min={2} max={16} value={depth} change={setDepth} />
    </>,
    stage: <ActivationPlots model={model} />,
    live: model.names.map((label, i) => ({
      label: label + ' · z = ' + z, expression: `(${model.point.derivative[i].toPrecision(5)}) ^ ${depth}`,
      result: '梯度残留 ≈ ' + precise(model.point.gradient[i]),
    })),
  });

  return render({
    metrics,
    controls: <>
      <Range label="丢弃率 p" min={0} max={0.8} step={0.05} value={p} change={setP} />
      <div className="flex flex-wrap gap-2">
        <button className={button} aria-pressed={training} onClick={() => setTraining(true)}>训练</button>
        <button className={button} aria-pressed={!training} onClick={() => setTraining(false)}>推理</button>
        <button className={button} onClick={() => setSeed(seed + 1)}>重新采样 · 种子 {seed}</button>
      </div>
    </>,
    stage: <>
      <Stats items={[[training ? '训练保留' : '推理保留', grid.retained + '/32'], ['缩放', grid.scale.toFixed(2) + '×'],
        ['训练均值', grid.trainMean.toFixed(4)], ['推理均值', grid.evalMean.toFixed(4)]]} />
      <div className="grid grid-cols-8 gap-1.5">
        {grid.cells.map((c, i) => <button key={i} aria-pressed={cell === i} aria-label={`神经元 ${i + 1}，输出 ${c.output.toFixed(2)}`}
          onClick={() => setCell(i)}
          className={`mono cursor-pointer rounded-md py-2 text-[10px] aria-pressed:ring-2 aria-pressed:ring-indigo-500 sm:text-xs ${c.mask ? 'bg-emerald-50 text-emerald-800' : 'bg-rose-50 text-rose-700'}`}>
          <span className="block opacity-75">{c.activation.toFixed(2)}</span>
          <strong>{c.mask ? c.output.toFixed(2) : '× 0'}</strong>
        </button>)}
      </div>
      <p>每格上方是原值，下方是输出。红色表示失活。反向缩放使训练输出的期望等于原值，单次采样均值会波动。</p>
      <div className="flex justify-between font-bold"><span>FC6 · {fmt(fc6.params)} 个参数</span><span>{metrics.fc}</span></div>
      <div className="h-2 overflow-hidden rounded-full bg-slate-200"><div className="h-full bg-amber-500" style={{ width: pct(fc6.paramSharePct) }} /></div>
      <p>随机失活缓解过拟合，但不会减少权重。要缩小分类头，可先对每个通道做全局平均池化。</p>
    </>,
    live: {
      label: `神经元 ${cell + 1} · ${training ? '训练' : '推理'}`,
      expression: training ? `${selected.mask} × ${selected.activation.toFixed(5)} / (1 − ${p})` : '直接保留 ' + selected.activation.toFixed(5),
      result: '输出 ≈ ' + selected.output.toFixed(5),
    },
  });
}
