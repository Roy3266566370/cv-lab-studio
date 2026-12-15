import { useState } from 'react';
import { compareVggKernelStack, computeVggFamilyProfile, type StackCount, type VggVariant } from '../../core/algorithms/classicCnn';
import { Bars, button, fmt, pct, Range, Stats, type SandboxProps } from './ClassicCnnUi';

const square = (n: number) => n + '×' + n;
const label = (variant: VggVariant) => 'VGG-' + variant.slice(3);

function Field({ ranges }: { ranges: ReturnType<typeof compareVggKernelStack>['ranges'] }) {
  const colors = ['#4F46E5', '#818CF8', '#A5B4FC', '#C7D2FE'];
  return <div className="flex flex-wrap items-center justify-center gap-5">
    <svg viewBox="0 0 216 216" className="w-3/5 max-w-[292px]" role="img" aria-label="9×9 中心感受野">
      {Array.from({ length: 81 }, (_, index) => {
        const x = index % 9;
        const y = Math.floor(index / 9);
        const ring = ranges.findIndex(r => x >= r.start && x <= r.end && y >= r.start && y <= r.end);
        return <rect key={index} x={x * 24 + 1} y={y * 24 + 1} width="22" height="22" rx="4"
          fill={colors[ring] ?? '#EDF1F8'} data-ring={ring + 1} />;
      })}
      <circle cx="108" cy="108" r="5" fill="white" />
    </svg>
    <div className="space-y-3">
      <strong>从输出回推</strong>
      {ranges.map((r, i) => <div key={r.side} className="flex items-center gap-2">
        <span className="h-3 w-3 rounded-sm" style={{ background: colors[i] }} />
        第 {i + 1} 层 <strong className="mono">{square(r.side)}</strong>
      </div>)}
    </div>
  </div>;
}

export function VggSandbox({ step, render }: SandboxProps) {
  const [n, setN] = useState<StackCount>(3);
  const [channels, setChannels] = useState(64);
  const [variant, setVariant] = useState<VggVariant>('vgg16');
  const stack = compareVggKernelStack(n, channels, 56);
  const family = computeVggFamilyProfile(variant);
  const k = stack.equivKernel;
  const kernel = square(k);
  const range = stack.ranges[n - 1];
  const slider = <Range label="堆叠层数 n" min={1} max={4} value={n} change={v => setN(v as StackCount)} />;
  const metrics = {
    kernel: n + ' 层', field: '覆盖 ' + kernel, single: fmt(stack.singleParams),
    stack: '节省 ' + pct(stack.paramReductionPct), blocks: label(variant), head: 'FC 占 ' + pct(family.fcSharePct),
  };
  if (step === 0) return render({
    metrics, controls: slider,
    stage: <>
      <Stats items={[[ '串联方案', n + ' 层 3×3'], ['等效感受野', kernel], ['行列范围', `[${range.start}, ${range.end}]`]]} />
      <Field ranges={stack.ranges} />
      <p>白点为中心输出，颜色由深到浅表示新增的输入像素。步长为 1，每层补一圈零。每叠一层，中心能看到的区域向四边各扩一格。</p>
    </>,
    live: { label: '感受野边长', expression: `2 × ${n} + 1 = ${k}`, result: `${n} 层 3×3 与 1 层 ${kernel} 覆盖相同范围` },
  });

  if (step === 1) return render({
    metrics, controls: <>{slider}<Range label="通道数 C" min={16} max={512} step={16} value={channels} change={setChannels} /></>,
    stage: <>
      <Stats items={[[ '感受野', kernel], ['参数与 MACs 节省', pct(stack.paramReductionPct)], ['ReLU 次数', n + ' 对 1']]} />
      <div className="overflow-x-auto">
        <table className="w-full text-right whitespace-nowrap">
          <thead><tr><th className="text-left">相同输入</th><th>{n} 层 3×3</th><th>1 层 {kernel}</th></tr></thead>
          <tbody>{[
            ['参数量', stack.stackParams, stack.singleParams],
            ['MACs', stack.stackMacs, stack.singleMacs],
            ['ReLU 次数', stack.stackNonlinearities, stack.singleNonlinearities],
          ].map(([title, a, b]) => <tr key={title} className="border-t border-slate-200">
            <td className="py-3 pr-3 text-left">{title}</td>
            <td className="mono px-2 font-bold text-emerald-700">{fmt(Number(a))}</td><td className="mono">{fmt(Number(b))}</td>
          </tr>)}</tbody>
        </table>
      </div>
      <p>按 56×56 特征图、输入输出均为 C 通道计算，保持尺寸，忽略偏置。调大 C，两个方案的参数都按平方增长，节省比例保持不变。</p>
      <p>{n > 1 ? '串联方案能插入更多 ReLU。两种结构覆盖相同区域，但非线性变换次数不同。' : '只有一层时，两个方案完全相同。'}</p>
    </>,
    live: {
      label: '等通道卷积权重', expression: `(${n} × 9 × ${channels}²) / (${k}² × ${channels}²)`,
      result: fmt(stack.stackParams) + ' / ' + fmt(stack.singleParams), verdict: metrics.stack, verdictTone: 'success',
    },
  });

  return render({
    metrics,
    controls: <div className="flex flex-wrap gap-1.5">
      {(['vgg11', 'vgg13', 'vgg16', 'vgg19'] as const).map(v =>
        <button className={button} key={v} aria-pressed={variant === v} onClick={() => setVariant(v)}>{label(v)}</button>)}
    </div>,
    stage: <>
      <Stats items={[[label(variant) + ' 总参数', fmt(family.totalParams)], ['卷积占比', pct(family.convSharePct)], ['FC 占比', pct(family.fcSharePct)]]} />
      <Bars labels={family.distribution.map(l => l.name)} unit="%" series={[{
        name: '参数占比', data: family.distribution.map(l => l.share),
        color: family.distribution.map(l => l.name.startsWith('B') ? '#6366F1' : '#D97706'),
      }]} />
      <div className="flex flex-wrap justify-between gap-2">
        {family.blocks.map(b => <div key={b.name}>
          <strong className="text-indigo-700">{b.name} · {b.depth} 层卷积</strong>
          <div className="mono">{[b.outH, b.outW, b.outC].join('×')}</div>
        </div>)}
      </div>
      <p>标准 224×224 输入，无批归一化，含偏置。蓝紫色是五个卷积块，尺寸取各块池化后的输出。琥珀色是三层全连接，四种配置共用相同的分类头尺寸。</p>
    </>,
    live: { label: label(variant) + ' · 分类头占比', expression: fmt(family.fcParams) + ' / ' + fmt(family.totalParams),
      result: metrics.head, verdict: '卷积参数 ' + fmt(family.convParams) },
  });
}
