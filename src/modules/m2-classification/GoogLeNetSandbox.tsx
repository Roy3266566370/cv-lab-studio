import { useState } from 'react';
import { Link } from 'react-router-dom';
import { chapterPath } from '../../core/registry';
import { CLASSIC_CNN_BENCHMARK, compareGapVsFc, computeInceptionComparison, INCEPTION_3A } from '../../core/algorithms/classicCnn';
import { Bars, button, fmt, palette, pct, Range, Stats, type SandboxProps } from './ClassicCnnUi';

type ModuleProfile = ReturnType<typeof computeInceptionComparison>['naive'];

function Paths({ profile, reduced, inC, active, select }: {
  profile: ModuleProfile; reduced: boolean; inC: number; active: number; select: (i: number) => void;
}) {
  return <svg viewBox="0 0 520 225" className="w-full" aria-label="Inception 四路并行与通道拼接">
    <text x="260" y="16" textAnchor="middle" fill="#334155" fontWeight="700">28 × 28 × {inC}</text>
    {profile.branches.map((b, i) => {
      const x = 65 + i * 130;
      const chosen = active === i;
      const color = palette[i];
      const pre = b.reduce ? '1×1 → ' + b.reduce : i === 3 ? '3×3 MaxPool' : '直接输入';
      const main = i === 3 ? (reduced ? '1×1 投影' : '保留通道') : b.name + ' 卷积';
      return <g key={b.name} className="cursor-pointer" role="button" tabIndex={0} aria-pressed={chosen}
        aria-label={b.name + ' 分支'} onMouseEnter={() => select(i)} onFocus={() => select(i)} onClick={() => select(i)}
        onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); select(i); } }}>
        <path d={`M260 23 V32 H${x} V52 M${x} 145 V165 H260 V178`} fill="none" stroke={chosen ? color : '#CBD5E1'} strokeWidth={chosen ? 2.4 : 1.3} />
        <rect x={x - 58} y="48" width="116" height="98" rx="12" stroke={color} strokeWidth={chosen ? 2.4 : 1} fill={color} fillOpacity={chosen ? 0.12 : 0.035} />
        <g textAnchor="middle" fontSize="13" fill="#475569">
          <text x={x} y="70">{pre}</text>
          <text x={x} y="96" fill={color} fontWeight="bold">{main}</text>
          <rect x={x - 39} y="109" width="78" height="26" rx="7" fill={color} fillOpacity={chosen ? 1 : 0.1} />
          <text x={x} y="127" fontWeight="bold" fill={chosen ? 'white' : '#334155'}>{b.outChannels} 通道</text>
        </g>
      </g>;
    })}
    <rect x="62" y="179" width="396" height="36" rx="10" fill="#EEF2FF" />
    <text x="260" y="202" fill="#4338CA" fontWeight="bold" fontSize="14" textAnchor="middle">Depth Concat · 28 × 28 × {profile.totalOutC}</text>
  </svg>;
}

function Evolution() {
  return <section className="spectral-card space-y-3 p-5">
    <h3 className="font-bold">五代 CNN 的结构演进</h3>
    <div className="overflow-x-auto">
      <table className="w-full text-left text-xs leading-6 whitespace-nowrap">
        <thead><tr>{['年份', '实验入口', '层数', '参数量', '分类头', '核心变化'].map(t => <th key={t} className="pr-5">{t}</th>)}</tr></thead>
        <tbody>{CLASSIC_CNN_BENCHMARK.map(m => <tr key={m.entry} className="border-t border-slate-200">
          <td>{m.year}</td>
          <td className="py-2 pr-5"><Link className="font-bold text-indigo-700 underline underline-offset-4" to={chapterPath('ch3-classification', m.entry)}>{m.name}</Link></td>
          <td>{m.depth}</td><td className="mono pr-5">{fmt(m.params)}</td><td className="pr-5">{m.head}</td><td>{m.innovation}</td>
        </tr>)}</tbody>
      </table>
    </div>
    <p className="text-xs leading-relaxed text-slate-600">按主路径带权层计数。LeNet-5 取 MNIST 全通道实现，其余取 ImageNet 千分类。AlexNet 为单流，VGG 无批归一化，GoogLeNet v1 不计辅助头，ResNet-18 含批归一化可训练参数，链接进入课程的 CIFAR-100 看板。</p>
  </section>;
}

export function GoogLeNetSandbox({ step, render }: SandboxProps) {
  const [reduced, setReduced] = useState(true);
  const [cfg, setCfg] = useState(INCEPTION_3A);
  const [active, select] = useState(2);
  const [classes, setClasses] = useState(1000);
  const { naive, bottleneck, macReductionPct, branchSavings } = computeInceptionComparison(cfg);
  const profile = reduced ? bottleneck : naive;
  const b = profile.branches[active];
  const gap = compareGapVsFc(7, 7, 1024, classes);
  const reduction = (value: number) => (value < 0 ? '增加 ' : '节省 ') + pct(Math.abs(value));
  const saving = reduction(macReductionPct);
  const metrics = {
    split: b.name + ' · ' + b.outChannels, concat: profile.totalOutC + ' 通道',
    naive: fmt(naive.totalMacs), reduce: saving, gap: fmt(gap.gapParams), classifier: gap.compressionRatio.toFixed(1) + '× 压缩',
  };
  const toggle = <button type="button" className={button} aria-pressed={reduced} onClick={() => setReduced(!reduced)}>
    {reduced ? '关闭' : '启用'} 1×1 降维
  </button>;
  const mode = reduced ? '瓶颈版' : '直接卷积版';
  const paths = <Paths profile={profile} reduced={reduced} inC={cfg.inC} active={active} select={select} />;

  if (step === 0) return render({
    metrics, controls: <div className="flex items-center gap-3 text-xs"><strong>Inception v1 · {mode}</strong>{toggle}</div>,
    stage: <>
      {paths}
      <Stats items={[[ '当前分支', b.name], ['局部感受野', b.kernel + '×' + b.kernel], ['贡献通道', b.outChannels], ['参数量', fmt(b.params)], ['MACs', fmt(b.macs)]]} />
      <p>悬停或点击分支查看贡献。3a 模块的四路都保持空间尺寸。1×1 在每个像素处混合通道，较大的核与最大池化分别提取不同范围的特征。</p>
    </>,
    live: { label: mode + ' · ' + b.name + ' 分支贡献 ' + b.outChannels + ' 通道',
      expression: profile.branches.map(path => path.outChannels).join(' + '), result: '拼接输出 28 × 28 × ' + profile.totalOutC },
  });

  if (step === 1) return render({
    metrics,
    controls: <>
      <div className="flex flex-wrap items-center gap-2 text-xs"><strong>{mode}</strong>{toggle}</div>
      <Range label="输入通道 inC" min={64} max={512} step={16} value={cfg.inC} change={inC => setCfg({ ...cfg, inC })} />
      <Range label="3×3 前通道 b3Reduce" min={8} max={192} step={8} value={cfg.b3Reduce} change={b3Reduce => setCfg({ ...cfg, b3Reduce })} />
      <Range label="5×5 前通道 b5Reduce" min={4} max={96} step={4} value={cfg.b5Reduce} change={b5Reduce => setCfg({ ...cfg, b5Reduce })} />
    </>,
    stage: <>
      <Stats items={[[mode + ' · 参数', fmt(profile.totalParams)], ['MACs', fmt(profile.totalMacs)], ['约合 FLOPs', fmt(profile.flops)],
        ['启用后 MACs', <span className={macReductionPct < 0 ? 'text-rose-700' : 'text-emerald-700'}>{saving}</span>]]} />
      <Bars labels={profile.branches.map(path => path.name)} unit="M" series={[
        { name: '直接卷积 · MACs', data: naive.branches.map(path => path.macs / 1e6), color: !reduced ? '#D97706' : '#CBD5E1' },
        { name: '瓶颈版 · MACs', data: bottleneck.branches.map(path => path.macs / 1e6), color: reduced ? '#4F46E5' : '#CBD5E1' },
      ]} />
      {paths}
      <p>默认采用原论文 3a 配置。两组柱始终对照，彩色为当前方案。1 MAC ≈ 2 FLOPs，忽略池化比较和偏置加法。投影通道过多时，瓶颈也可能增加计算量。</p>
    </>,
    live: [
      { label: mode + ' · 5×5 分支 MACs',
        expression: reduced ? `28² × (${cfg.inC} × ${cfg.b5Reduce} + 25 × ${cfg.b5Reduce} × ${cfg.b5Out})` : `28² × 25 × ${cfg.inC} × ${cfg.b5Out}`,
        result: fmt(profile.branches[2].macs), verdict: '5×5 分支启用后' + reduction(branchSavings[2]!) },
      { label: '四路总量 · 直接卷积 → 瓶颈版',
        expression: `参数 ${fmt(naive.totalParams)} → ${fmt(bottleneck.totalParams)}`,
        result: `MACs ${fmt(naive.totalMacs)} → ${fmt(bottleneck.totalMacs)}`, verdict: saving, verdictTone: macReductionPct < 0 ? 'danger' : 'success' },
    ],
  });

  return render({
    metrics, bottom: <Evolution />,
    controls: <Range label="分类数" min={100} max={1000} step={100} value={classes} change={setClasses} />,
    stage: <>
      <Stats items={[[ '3 FC 参数', fmt(gap.fcParams)], ['GAP + FC 参数', fmt(gap.gapParams)], ['压缩倍数', gap.compressionRatio.toFixed(1) + '×']]} />
      <Bars labels={['展平 + 3 FC', 'GAP + FC']} unit="M" series={[{ name: '分类头参数', data: [gap.fcParams / 1e6, gap.gapParams / 1e6], color: ['#D97706', '#059669'] }]} />
      <div className="space-y-1 rounded-xl bg-slate-50 p-3">
        <p>同一输入 7×7×1024，分类头均计偏置</p>
        <p className="mono font-bold text-amber-700">展平 {fmt(gap.flattened)} → 4096 → 4096 → {classes}</p>
        <p className="mono font-bold text-emerald-700">GAP 1024 → {classes}</p>
      </div>
      <p>全局平均池化消除了每个空间位置的独立权重。多分支仍会增加实现复杂度，训练时还需要显存保存各路激活供反向传播。</p>
    </>,
    live: { label: '每个通道对 7×7 个位置求平均', expression: `(1024 + 1) × ${classes}`, result: fmt(gap.gapParams) + ' 个参数', verdict: metrics.classifier },
  });
}
