import { useId } from 'react';
import { MetricChart } from '../../components/charts/MetricChart';

const PLAIN_COLOR = '#dc274c';
const SKIP_COLOR = '#047857';

const formatGradient = (value: number) =>
  value < 0.001 ? value.toExponential(2) : Number(value.toPrecision(3)).toString();
const gradientHeight = (value: number) => value <= 1 ? value : 1 + Math.log10(value);

interface ResidualGradientLabProps {
  depth: number;
  alpha: number;
  shortcut: boolean;
  onDepthChange: (depth: number) => void;
  onAlphaChange: (alpha: number) => void;
  onShortcutChange: (shortcut: boolean) => void;
}

export function ResidualGradientLab({
  depth, alpha, shortcut, onDepthChange, onAlphaChange, onShortcutChange,
}: ResidualGradientLabProps) {
  const id = useId();
  const layers = Array.from({ length: depth }, (_, i) => {
    const distance = depth - 1 - i;
    // 每个完整残差块跨两层，块内中间点仍需回传过一个单层因子。
    const blockGradient = (1 + alpha ** 2) ** Math.floor(distance / 2);
    return {
      layer: i + 1,
      plain: alpha ** distance,
      residual: blockGradient * (distance % 2 === 0 ? 1 : alpha),
    };
  });
  const axisMax = Math.ceil(gradientHeight(Math.max(...layers.map((layer) => layer.residual))));
  const chartSeries = (key: 'plain' | 'residual', name: string, color: string, active: boolean) => ({
    name,
    type: 'bar',
    barMaxWidth: 14,
    itemStyle: { color, opacity: active ? 1 : 0.44, borderRadius: [2, 2, 0, 0] },
    data: layers.map(({ [key]: gradient }) => ({ value: gradientHeight(gradient), gradient })),
  });

  return (
    <section aria-label="反向梯度传播互动沙盒" className="w-full min-w-0 space-y-3 rounded-xl border border-slate-200 bg-white p-3 text-slate-800 sm:p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-bold">反向梯度传播互动沙盒</h3>
        <button type="button" role="switch" aria-checked={shortcut} aria-label="恒等捷径 +x"
          onClick={() => onShortcutChange(!shortcut)}
          className={`cursor-pointer rounded-full border px-3 py-1 text-xs font-semibold focus-visible:outline-2 ${shortcut
            ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
            : 'border-rose-200 bg-rose-50 text-rose-800'}`}>
          {shortcut ? 'ResNet · 连接 +x' : '普通网络 · 断开 +x'}
        </button>
      </div>

      <div className="grid gap-2 sm:grid-cols-2">
        <label className="grid gap-1 rounded-lg bg-slate-50 px-2.5 py-1.5 text-xs font-semibold">
          <span className="flex justify-between gap-2"><span>网络深度 L</span><output className="mono">{depth} 层</output></span>
          <input type="range" aria-label="网络深度 L" min={4} max={34} value={depth}
            onChange={(event) => onDepthChange(Number(event.target.value))} className="w-full cursor-pointer accent-indigo-600" />
        </label>
        <label className="grid gap-1 rounded-lg bg-slate-50 px-2.5 py-1.5 text-xs font-semibold">
          <span className="flex justify-between gap-2"><span>单层梯度衰减系数 α</span><output className="mono">{alpha.toFixed(2)}</output></span>
          <input type="range" aria-label="单层梯度衰减系数 α" min={0.2} max={1} step={0.05} value={alpha}
            onChange={(event) => onAlphaChange(Number(event.target.value))} className="w-full cursor-pointer accent-indigo-600" />
        </label>
      </div>

      <svg role="img" aria-label={shortcut ? '残差块恒等捷径数据流' : '普通网络反向梯度路径'}
        viewBox="0 0 460 112" className="w-full rounded-lg border border-slate-200 bg-slate-50">
        <defs>
          <marker id={`${id}-forward`} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto">
            <path d="M0 0 L8 4 L0 8Z" fill="context-stroke" />
          </marker>
        </defs>
        <text x="23" y="40" fill="#334155" fontSize="13" fontWeight="700">x</text>
        <text x="424" y="40" fill="#334155" fontSize="13" fontWeight="700">y</text>
        {[[36, 78], [192, 220], [334, 363], [386, 413]].map(([start, end]) => (
          <path key={start} d={`M${start} 36H${end}`} fill="none" stroke="#64748b"
            strokeWidth="1.5" markerEnd={`url(#${id}-forward)`} />
        ))}
        <rect x="80" y="23" width="112" height="26" rx="5" fill="#e0e7ff" />
        <rect x="222" y="23" width="112" height="26" rx="5" fill="#e0e7ff" />
        <g fill="#3730a3" fontSize="9.5" fontWeight="600" textAnchor="middle">
          <text x="136" y="40">3×3 Conv · BN · ReLU</text>
          <text x="278" y="40">3×3 Conv · BN</text>
        </g>
        {shortcut ? (
          <>
            <path d="M52 36V67H375V48" fill="none" stroke={SKIP_COLOR} strokeWidth="2" markerEnd={`url(#${id}-forward)`} />
            <circle r="3" fill={SKIP_COLOR} className="motion-reduce:hidden" aria-hidden="true">
              <animateMotion dur="1.8s" repeatCount="indefinite" path="M52 36V67H375V48" />
            </circle>
            <circle cx="375" cy="36" r="11" fill="#d1fae5" stroke={SKIP_COLOR} />
            <text x="375" y="40" textAnchor="middle" fontSize="13" fontWeight="700" fill={SKIP_COLOR}>+</text>
          </>
        ) : (
          <>
            <path d="M52 36V67H200 M229 67H375V36" stroke="#94a3b8" fill="none" strokeDasharray="4 4" />
            <path d="M210 63l8 8m0-8l-8 8" stroke={PLAIN_COLOR} strokeWidth="1.5" />
            <path d="M366 36H385" stroke="#64748b" strokeWidth="1.5" />
          </>
        )}
        <text x="271" y="61" textAnchor="middle" fontSize="10" fill={shortcut ? SKIP_COLOR : '#64748b'}>
          {shortcut ? '恒等捷径 +x' : '捷径已断开'}
        </text>
        {Array.from({ length: 8 }, (_, i) => {
          const x = 42 + i * 51;
          const signal = alpha ** ((7 - i) * (depth - 1) / 7);
          return <path key={x} d={`M${x + 33} 86H${x}m6-4l-6 4 6 4`} fill="none" strokeWidth="2"
            stroke={shortcut ? SKIP_COLOR : PLAIN_COLOR} opacity={shortcut ? 0.85 : 0.1 + 0.9 * signal ** 0.3} />;
        })}
        <text x="22" y="104" fontSize="10" fill="#475569">浅层</text>
        <text x="230" y="104" fontSize="10" fill="#475569" textAnchor="middle">反向梯度 ←</text>
        <text x="438" y="104" fontSize="10" fill="#475569" textAnchor="end">输出端</text>
      </svg>

      <div role="group" aria-label="第 1 层梯度" className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs">
        <span className="font-semibold">第 1 层梯度</span>
        <span className="text-rose-700">普通网络 <strong className="mono">{formatGradient(layers[0].plain)}</strong></span>
        <span className="text-emerald-800">ResNet <strong className="mono">{formatGradient(layers[0].residual)}</strong></span>
      </div>
      <MetricChart height={150} option={{
        animation: false,
        grid: { left: 42, right: 8, top: 9, bottom: 24 },
        tooltip: {
          trigger: 'axis',
          formatter: (items: Array<{ axisValueLabel: string; seriesName: string; data: { gradient: number } }>) =>
            [`第 ${items[0].axisValueLabel} 层`, ...items.map((item) => `${item.seriesName} ${formatGradient(item.data.gradient)}`)].join('<br>'),
        },
        xAxis: { type: 'category', data: layers.map(({ layer }) => String(layer)), axisLabel: { showMinLabel: true, showMaxLabel: true } },
        yAxis: {
          type: 'value', min: 0, max: axisMax, interval: 1,
          axisLabel: { formatter: (value: number) => value <= 1 ? String(value) : (10 ** (value - 1)).toLocaleString('en-US') },
        },
        series: [chartSeries('plain', '普通网络', PLAIN_COLOR, !shortcut), chartSeries('residual', 'ResNet', SKIP_COLOR, shortcut)],
      }} />
      <p className="text-[11px] leading-relaxed text-slate-600">
        输出端梯度取 1。普通层每步乘 α，完整残差块每两层乘 1 + α²。纵轴在 1 以内按线性显示，超过 1 按对数显示。
      </p>
    </section>
  );
}
