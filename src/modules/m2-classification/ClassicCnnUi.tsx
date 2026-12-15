import type { ReactNode } from 'react';
import { MetricChart } from '../../components/charts/MetricChart';
import type { LiveSubstitutionBlock } from '../../components/workbench/FormulaCodeCard';

export interface SandboxProps {
  step: number;
  render: (slots: {
    controls: ReactNode;
    stage: ReactNode;
    live: LiveSubstitutionBlock | LiveSubstitutionBlock[];
    metrics: Record<string, string>;
    bottom?: ReactNode;
  }) => ReactNode;
}

export const fmt = (n: number) => n.toLocaleString('en-US');
export const pct = (n: number) => n.toFixed(1) + '%';
export const palette = ['#4F46E5', '#059669', '#D97706', '#0891B2'];
export const button = 'cursor-pointer rounded-lg border border-indigo-200 bg-white px-3 py-1.5 text-xs font-semibold text-indigo-700 hover:bg-indigo-50 aria-pressed:border-indigo-600 aria-pressed:bg-indigo-600 aria-pressed:text-white active:scale-[.98]';

export function Range({ label, min, max, step = 1, value, change }: {
  label: string; min: number; max: number; step?: number; value: number; change: (value: number) => void;
}) {
  return <label className="block space-y-1 text-xs font-semibold">
    <span className="flex justify-between">{label}<span className="mono text-indigo-700">{value}</span></span>
    <input type="range" aria-label={label} className="w-full cursor-pointer accent-indigo-600"
      {...{ min, max, step, value }} onChange={e => change(e.currentTarget.valueAsNumber)} />
  </label>;
}

export function Stats({ items }: { items: [string, ReactNode][] }) {
  return <dl aria-live="polite" className="flex flex-wrap gap-x-5 gap-y-2 rounded-xl bg-[var(--bg-surface-alt)] px-4 py-3">
    {items.map(([label, value]) => <div key={label} className="grow">
      <dt className="text-[11px] text-slate-600">{label}</dt>
      <dd className="mono text-sm font-bold text-indigo-700">{value}</dd>
    </div>)}
  </dl>;
}

export function Bars({ labels, series, unit }: {
  labels: string[]; series: { name: string; data: number[]; color: string | string[] }[]; unit: string;
}) {
  return <MetricChart height={200} option={{
    animation: false, tooltip: { trigger: 'axis', valueFormatter: (v: number) => fmt(v) + unit },
    legend: { show: series.length > 1, top: 0 }, grid: { top: 36, left: 4, right: 6, bottom: 4, containLabel: true },
    xAxis: { type: 'category', data: labels, axisLabel: { fontSize: 11, interval: 0 } },
    yAxis: { type: 'value', axisLabel: { formatter: '{value}' + unit } },
    series: series.map(({ name, data, color }) => ({
      name, type: 'bar', barMaxWidth: 38,
      itemStyle: { color: typeof color === 'string' ? color : color[0], borderRadius: [5, 5, 0, 0] },
      data: data.map((value, i) => ({ value, itemStyle: { color: typeof color === 'string' ? color : color[i] } })),
    })),
  }} />;
}
