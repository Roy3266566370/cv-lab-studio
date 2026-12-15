import type { ReactNode } from 'react';
import { AlgorithmWorkbench } from '../../components/workbench/AlgorithmWorkbench';
import { AlgorithmFlowchartPanel, type AlgorithmFlowchartSpec } from '../../components/workbench/AlgorithmFlowchartPanel';
import { FormulaCodeCard, type LiveSubstitutionBlock } from '../../components/workbench/FormulaCodeCard';
import { ProcessFlowStrip } from '../../components/workbench/ProcessFlowStrip';
import { MetricChart } from '../../components/charts/MetricChart';

export const violet = '#7C3AED';
export const purple = '#A855F7';
export const cyan = '#06B6D4';
export const indigo = '#4F46E5';
export const green = '#059669';
export const amber = '#D97706';
export const red = '#E11D48';
export const panel = 'min-w-0 rounded-xl border border-slate-200 bg-white/90 p-3';
export const action = 'cursor-pointer rounded-lg border border-violet-200 bg-white px-3 py-2 text-xs font-semibold text-violet-800 hover:bg-violet-50 aria-pressed:border-violet-700 aria-pressed:bg-violet-700 aria-pressed:text-white';
export const fmt = (n: number) => n.toLocaleString('zh-CN');
export const percent = (n: number) => Number((100 * n).toFixed(1)) + '%';

export function Slider({ label, value, min, max, step = 1, change, display }: {
  label: string; value: number; min: number; max: number; step?: number; change: (v: number) => void; display?: string;
}) {
  return <label className="block font-semibold">
    <span className="flex justify-between gap-2">{label}<strong className="mono text-violet-700">{display ?? value}</strong></span>
    <input type="range" aria-label={label} aria-valuetext={display} {...{ value, min, max, step }}
      className="mt-1 w-full cursor-pointer accent-violet-700" onChange={e => change(e.currentTarget.valueAsNumber)} />
  </label>;
}

export function Stats({ items }: { items: [string, ReactNode][] }) {
  return <dl className="flex flex-wrap gap-x-4 gap-y-1.5 rounded-xl bg-violet-50 px-3 py-2">
    {items.map(([k, v]) => <div className="grow" key={k}>
      <dt className="text-[11px] text-slate-600">{k}</dt>
      <dd className="mono text-sm font-bold text-violet-800">{v}</dd>
    </div>)}
  </dl>;
}

export function Bars({ items, height = 164, max }: { items: [string, number, string][]; height?: number; max?: number }) {
  return <MetricChart height={height} option={{
    animation: false, grid: { left: 10, right: 10, top: 26, bottom: 24 },
    tooltip: { trigger: 'axis' },
    xAxis: { type: 'category', data: items.map(([name]) => name), axisLabel: { interval: 0, fontSize: 10 } },
    yAxis: { type: 'value', max, show: false },
    series: [{ type: 'bar', barMaxWidth: 44, label: { show: true, position: 'top', fontSize: 11 },
      data: items.map(([, value, color]) => ({ value, itemStyle: { color, borderRadius: [5, 5, 0, 0] } })) }],
  }} />;
}

export function makeSteps(chart: AlgorithmFlowchartSpec, rows: [string, string, string, string][]) {
  return rows.map(([id, nodeId, summary, formulaLatex]) => {
    const node = chart.nodes.find(n => n.id === nodeId)!;
    return { id, node, title: node.stepName, summary, formulaLatex };
  });
}

interface LessonProps {
  title: string;
  chart: AlgorithmFlowchartSpec;
  steps: ReturnType<typeof makeSteps>;
  step: number;
  select: (index: number) => void;
  reset: () => void;
  metrics: Record<string, string>;
  controls: ReactNode;
  children: ReactNode;
  live: LiveSubstitutionBlock;
  code?: string[];
  formula?: string;
}

export function SegmentationLesson({ title, chart, steps, step, select, reset, metrics, controls, children, live, code, formula }: LessonProps) {
  const current = steps[step];
  const { python, pythonHighlight } = current.node.code;
  // 说明已在流程图标题下展示，避免窄屏重复显示工具栏说明气泡。
  return <AlgorithmWorkbench title={title} subtitle="" engine="L1"
    steps={steps} currentStep={step} onStepChange={select}
    toolbarExtra={<button type="button" className={action} onClick={reset}>重置参数</button>}
    flowchartSlot={<AlgorithmFlowchartPanel spec={chart} currentStep={step} onStepChange={select} liveMetrics={metrics} />}
    stageSlot={<div className="space-y-3 text-xs leading-relaxed text-slate-700">{children}</div>}
    controlsSlot={<div className="space-y-3 text-xs leading-relaxed text-slate-700">{controls}</div>}
    stageFooterSlot={<ProcessFlowStrip compact title="实验步骤" currentStep={step} onStepSelect={select}
      nodes={steps.map(({ id, title, node }) => ({
        id, title, inputLabel: node.label, outputLabel: metrics[node.id],
        previewNode: <svg viewBox="0 0 216 80" aria-hidden="true" className="h-12 w-full">{node.visual?.renderSvg(id)}</svg>,
      }))} />}
    defaultInspectorTab="formula"
    formulaSlot={<FormulaCodeCard title={current.title} formula={formula ?? current.formulaLatex} liveSubstitution={live}
      pseudoCode={code ?? python} highlightLines={code ? undefined : pythonHighlight} />}
    insightSlot={chart.nodes.filter(n => n.stepIndex === step).map(n => <section key={n.id} className="text-sm leading-relaxed text-slate-600">
      <h3 className="mb-1 font-bold text-violet-800">{n.label}</h3>{n.explanation}
    </section>)} />;
}
