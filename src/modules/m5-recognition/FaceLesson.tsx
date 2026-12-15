import type { ReactNode } from 'react';
import { AlgorithmWorkbench } from '../../components/workbench/AlgorithmWorkbench';
import { AlgorithmFlowchartPanel, type AlgorithmFlowchartSpec } from '../../components/workbench/AlgorithmFlowchartPanel';
import { FormulaCodeCard, type LiveSubstitutionBlock } from '../../components/workbench/FormulaCodeCard';
import { ProcessFlowStrip } from '../../components/workbench/ProcessFlowStrip';

export const green = '#059669';
export const red = '#E11D48';
export const amber = '#D97706';
export const indigo = '#4F46E5';
export const cyan = '#06B6D4';
export const card = 'rounded-xl border border-slate-200 bg-white/80 p-3';
export const button = 'rounded-lg border border-rose-200 bg-white px-3 py-1.5 text-xs font-semibold text-rose-700 hover:bg-rose-50 aria-pressed:border-rose-600 aria-pressed:bg-rose-600 aria-pressed:text-white cursor-pointer';

export function Range({ label, value, min, max, step = 1, change, unit = '' }: {
  label: string; value: number; min: number; max: number; step?: number; unit?: string; change: (n: number) => void;
}) {
  return <label className="block">
    <span className="flex justify-between font-semibold">{label}<b className="mono text-rose-700">{value}{unit}</b></span>
    <input aria-label={label} type="range" className="mt-1 w-full cursor-pointer" style={{ accentColor: red }}
      {...{ min, max, step, value }} onChange={e => change(e.currentTarget.valueAsNumber)} />
  </label>;
}

export function Stats({ items }: { items: [string, ReactNode][] }) {
  return <dl className="flex flex-wrap gap-x-4 gap-y-2 rounded-xl bg-slate-50 px-3 py-2">
    {items.map(([label, value]) => <div key={label} className="grow">
      <dt className="text-[11px] text-slate-600">{label}</dt>
      <dd className="mono font-bold text-indigo-700">{value}</dd>
    </div>)}
  </dl>;
}

export function lessonSteps(chart: AlgorithmFlowchartSpec, specs: [string, string, string, string, string][]) {
  return specs.map(([id, nodeId, formulaTitle, summary, formulaLatex]) => {
    const node = chart.nodes.find(n => n.id === nodeId)!;
    return { id, node, title: node.stepName, formulaTitle, summary, formulaLatex };
  });
}

interface LessonProps {
  title: string;
  chart: AlgorithmFlowchartSpec;
  steps: ReturnType<typeof lessonSteps>;
  step: number;
  select: (n: number) => void;
  reset: () => void;
  metrics: Record<string, string>;
  stage: ReactNode;
  controls: ReactNode;
  live: LiveSubstitutionBlock | LiveSubstitutionBlock[];
  formula?: string;
  code?: string[];
  bottom?: ReactNode;
  notice?: ReactNode;
}

export function FaceLesson({ title, chart, steps, step, select, reset, metrics, stage, controls, live, formula, code, bottom, notice }: LessonProps) {
  const active = steps[step];
  const { python, pythonHighlight } = active.node.code;
  return <AlgorithmWorkbench title={title} subtitle={chart.subtitle} engine={chart.id === 'lbp-face' ? 'L1+L3' : 'L1'}
    steps={steps} currentStep={step} onStepChange={select} resourceNotice={notice}
    toolbarExtra={<button type="button" className={button} onClick={reset}>重置参数</button>}
    flowchartSlot={<AlgorithmFlowchartPanel spec={chart} currentStep={step} onStepChange={select} liveMetrics={metrics} />}
    stageSlot={<div className="space-y-3 text-xs leading-relaxed text-slate-700">{stage}</div>}
    controlsSlot={<div className="space-y-3 text-xs leading-relaxed text-slate-700">{controls}</div>}
    defaultInspectorTab="formula"
    formulaSlot={<FormulaCodeCard title={active.formulaTitle} formula={formula ?? active.formulaLatex}
      liveSubstitution={live} pseudoCode={code ?? python} highlightLines={pythonHighlight} />}
    insightSlot={chart.nodes.filter(n => n.stepIndex === step).map(n => <div key={n.id} className="text-sm leading-relaxed text-slate-600">
      <h3 className="mb-1 font-bold text-indigo-700">{n.label}</h3>{n.explanation}
    </div>)}
    stageFooterSlot={<ProcessFlowStrip compact title="实验步骤" currentStep={step} onStepSelect={select}
      nodes={steps.map(({ id, node, formulaTitle }) => ({
        id, title: formulaTitle, inputLabel: node.label, outputLabel: metrics[node.id],
        previewNode: <svg viewBox="0 0 216 80" className="h-12 w-full" aria-hidden="true">{node.visual?.renderSvg(id)}</svg>,
      }))} />}
    bottomSlot={bottom} />;
}
