import { useState } from 'react';
import type { AlgorithmLabProps, PipelineStep } from '../../core/types';
import { AlgorithmWorkbench } from '../../components/workbench/AlgorithmWorkbench';
import { AlgorithmFlowchartPanel } from '../../components/workbench/AlgorithmFlowchartPanel';
import { FormulaCodeCard } from '../../components/workbench/FormulaCodeCard';
import { ProcessFlowStrip } from '../../components/workbench/ProcessFlowStrip';
import { ALEXNET_FLOWCHART, GOOGLENET_FLOWCHART, VGG_FLOWCHART } from './flowcharts';
import { AlexNetSandbox } from './AlexNetSandbox';
import { VggSandbox } from './VggSandbox';
import { GoogLeNetSandbox } from './GoogLeNetSandbox';
import { button } from './ClassicCnnUi';

function steps(chart: typeof ALEXNET_FLOWCHART, lessons: [string, string, string, string][]): PipelineStep[] {
  return lessons.map(([id, formulaTitle, summary, formulaLatex], i) => ({
    id, title: chart.nodes.find(n => n.stepIndex === i)!.stepName, formulaTitle, summary, formulaLatex,
  }));
}

export const CLASSIC_LESSONS = {
  alexnet: {
    title: 'AlexNet 深度架构与训练突破', chart: ALEXNET_FLOWCHART, Sandbox: AlexNetSandbox,
    steps: steps(ALEXNET_FLOWCHART, [
      ['arch-scale', '张量尺寸', '选择一层，检查空间尺寸和参数集中在哪一层。', 'H_{out} = ⌊(H_{in} + 2P − K) / S⌋ + 1'],
      ['relu-grad', '激活与梯度', '固定各层输入，只观察激活导数连乘的影响。', 'ReLU(z) = max(0,z), σ′(z) = σ(z)(1 − σ(z)) ≤ 0.25'],
      ['dropout-fc', '随机失活', '训练时放大保留值，推理时保留全部激活。', 'y_{train} = (m ⊙ x)/(1 − p), E[y_{train}] = E[y_{eval}] = x'],
    ]),
  },
  vgg: {
    title: 'VGG 3×3 小核堆叠与感受野', chart: VGG_FLOWCHART, Sandbox: VggSandbox,
    steps: steps(VGG_FLOWCHART, [
      ['rf-equiv', '中心感受野', '逐层回推中心点覆盖的输入像素。', 'RF_n = 2n + 1'],
      ['param-nonlin', '等效核对照', '保持输入和输出等宽，比较权重数量与激活次数。', 'P_{stack} / P_{single} = 9n / (2n + 1)²'],
      ['vgg-family', '家族参数分布', '改变每个卷积块的深度，观察分类头占比。', 'P_{FC} = (25088+1)×4096 + (4096+1)×4096 + (4096+1)×1000'],
    ]),
  },
  googlenet: {
    title: 'GoogLeNet Inception 多尺度与瓶颈', chart: GOOGLENET_FLOWCHART, Sandbox: GoogLeNetSandbox,
    steps: steps(GOOGLENET_FLOWCHART, [
      ['inception-parallel', '多尺度拼接', '选择一条分支，查看它向输出贡献的通道。', 'Out_{Inception} = Concat(B_{1×1}, B_{3×3}, B_{5×5}, B_{pool})'],
      ['bottleneck-1x1', '瓶颈计算量', '调整中间通道，分辨投影开销和大核节省的乘加量。', 'MACs_{5×5,reduce} = HW(C_{in} C_r + 25 C_r C_{out})'],
      ['gap-summary', '全局平均池化', '每个通道只保留一个均值，再接分类器。', 'GAP_c = Σ_{y,x} F_c(y,x)/(HW), ℝ^{H×W×C} → ℝ^C'],
    ]),
  },
};

function Lab({ lesson }: { lesson: typeof CLASSIC_LESSONS[keyof typeof CLASSIC_LESSONS] }) {
  const [step, setStep] = useState(0);
  const [reset, setReset] = useState(0);
  const { title, chart, steps, Sandbox } = lesson;
  const active = steps[step];
  const pair = chart.nodes.filter(n => n.stepIndex === step);
  const { python, pythonHighlight } = pair[step === 0 || active.id === 'dropout-fc' ? 0 : 1].code;
  return <Sandbox key={reset} step={step} render={({ controls, stage, metrics, live, bottom }) =>
    <AlgorithmWorkbench title={title} subtitle="" engine="L1" steps={steps}
      currentStep={step} onStepChange={setStep} enableMacroTour
      toolbarExtra={<button type="button" className={button} onClick={() => setReset(r => r + 1)}>重置参数</button>}
      flowchartSlot={<AlgorithmFlowchartPanel spec={chart} currentStep={step} onStepChange={setStep} liveMetrics={metrics} />}
      stageSlot={<div className="space-y-3 text-xs leading-relaxed text-slate-600">{stage}</div>}
      controlsSlot={controls}
      formulaSlot={<FormulaCodeCard title={active.formulaTitle!} formula={active.formulaLatex!}
        liveSubstitution={live} pseudoCode={python} highlightLines={pythonHighlight} />}
      insightSlot={pair.map(n => <div key={n.id} className="text-sm leading-relaxed text-slate-600">
        <h3 className="mb-1 font-bold text-indigo-700">{n.label}</h3>{n.explanation}
      </div>)}
      defaultInspectorTab="formula"
      stageFooterSlot={<ProcessFlowStrip compact title="实验步骤" currentStep={step} onStepSelect={setStep}
        nodes={steps.map((s, i) => {
          const [first, last] = chart.nodes.filter(n => n.stepIndex === i);
          return { id: s.id, title: s.formulaTitle!, inputLabel: first.label, outputLabel: metrics[last.id],
            previewNode: <svg viewBox="0 0 216 80" className="h-12 w-full" aria-hidden="true">{first.visual?.renderSvg(s.id)}</svg> };
        })} />}
      bottomSlot={bottom} />
  } />;
}

export default function ClassicCnnLab({ focusMode, initialView }: AlgorithmLabProps) {
  const mode = focusMode ?? initialView;
  const key = mode === 'vgg' || mode === 'googlenet' ? mode : 'alexnet';
  return <Lab key={key} lesson={CLASSIC_LESSONS[key]} />;
}
