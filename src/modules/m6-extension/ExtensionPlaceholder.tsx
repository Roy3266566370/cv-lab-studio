import React, { useState } from 'react';
import { Puzzle, FileCode2, PlusCircle, CheckCircle2 } from 'lucide-react';
import { AlgorithmWorkbench } from '../../components/workbench/AlgorithmWorkbench';
import { CanvasViewport } from '../../components/workbench/CanvasViewport';
import { FormulaCodeCard } from '../../components/workbench/FormulaCodeCard';
import type { PipelineStep } from '../../core/types';

const EXT_STEPS: PipelineStep[] = [
  {
    id: 'step-dir',
    title: '创建模块组件',
    summary: '在 src/modules/ 下新建实验目录，复用 AlgorithmWorkbench 与 CanvasViewport 解剖台骨架',
    formulaTitle: '步骤 1 · 标准算法实验室组件接口',
    formulaLatex: 'export default function NewVisionLab(): JSX.Element',
    pseudoCode: [
      'import { AlgorithmWorkbench } from "../../components/workbench/AlgorithmWorkbench";',
      'import { CanvasViewport } from "../../components/workbench/CanvasViewport";',
      'export default function OpticalFlowLab() {',
      '  return <AlgorithmWorkbench steps={STEPS} stageSlot={<CanvasViewport>...</CanvasViewport>} />;',
      '}',
    ],
    highlightLines: [0, 3],
  },
  {
    id: 'step-assets',
    title: '放入静态实验包',
    summary: '将新上机的轻量化 JSON 轨迹或压缩样图放入 public/data/m6-xxx/，保持零后端离线可读',
    formulaTitle: '步骤 2 · 静态资产缓存读取',
    formulaLatex: 'const data = await loadJsonAsset<FlowTrace>("data/m6-flow/trace.json")',
    pseudoCode: [
      '// public/data/m6-flow/trace.json (归一化坐标与特征轨迹)',
      'const trace = await loadJsonAsset("data/m6-flow/trace.json");',
      'const frameImg = await loadImageAsImageData("data/m6-flow/frame01.jpg", 480);',
    ],
    highlightLines: [1, 2],
  },
  {
    id: 'step-register',
    title: '声明式追加注册',
    summary: '在 src/core/registry.ts 追加 1 条 ModuleSpec 或 AlgorithmLabSpec，首页图谱与顶栏路由自动生效',
    formulaTitle: '步骤 3 · 零耦合声明式注册',
    formulaLatex: 'MODULE_REGISTRY.push({ id: "m7-tracking", labs: [...] })',
    pseudoCode: [
      '// src/core/registry.ts',
      '{',
      '  id: "m6-extension",',
      '  title: "目标跟踪与三维重建",',
      '  labs: [{ id: "klt-flow", title: "Lucas-Kanade 光流追踪", component: lazy(...) }]',
      '}',
    ],
    highlightLines: [2, 4],
  },
];

export const ExtensionPlaceholder: React.FC = () => {
  const [step, setStep] = useState(0);
  const [darkSlot, setDarkSlot] = useState(true);
  const active = EXT_STEPS[step];

  return (
    <AlgorithmWorkbench
      title="后续上机扩展槽 · 插件化接入演示台"
      subtitle="专为第 7 次及后续新上机（如光流跟踪、相机标定、双目立体匹配）预留的声明式接入模板"
      engine="L1"
      steps={EXT_STEPS}
      currentStep={step}
      onStepChange={setStep}
      stageSlot={
        <CanvasViewport
          width={520}
          height={300}
          darkSlot={darkSlot}
          onDarkSlotChange={setDarkSlot}
          enableAutoCanvasProbe={false}
          captionLeft="提示：切换上方 3 个步骤查看新增上机模块的零耦合接入流程（详见 README-ADD-MODULE.md）"
          captionRight="PLUGGABLE ARCHITECTURE"
        >
          <div className="grid w-full max-w-[500px] grid-cols-1 gap-3 p-2 sm:grid-cols-3">
            {[
              {
                idx: 0,
                icon: FileCode2,
                tag: 'STEP 01',
                name: '新建 Lab 组件',
                desc: '复用画布探针、卷帘对比、步骤播放器与公式卡片',
              },
              {
                idx: 1,
                icon: PlusCircle,
                tag: 'STEP 02',
                name: '导出静态资产',
                desc: '放入 public/data/，无需任何后端接口或数据库',
              },
              {
                idx: 2,
                icon: CheckCircle2,
                tag: 'STEP 03',
                name: '注册表一键挂载',
                desc: '修改 registry.ts 后顶栏、路由、知识图谱自动同步',
              },
            ].map((card) => {
              const Icon = card.icon;
              const isCurrent = step === card.idx;
              return (
                <button
                  key={card.idx}
                  type="button"
                  onClick={() => setStep(card.idx)}
                  className="cursor-pointer rounded-xl border p-4 text-left transition-all"
                  style={
                    isCurrent
                      ? {
                          background: darkSlot
                            ? 'rgba(79, 70, 229, 0.25)'
                            : 'rgba(79, 70, 229, 0.10)',
                          borderColor: 'var(--accent-primary)',
                          color: darkSlot ? '#F8FAFC' : 'var(--text-primary)',
                        }
                      : {
                          background: darkSlot
                            ? 'rgba(30, 41, 59, 0.65)'
                            : 'rgba(255, 255, 255, 0.85)',
                          borderColor: 'rgba(148, 163, 184, 0.28)',
                          color: darkSlot ? '#CBD5E1' : 'var(--text-secondary)',
                        }
                  }
                >
                  <div className="mb-2 flex items-center justify-between">
                    <span className="mono text-[11px] font-bold text-cyan-400">{card.tag}</span>
                    <Icon className="h-4 w-4 text-indigo-400" />
                  </div>
                  <div className="mb-1 text-sm font-bold">{card.name}</div>
                  <div className="text-xs leading-relaxed opacity-85">{card.desc}</div>
                </button>
              );
            })}
          </div>
        </CanvasViewport>
      }
      inspectorSlot={
        <>
          <div className="spectral-panel p-3.5 text-xs">
            <div className="mb-2 flex items-center gap-2 font-bold" style={{ color: 'var(--text-primary)' }}>
              <Puzzle className="h-4 w-4" style={{ color: 'var(--accent-primary)' }} />
              候选扩展方向（课程后续章节预留）
            </div>
            <ul className="space-y-1.5 pl-4" style={{ color: 'var(--text-secondary)' }}>
              <li>Lucas-Kanade 稀疏光流金字塔与卡尔曼滤波目标跟踪（L1 实时算子）</li>
              <li>张正友棋盘格相机标定与内外参畸变矫正沙盒（L1 + L3）</li>
              <li>双目立体视觉极线矫正（Epipolar Geometry）与视差图计算（L1）</li>
            </ul>
          </div>

          <FormulaCodeCard
            title={active.formulaTitle ?? active.title}
            description={active.summary}
            formula={active.formulaLatex ?? ''}
            pseudoCode={active.pseudoCode}
            highlightLines={active.highlightLines}
          />
        </>
      }
    />
  );
};

export default ExtensionPlaceholder;
