import React, { useEffect, useMemo, useState } from 'react';
import { Info, Pause, Sparkles } from 'lucide-react';
import type { EngineTier, PipelineStep } from '../../core/types';
import { PipelineStepper } from './PipelineStepper';

/** 右侧检视区可用的 Tab 标识 */
export type InspectorTabKey = 'analysis' | 'formula' | 'insight';

export interface AlgorithmWorkbenchProps {
  title: string;
  subtitle: string;
  engine: EngineTier;
  steps: PipelineStep[];
  currentStep: number;
  onStepChange: (idx: number) => void;
  isPlaying?: boolean;
  onTogglePlay?: () => void;
  speed?: number;
  onSpeedChange?: (s: number) => void;
  onReset?: () => void;
  toolbarExtra?: React.ReactNode;
  resourceNotice?: React.ReactNode;
  stageSlot: React.ReactNode;
  /** 旧版单栏检视插槽：未传入新槽位时完整保留原渲染方式 */
  inspectorSlot?: React.ReactNode;
  bottomSlot?: React.ReactNode;

  /** 常驻顶部：高频交互控件（参数滑块、一键预设、子步回放条） */
  controlsSlot?: React.ReactNode;
  /** Tab 1「过程演算」：矩阵明细、生命周期诊断、审计面板、局部指标 */
  analysisSlot?: React.ReactNode;
  /** Tab 2「公式与代码」：FormulaCodeCard、数学推导与伪代码 */
  formulaSlot?: React.ReactNode;
  /** Tab 3「原理与观察」：本步解决什么问题、调参看什么现象、结论对比 */
  insightSlot?: React.ReactNode;
  /** 左侧舞台正下方插槽（推荐放置带缩略图的 ProcessFlowStrip） */
  stageFooterSlot?: React.ReactNode;
  /** 主解剖台正上方插槽（推荐放置从输入到输出的 AlgorithmFlowchartPanel） */
  flowchartSlot?: React.ReactNode;
  /** 默认激活的右侧 Tab */
  defaultInspectorTab?: InspectorTabKey;
  /** 开启宏观自动导览：顶栏出现「自动导览」按钮，跨步骤顺序推进并展示导览字幕 */
  enableMacroTour?: boolean;
}

const ENGINE_LABELS: Record<EngineTier, string> = {
  L1: 'L1 · 纯 TS 实时真算引擎',
  L2: 'L2 · 浏览器实时神经网络前向核',
  L3: 'L3 · 真实上机实验数据交互回放',
  'L1+L3': 'L1+L3 · 实时算子 + 真实实验资产',
  'L3+L1': 'L3+L1 · 真实检测资产 + 实时后处理',
};

const ENGINE_SHORT: Record<EngineTier, string> = {
  L1: 'L1',
  L2: 'L2',
  L3: 'L3',
  'L1+L3': 'L1+L3',
  'L3+L1': 'L3+L1',
};

const TAB_LABELS: Record<InspectorTabKey, string> = {
  analysis: '过程演算',
  formula: '公式与代码',
  insight: '原理与观察',
};

export const AlgorithmWorkbench: React.FC<AlgorithmWorkbenchProps> = ({
  title,
  subtitle,
  engine,
  steps,
  currentStep,
  onStepChange,
  isPlaying,
  onTogglePlay,
  speed,
  onSpeedChange,
  onReset,
  toolbarExtra,
  resourceNotice,
  stageSlot,
  inspectorSlot,
  bottomSlot,
  controlsSlot,
  analysisSlot,
  formulaSlot,
  insightSlot,
  stageFooterSlot,
  flowchartSlot,
  defaultInspectorTab = 'analysis',
  enableMacroTour = false,
}) => {
  const activeStep = steps[currentStep] ?? steps[0];
  const [subtitleOpen, setSubtitleOpen] = useState(false);

  // 宏观自动导览：顶部工具栏负责「跨步骤」，与单步内部的微观子步回放相互独立
  const [tourPlaying, setTourPlaying] = useState(false);
  useEffect(() => {
    if (!tourPlaying) return;
    const interval = 2600 / Math.max(0.25, speed ?? 1);
    const id = window.setInterval(() => {
      // 到达末步后停止导览，避免循环播放造成误解
      if (currentStep >= steps.length - 1) {
        setTourPlaying(false);
        return;
      }
      onStepChange(currentStep + 1);
    }, interval);
    return () => window.clearInterval(id);
  }, [tourPlaying, currentStep, steps.length, speed, onStepChange]);

  // 用户手动切步或暂停时结束导览，避免两套播放语义打架
  const handleStepClick = (idx: number) => {
    setTourPlaying(false);
    onStepChange(idx);
  };
  const handleToggleTour = () => {
    if (!tourPlaying) {
      if (currentStep >= steps.length - 1) {
        onStepChange(0);
      }
      // 启动宏观导览前先暂停单步内部动画，避免两个定时器同时推进
      if (isPlaying) onTogglePlay?.();
    }
    setTourPlaying((v) => !v);
  };

  const hasTabbedInspector =
    controlsSlot !== undefined ||
    analysisSlot !== undefined ||
    formulaSlot !== undefined ||
    insightSlot !== undefined;

  // 仅展示有内容的 Tab
  const availableTabs = useMemo(() => {
    const tabs: InspectorTabKey[] = [];
    if (analysisSlot !== undefined) tabs.push('analysis');
    if (formulaSlot !== undefined) tabs.push('formula');
    if (insightSlot !== undefined) tabs.push('insight');
    return tabs;
  }, [analysisSlot, formulaSlot, insightSlot]);

  const [activeTab, setActiveTab] = useState<InspectorTabKey>(defaultInspectorTab);
  // 当默认 Tab 或可用 Tab 变化时，保证当前激活项始终有效
  useEffect(() => {
    if (availableTabs.length === 0) return;
    if (!availableTabs.includes(activeTab)) {
      setActiveTab(availableTabs.includes(defaultInspectorTab) ? defaultInspectorTab : availableTabs[0]);
    }
  }, [availableTabs, activeTab, defaultInspectorTab]);

  const tabContent: Record<InspectorTabKey, React.ReactNode> = {
    analysis: analysisSlot,
    formula: formulaSlot,
    insight: insightSlot,
  };

  return (
    <div className="space-y-3">
      {resourceNotice}
      {/* 紧凑单行工具条：标题 + 引擎徽章 + 说明气泡 + toolbarExtra */}
      <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-2">
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <h2 className="text-base font-bold" style={{ color: 'var(--text-primary)' }}>
            {title}
          </h2>
          <span
            className="mono shrink-0 rounded-full px-2 py-0.5 text-[11px] font-semibold"
            style={{
              background: 'var(--accent-secondary-soft)',
              color: 'var(--accent-secondary)',
            }}
            title={ENGINE_LABELS[engine]}
          >
            {ENGINE_SHORT[engine]}
          </span>
          {subtitle && (
            <div className="group relative flex items-center">
              <button
                type="button"
                aria-label="查看实验说明"
                onClick={() => setSubtitleOpen((v) => !v)}
                onBlur={() => setSubtitleOpen(false)}
                className="grid h-5 w-5 cursor-help place-items-center rounded-full border transition-colors hover:border-indigo-400"
                style={{ borderColor: 'var(--border-subtle)', color: 'var(--text-muted)' }}
              >
                <Info className="h-3 w-3" />
              </button>
              <div
                className={`pointer-events-none absolute top-full left-0 z-30 mt-1.5 w-72 rounded-lg border px-3 py-2 text-[12px] leading-relaxed opacity-0 shadow-lg backdrop-blur-md transition-opacity duration-150 group-hover:opacity-100 ${
                  subtitleOpen ? 'opacity-100' : ''
                }`}
                style={{
                  background: 'var(--bg-surface-solid)',
                  borderColor: 'var(--border-subtle)',
                  color: 'var(--text-secondary)',
                }}
              >
                {subtitle}
              </div>
            </div>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {toolbarExtra}
          {enableMacroTour && (
            <button
              type="button"
              onClick={handleToggleTour}
              aria-pressed={tourPlaying}
              title="跨步骤宏观自动导览（与单步微观子步回放互不影响）"
              className="flex cursor-pointer items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs font-semibold transition-all"
              style={
                tourPlaying
                  ? { borderColor: 'var(--accent-secondary)', background: 'var(--accent-secondary-soft)', color: 'var(--accent-secondary)' }
                  : { borderColor: 'var(--border-subtle)', background: 'var(--bg-surface)', color: 'var(--text-secondary)' }
              }
            >
              {tourPlaying ? <Pause className="h-3.5 w-3.5" /> : <Sparkles className="h-3.5 w-3.5" />}
              {tourPlaying ? '导览中' : '自动导览'}
            </button>
          )}
        </div>
      </div>

      {/* 可选：从输入到输出的算法全流程与关键代码联动面板 */}
      {flowchartSlot}

      {/* 主解剖台玻璃容器 */}
      {/* overflow-x-clip 不创建滚动容器，左侧舞台 sticky 才能生效 */}
      <section className="spectral-card vf-corners overflow-x-clip">
        <PipelineStepper
          steps={steps}
          currentStep={currentStep}
          onStepChange={handleStepClick}
          isPlaying={isPlaying}
          onTogglePlay={onTogglePlay}
          speed={speed}
          onSpeedChange={onSpeedChange}
          onReset={onReset}
          showControls={false}
        />

        {/* 当前步骤摘要提示条：紧凑单行，快捷键提示降为轻量角标 */}
        {activeStep && (
          <div
            className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 border-b px-5 py-1.5 text-xs"
            style={{
              background: 'rgba(255, 255, 255, 0.52)',
              borderColor: 'var(--border-subtle)',
            }}
          >
            <div className="flex min-w-0 items-center gap-2">
              <span
                className="mono shrink-0 rounded px-1.5 py-0.5 text-[11px] font-bold"
                style={{
                  background: 'var(--accent-primary-soft)',
                  color: 'var(--accent-primary)',
                }}
              >
                STEP {currentStep + 1}/{steps.length}
              </span>
              <span className="shrink-0 font-semibold" style={{ color: 'var(--text-primary)' }}>
                {activeStep.title}：
              </span>
              <span className="min-w-0 truncate" style={{ color: 'var(--text-secondary)' }}>
                {activeStep.summary}
              </span>
            </div>
            <span
              className="mono hidden shrink-0 text-[10.5px] xl:inline"
              style={{ color: 'var(--text-muted)' }}
              title="键盘快捷键"
            >
              ←/→ 切步骤 · Space 播放
            </span>
          </div>
        )}

        {/* 中央舞台 + 右侧控制与白盒检视面板 */}
        <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1.45fr)_minmax(340px,1fr)] lg:items-start">
          <div
            className="border-b p-4 lg:sticky lg:top-[72px] lg:border-r lg:border-b-0"
            style={{ borderColor: 'var(--border-subtle)' }}
          >
            <div className="space-y-2.5">
              {enableMacroTour && tourPlaying && activeStep && (
                <div
                  className="flex items-start gap-2 rounded-lg border px-3 py-1.5 text-[12px] leading-relaxed"
                  style={{
                    background: 'rgba(6, 182, 212, 0.09)',
                    borderColor: 'rgba(6, 182, 212, 0.28)',
                    color: 'var(--text-secondary)',
                  }}
                >
                  <span
                    className="mono mt-0.5 shrink-0 rounded px-1.5 py-0.5 text-[10px] font-bold"
                    style={{ background: 'var(--accent-secondary)', color: '#fff' }}
                  >
                    导览 {currentStep + 1}/{steps.length}
                  </span>
                  <span className="font-semibold" style={{ color: 'var(--text-primary)' }}>
                    {activeStep.takeaway ?? activeStep.summary}
                  </span>
                </div>
              )}
              {stageSlot}
              {stageFooterSlot}
            </div>
          </div>

          <aside className="flex min-w-0 flex-col gap-3 p-4">
            {hasTabbedInspector ? (
              <>
                {/* 常驻顶部：高频交互控件 */}
                {controlsSlot && <div className="shrink-0 space-y-2.5">{controlsSlot}</div>}

                {/* 胶囊分段 Tab 栏（仅展示有内容的 Tab） */}
                {availableTabs.length > 0 && (
                  <div
                    className="flex shrink-0 items-center gap-1 rounded-full border p-0.5"
                    role="tablist"
                    aria-label="检视面板切换"
                    style={{
                      background: 'var(--bg-surface-alt)',
                      borderColor: 'var(--border-subtle)',
                    }}
                  >
                    {availableTabs.map((tab) => {
                      const on = tab === activeTab;
                      return (
                        <button
                          key={tab}
                          type="button"
                          role="tab"
                          aria-selected={on}
                          onClick={() => setActiveTab(tab)}
                          className="flex-1 cursor-pointer rounded-full px-3 py-1 text-xs font-semibold transition-all"
                          style={
                            on
                              ? {
                                  background: 'var(--bg-surface-solid)',
                                  color: 'var(--accent-primary)',
                                  boxShadow: '0 2px 8px rgba(15, 23, 42, 0.08)',
                                }
                              : { color: 'var(--text-secondary)' }
                          }
                        >
                          {TAB_LABELS[tab]}
                        </button>
                      );
                    })}
                  </div>
                )}

                {/* 标签内容自然展开，与工作台共用页面滚动 */}
                {availableTabs.length > 0 && (
                  <div className="space-y-3">{tabContent[activeTab]}</div>
                )}
              </>
            ) : (
              inspectorSlot
            )}
          </aside>
        </div>
      </section>

      {bottomSlot && <div className="space-y-4">{bottomSlot}</div>}
    </div>
  );
};
