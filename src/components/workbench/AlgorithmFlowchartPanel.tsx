import React, { useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Code2,
  GitBranch,
  Layers,
} from 'lucide-react';

/** 流程节点语义类型，与全站 Spectral Glass 视觉语义色统一 */
export type FlowNodeKind = 'io' | 'op' | 'key' | 'dec' | 'bad' | 'out' | 'data';

export interface FlowNodeCodeBlock {
  /** 教学 Python / 伪代码（直观易懂，适合答辩与原理解读） */
  python: string[];
  pythonHighlight?: number[];
  /** 前端浏览器实际执行的 TypeScript 核心片段（可选） */
  typescript?: string[];
  typescriptHighlight?: number[];
  /** 可选源码定位提示，如 src/core/algorithms/ransac.ts */
  sourceRef?: string;
}

export interface FlowchartNodeSpec {
  id: string;
  /** 节点顺序号（1-based，用于展示与上一/下一节点顺序导航） */
  order: number;
  label: string;
  sublabel?: string;
  kind: FlowNodeKind;
  /** SVG 坐标系中心点与尺寸 */
  x: number;
  y: number;
  w: number;
  h: number;
  /** 所属交互沙盒大步骤索引（0-based），用于与下方工作台双向联动 */
  stepIndex: number;
  stepName: string;
  /** 输入与输出数据形态说明 */
  inputSpec: string;
  outputSpec: string;
  /** 该节点的简明原理解说 */
  explanation: string;
  /** 可选精炼公式文本 */
  formulaText?: string;
  /** 该节点对应的关键代码 */
  code: FlowNodeCodeBlock;
  /** 纯 SVG 原理图，可由工作台提供的动态画窗覆盖。 */
  visual?: FlowNodeVisual;
}

export interface FlowchartEdgeSpec {
  id: string;
  from: string;
  to: string;
  /** SVG path 的 d 属性（支持折线、曲线、循环回边） */
  path: string;
  label?: string;
  labelX?: number;
  labelY?: number;
  tone?: 'default' | 'yes' | 'no' | 'loop';
  dashed?: boolean;
}

export interface FlowchartGroupBox {
  id: string;
  label: string;
  x: number;
  y: number;
  w: number;
  h: number;
  accent?: string;
  stepIndex?: number;
}

export interface AlgorithmFlowchartSpec {
  id: string;
  title: string;
  subtitle: string;
  expectedStepCount: number;
  viewBoxWidth: number;
  viewBoxHeight: number;
  groups?: FlowchartGroupBox[];
  nodes: FlowchartNodeSpec[];
  edges: FlowchartEdgeSpec[];
}

/** 流程节点原理图，统一使用 216×80 SVG 坐标系。 */
export interface FlowNodeVisual {
  renderSvg: (idPrefix: string) => React.ReactNode;
  /** 可选图解说明，用于悬停提示与放大图解。 */
  caption?: string;
}

export interface AlgorithmFlowchartPanelProps {
  spec: AlgorithmFlowchartSpec;
  /** 当前沙盒激活的大步骤索引（0-based） */
  currentStep: number;
  /** 点击流程节点时，通知沙盒同步切换对应大步骤 */
  onStepChange: (stepIndex: number) => void;
  /** 可选实时运行态状态映射（nodeId -> 动态实时指标文本），让流程图活起来 */
  liveMetrics?: Partial<Record<string, string>>;
  /** 按节点 ID 覆盖静态图解，用于展示实时参数。 */
  nodeVisuals?: Partial<Record<string, FlowNodeVisual>>;
  stepLabelPrefix?: string;
  /** 默认是否展开 */
  defaultExpanded?: boolean;
}

const NODE_THEME: Record<
  FlowNodeKind,
  {
    badge: string;
    fill: string;
    stroke: string;
    activeFill: string;
    text: string;
    pillBg: string;
  }
> = {
  io: {
    badge: '输入',
    fill: '#ECFEFF',
    stroke: '#06B6D4',
    activeFill: '#CFFAFE',
    text: '#0E7490',
    pillBg: 'rgba(6, 182, 212, 0.14)',
  },
  op: {
    badge: '处理算子',
    fill: '#FFFFFF',
    stroke: '#94A3B8',
    activeFill: '#EEF2FF',
    text: '#1E293B',
    pillBg: 'rgba(100, 116, 139, 0.14)',
  },
  key: {
    badge: '核心计算',
    fill: '#EEF2FF',
    stroke: '#4F46E5',
    activeFill: '#E0E7FF',
    text: '#3730A3',
    pillBg: 'rgba(79, 70, 229, 0.14)',
  },
  dec: {
    badge: '条件判断',
    fill: '#FFFBEB',
    stroke: '#D97706',
    activeFill: '#FEF3C7',
    text: '#92400E',
    pillBg: 'rgba(217, 119, 6, 0.14)',
  },
  bad: {
    badge: '剔除 / 异常',
    fill: '#FFF1F2',
    stroke: '#E11D48',
    activeFill: '#FFE4E6',
    text: '#9F1239',
    pillBg: 'rgba(225, 29, 72, 0.13)',
  },
  out: {
    badge: '最终输出',
    fill: '#ECFDF5',
    stroke: '#059669',
    activeFill: '#D1FAE5',
    text: '#065F46',
    pillBg: 'rgba(5, 150, 105, 0.14)',
  },
  data: {
    badge: '数据 / 模型',
    fill: '#F5F3FF',
    stroke: '#7C3AED',
    activeFill: '#EDE9FE',
    text: '#5B21B6',
    pillBg: 'rgba(124, 58, 237, 0.14)',
  },
};

const EDGE_COLOR: Record<NonNullable<FlowchartEdgeSpec['tone']>, string> = {
  default: '#94A3B8',
  yes: '#059669',
  no: '#E11D48',
  loop: '#D97706',
};

const CODE_KEYWORDS = new Set([
  'for',
  'in',
  'if',
  'else',
  'elif',
  'while',
  'return',
  'def',
  'const',
  'let',
  'function',
  'continue',
  'break',
  'and',
  'or',
  'not',
  'null',
  'None',
  'True',
  'False',
  'true',
  'false',
  'new',
  'of',
]);

/** 轻量无依赖代码语法着色，适配浅色与深色阅读体验 */
function renderHighlightedLine(line: string, lang: 'python' | 'typescript'): React.ReactNode {
  const commentToken = lang === 'python' ? '#' : '//';
  const commentIdx = line.indexOf(commentToken);
  const codePart = commentIdx >= 0 ? line.slice(0, commentIdx) : line;
  const commentPart = commentIdx >= 0 ? line.slice(commentIdx) : '';

  const tokens = codePart.split(/(\b[A-Za-z_][A-Za-z0-9_]*\b|\b\d+(?:\.\d+)?\b|'[^']*'|"[^"]*")/g);

  return (
    <>
      {tokens.map((tok, i) => {
        if (!tok) return null;
        if ((tok.startsWith("'") && tok.endsWith("'")) || (tok.startsWith('"') && tok.endsWith('"'))) {
          return (
            <span key={i} style={{ color: '#A5F3FC' }}>
              {tok}
            </span>
          );
        }
        if (/^\d+(?:\.\d+)?$/.test(tok)) {
          return (
            <span key={i} style={{ color: '#FCD34D' }}>
              {tok}
            </span>
          );
        }
        if (CODE_KEYWORDS.has(tok)) {
          return (
            <span key={i} style={{ color: '#C4B5FD', fontWeight: 600 }}>
              {tok}
            </span>
          );
        }
        return <React.Fragment key={i}>{tok}</React.Fragment>;
      })}
      {commentPart && (
        <span style={{ color: '#94A3B8', fontStyle: 'italic' }}>{commentPart}</span>
      )}
    </>
  );
}

/** 估算含中英文混排文本的 SVG 像素宽度，避免标签胶囊裁切 */
function estimateTextWidth(text: string, fontSize: number): number {
  let w = 0;
  for (const ch of text) {
    w += ch.charCodeAt(0) > 127 ? fontSize * 1.02 : fontSize * 0.58;
  }
  return w;
}

/** 构造菱形 SVG 顶点路径（用于条件判断节点） */
function diamondPoints(cx: number, cy: number, w: number, h: number): string {
  const hw = w / 2;
  const hh = h / 2;
  return `${cx},${cy - hh} ${cx + hw},${cy} ${cx},${cy + hh} ${cx - hw},${cy}`;
}

const FLOWCHART_EXPANDED_KEY = 'cvlab.flowchart.expanded';

export const AlgorithmFlowchartPanel: React.FC<AlgorithmFlowchartPanelProps> = ({
  spec,
  currentStep,
  onStepChange,
  liveMetrics,
  nodeVisuals,
  stepLabelPrefix = 'STEP',
  defaultExpanded = true,
}) => {
  const svgId = useId();
  const [expanded, setExpanded] = useState(() => {
    try {
      const saved = window.localStorage.getItem(FLOWCHART_EXPANDED_KEY);
      if (saved === '1' || saved === '0') return saved === '1';
    } catch {
      // The panel also works when local storage is unavailable.
    }
    return defaultExpanded;
  });
  const [codeLang, setCodeLang] = useState<'python' | 'typescript'>('python');

  const orderedNodes = useMemo(
    () => [...spec.nodes].sort((a, b) => a.order - b.order),
    [spec.nodes],
  );

  // 根据当前沙盒大步骤选出默认聚焦节点
  const primaryNodeForStep = useMemo(() => {
    return (
      orderedNodes.find((n) => n.stepIndex === currentStep && (n.kind === 'key' || n.kind === 'dec')) ??
      orderedNodes.find((n) => n.stepIndex === currentStep) ??
      orderedNodes[0]
    );
  }, [orderedNodes, currentStep]);

  const [selectedNodeId, setSelectedNodeId] = useState<string>(primaryNodeForStep?.id ?? '');
  const previous = useRef({ chartId: spec.id, step: currentStep });

  // 点节点触发的同步保留该节点，换模式时重新选取新图的核心节点。
  useEffect(() => {
    const chartChanged = previous.current.chartId !== spec.id;
    if (!chartChanged && previous.current.step === currentStep) return;
    previous.current = { chartId: spec.id, step: currentStep };
    setSelectedNodeId((prevId) => {
      const cur = orderedNodes.find((n) => n.id === prevId);
      if (!chartChanged && cur?.stepIndex === currentStep) return prevId;
      return primaryNodeForStep?.id ?? prevId;
    });
  }, [spec.id, currentStep, orderedNodes, primaryNodeForStep]);

  const selectedNode =
    (previous.current.chartId === spec.id ? orderedNodes.find((n) => n.id === selectedNodeId) : undefined) ??
    primaryNodeForStep ?? orderedNodes[0];

  const selectedIdx = orderedNodes.findIndex((n) => n.id === selectedNode.id);

  // 如果某节点暂未提供 TS 代码，自动回退展示 Python 教学代码
  const hasTs = Boolean(selectedNode.code.typescript && selectedNode.code.typescript.length > 0);
  const effectiveLang: 'python' | 'typescript' =
    codeLang === 'typescript' && hasTs ? 'typescript' : 'python';
  const codeLines =
    effectiveLang === 'typescript'
      ? (selectedNode.code.typescript ?? selectedNode.code.python)
      : selectedNode.code.python;
  const highlightSet = new Set(
    effectiveLang === 'typescript'
      ? (selectedNode.code.typescriptHighlight ?? [])
      : (selectedNode.code.pythonHighlight ?? []),
  );

  const selectNode = (node: FlowchartNodeSpec) => {
    setSelectedNodeId(node.id);
    if (node.stepIndex !== currentStep) {
      onStepChange(node.stepIndex);
    }
  };

  const stepNodeBy = (delta: number) => {
    const nextIdx = Math.max(0, Math.min(orderedNodes.length - 1, selectedIdx + delta));
    const nextNode = orderedNodes[nextIdx];
    if (nextNode) selectNode(nextNode);
  };

  const toggleExpanded = () => {
    const next = !expanded;
    setExpanded(next);
    try {
      window.localStorage.setItem(FLOWCHART_EXPANDED_KEY, next ? '1' : '0');
    } catch {
      // The panel state is already updated even if storage is unavailable.
    }
  };

  const theme = NODE_THEME[selectedNode.kind];
  const activeLiveMetric = liveMetrics?.[selectedNode.id];
  const selectedVisual = nodeVisuals?.[selectedNode.id] ?? selectedNode.visual;

  return (
    <section
      className="spectral-card overflow-hidden"
      aria-label={`${spec.title} 交互式流程图与关键代码`}
    >
      {/* 顶栏：标题 + 图例 + 当前焦点速览 + 展开/收起 */}
      <div
        className="flex flex-wrap items-center justify-between gap-2 border-b px-4 py-2"
        style={{
          background: 'rgba(255, 255, 255, 0.7)',
          borderColor: 'var(--border-subtle)',
        }}
      >
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <span
            className="grid h-6 w-6 shrink-0 place-items-center rounded-lg text-white shadow-sm"
            style={{ background: 'var(--btn-gradient)' }}
          >
            <GitBranch className="h-3.5 w-3.5" />
          </span>
          <span className="text-[13px] font-bold" style={{ color: 'var(--text-primary)' }}>
            {spec.title}
          </span>
          <span
            className="mono rounded-full px-2 py-0.5 text-[10.5px] font-semibold"
            style={{
              background: 'var(--accent-primary-soft)',
              color: 'var(--accent-primary)',
            }}
          >
            输入 ⟶ 输出 · {orderedNodes.length} 节点联动
          </span>
          {!expanded && (
            <span className="truncate text-xs" style={{ color: 'var(--text-muted)' }}>
              当前节点：#{selectedNode.order} {selectedNode.label}（点击右侧展开查看完整流程图与代码）
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {expanded && (
            <div
              className="hidden items-center gap-2.5 text-[10.5px] xl:flex"
              style={{ color: 'var(--text-muted)' }}
            >
              <span className="inline-flex items-center gap-1">
                <i className="h-2 w-2 rounded-sm" style={{ background: '#06B6D4' }} />
                输入
              </span>
              <span className="inline-flex items-center gap-1">
                <i className="h-2 w-2 rounded-sm" style={{ background: '#4F46E5' }} />
                核心计算
              </span>
              <span className="inline-flex items-center gap-1">
                <i className="h-2 w-2 rotate-45" style={{ background: '#D97706' }} />
                条件分支
              </span>
              <span className="inline-flex items-center gap-1">
                <i className="h-2 w-2 rounded-sm" style={{ background: '#E11D48' }} />
                剔除
              </span>
              <span className="inline-flex items-center gap-1">
                <i className="h-2 w-2 rounded-sm" style={{ background: '#059669' }} />
                输出
              </span>
              {orderedNodes.some((node) => node.kind === 'data') && (
                <span className="inline-flex items-center gap-1">
                  <i className="h-2 w-2 rounded-sm" style={{ background: NODE_THEME.data.stroke }} />
                  数据 / 模型
                </span>
              )}
            </div>
          )}

          <button
            type="button"
            onClick={toggleExpanded}
            aria-expanded={expanded}
            className="inline-flex cursor-pointer items-center gap-1 rounded-full border px-2.5 py-1 text-[11px] font-semibold transition-colors hover:border-indigo-400"
            style={{
              background: 'var(--bg-surface-solid)',
              borderColor: 'var(--border-subtle)',
              color: 'var(--text-secondary)',
            }}
          >
            {expanded ? (
              <>
                收起流程图 <ChevronUp className="h-3.5 w-3.5" />
              </>
            ) : (
              <>
                展开流程图与代码 <ChevronDown className="h-3.5 w-3.5" />
              </>
            )}
          </button>
        </div>
      </div>

      {/* 主体：上下通栏结构（上方宽幅高清流程图，下方左解说右关键代码） */}
      {expanded && (
        <div className="flex flex-col">
          {/* 上方：全宽可交互矢量流程图，最大化字号与清晰度 */}
          <div
            className="relative border-b px-4 pt-2.5 pb-3"
            style={{
              background:
                'radial-gradient(circle at 12% 12%, rgba(6, 182, 212, 0.06), transparent 46%), radial-gradient(circle at 88% 88%, rgba(79, 70, 229, 0.06), transparent 48%), rgba(248, 250, 255, 0.72)',
              borderColor: 'var(--border-subtle)',
            }}
          >
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs" style={{ color: 'var(--text-muted)' }}>
                {spec.subtitle}
              </span>
              <span
                className="mono inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[11px] font-semibold"
                style={{
                  background: 'rgba(79, 70, 229, 0.08)',
                  color: 'var(--accent-primary)',
                }}
              >
                <Layers className="h-3 w-3" />
                点击任意节点查看代码 · 双向联动下方 {stepLabelPrefix} {currentStep + 1}
              </span>
            </div>

            <div className="w-full overflow-x-auto">
              <svg
                viewBox={`0 0 ${spec.viewBoxWidth} ${spec.viewBoxHeight}`}
                className="mx-auto block h-auto w-full max-w-[1160px] min-w-[760px] select-none"
                role="group"
                aria-label={`${spec.title}矢量流程图`}
              >
                <defs>
                  {(['default', 'yes', 'no', 'loop'] as const).map((tone) => (
                    <marker
                      key={tone}
                      id={`${svgId}-arrow-${tone}`}
                      viewBox="0 0 10 10"
                      refX="8.2"
                      refY="5"
                      markerWidth="6"
                      markerHeight="6"
                      orient="auto-start-reverse"
                    >
                      <path d="M 0 1.4 L 8.6 5 L 0 8.6 z" fill={EDGE_COLOR[tone]} />
                    </marker>
                  ))}
                  <filter id={`${svgId}-shadow`} x="-16%" y="-20%" width="132%" height="150%">
                    <feDropShadow
                      dx="0"
                      dy="4"
                      stdDeviation="4.5"
                      floodColor="#4F46E5"
                      floodOpacity="0.22"
                    />
                  </filter>
                </defs>

                {/* 分组虚线框（如 RANSAC 迭代投票循环框） */}
                {spec.groups?.map((g) => {
                  const groupActive = g.stepIndex === currentStep;
                  const strokeColor = g.accent ?? '#D97706';
                  return (
                    <g key={g.id}>
                      <rect
                        x={g.x}
                        y={g.y}
                        width={g.w}
                        height={g.h}
                        rx={12}
                        fill={groupActive ? `${strokeColor}12` : `${strokeColor}07`}
                        stroke={strokeColor}
                        strokeOpacity={groupActive ? 0.65 : 0.34}
                        strokeWidth={groupActive ? 1.6 : 1.1}
                        strokeDasharray="6 4"
                      />
                      <text
                        x={g.x + 12}
                        y={g.y + 16}
                        fontSize={10.8}
                        fontWeight={700}
                        fill={strokeColor}
                        fontFamily="var(--font-mono)"
                      >
                        {g.label}
                      </text>
                    </g>
                  );
                })}

                {/* 流程连线与分支标签 */}
                {spec.edges.map((edge) => {
                  const tone = edge.tone ?? 'default';
                  const color = EDGE_COLOR[tone];
                  const isActiveEdge =
                    edge.from === selectedNode.id || edge.to === selectedNode.id;
                  return (
                    <g key={edge.id}>
                      <path
                        d={edge.path}
                        fill="none"
                        stroke={color}
                        strokeWidth={isActiveEdge ? 2.1 : 1.45}
                        strokeOpacity={isActiveEdge ? 0.96 : 0.72}
                        strokeDasharray={edge.dashed ? '5 4' : undefined}
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        markerEnd={`url(#${svgId}-arrow-${tone})`}
                      />
                      {edge.label && edge.labelX !== undefined && edge.labelY !== undefined && (() => {
                        const labelW = Math.ceil(estimateTextWidth(edge.label, 10.2)) + 16;
                        return (
                          <g transform={`translate(${edge.labelX}, ${edge.labelY})`}>
                            <rect
                              x={-labelW / 2}
                              y={-9.5}
                              width={labelW}
                              height={19}
                              rx={9.5}
                              fill="#FFFFFF"
                              stroke={color}
                              strokeWidth={1.1}
                              strokeOpacity={0.6}
                            />
                            <text
                              x={0}
                              y={3.5}
                              textAnchor="middle"
                              fontSize={10.2}
                              fontWeight={700}
                              fill={color}
                              fontFamily="var(--font-sans)"
                            >
                              {edge.label}
                            </text>
                          </g>
                        );
                      })()}
                    </g>
                  );
                })}

                {/* 流程节点 */}
                {orderedNodes.map((node) => {
                  const style = NODE_THEME[node.kind];
                  const isSelected = node.id === selectedNode.id;
                  const inCurrentStep = node.stepIndex === currentStep;
                  const metricChip = liveMetrics?.[node.id];
                  const visual = nodeVisuals?.[node.id] ?? node.visual;
                  const hasVisualCard = Boolean(visual && node.kind !== 'dec' && node.h >= 84);
                  const isDecision = node.kind === 'dec';
                  const numberX = node.x - node.w / 2 + (isDecision ? 12 : 11);
                  const numberY = node.y - node.h / 2 + (isDecision ? 3 : -2);
                  const compact = node.h < 108;
                  const pad = compact ? 6 : 8;
                  const titleStrip = compact ? 26 : 30;
                  const titleSize = compact ? 11.2 : 12.2;
                  const previewX = node.x - node.w / 2 + pad;
                  const previewY = node.y - node.h / 2 + pad;
                  const previewW = node.w - 2 * pad;
                  const previewH = node.h - pad - titleStrip;
                  const titleWidth = estimateTextWidth(node.label, titleSize) > previewW ? previewW : undefined;
                  const clipId = `${svgId}-clip-${node.id}`;

                  return (
                    <g
                      key={node.id}
                      role="button"
                      tabIndex={0}
                      aria-label={`节点 ${node.order}：${node.label}`}
                      aria-pressed={isSelected}
                      onClick={() => selectNode(node)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault();
                          selectNode(node);
                        }
                      }}
                      className="cursor-pointer outline-none focus-visible:outline-2 focus-visible:outline-indigo-600"
                      filter={isSelected ? `url(#${svgId}-shadow)` : undefined}
                    >
                      {/* 属于当前沙盒步骤时的柔和光晕外环 */}
                      {(inCurrentStep || isSelected) &&
                        (node.kind === 'dec' ? (
                          <polygon
                            points={diamondPoints(node.x, node.y, node.w + 9, node.h + 9)}
                            fill="none"
                            stroke={isSelected ? '#4F46E5' : style.stroke}
                            strokeWidth={isSelected ? 2 : 1.3}
                            strokeOpacity={isSelected ? 0.5 : 0.35}
                          />
                        ) : (
                          <rect
                            x={node.x - node.w / 2 - 4}
                            y={node.y - node.h / 2 - 4}
                            width={node.w + 8}
                            height={node.h + 8}
                            rx={hasVisualCard ? 16 : node.kind === 'io' || node.kind === 'out' ? 24 : 13}
                            fill="none"
                            stroke={isSelected ? '#4F46E5' : style.stroke}
                            strokeWidth={isSelected ? 2 : 1.3}
                            strokeOpacity={isSelected ? 0.5 : 0.32}
                          />
                        ))}

                      {/* 节点主体形状 */}
                      {node.kind === 'dec' ? (
                        <polygon
                          points={diamondPoints(node.x, node.y, node.w, node.h)}
                          fill={isSelected ? style.activeFill : style.fill}
                          stroke={isSelected ? '#4F46E5' : style.stroke}
                          strokeWidth={isSelected ? 2.2 : inCurrentStep ? 1.8 : 1.3}
                        />
                      ) : (
                        <rect
                          x={node.x - node.w / 2}
                          y={node.y - node.h / 2}
                          width={node.w}
                          height={node.h}
                          rx={hasVisualCard ? 13 : node.kind === 'io' || node.kind === 'out' ? 21 : 10}
                          fill={isSelected ? style.activeFill : style.fill}
                          stroke={isSelected ? '#4F46E5' : style.stroke}
                          strokeWidth={isSelected ? 2.2 : inCurrentStep ? 1.8 : 1.3}
                        />
                      )}

                      {/* 节点内置视觉示例画窗（图文卡片模式） */}
                      {hasVisualCard && visual && (
                        <>
                          <defs>
                            <clipPath id={clipId}>
                              <rect x={previewX} y={previewY} width={previewW} height={previewH} rx={8} />
                            </clipPath>
                          </defs>
                          <rect
                            x={previewX}
                            y={previewY}
                            width={previewW}
                            height={previewH}
                            rx={8}
                            fill="#FFFFFF"
                            fillOpacity={0.86}
                          />
                          <g clipPath={`url(#${clipId})`}>
                            <svg
                              x={previewX}
                              y={previewY}
                              width={previewW}
                              height={previewH}
                              viewBox="0 0 216 80"
                              preserveAspectRatio="xMidYMid meet"
                              aria-hidden="true"
                            >
                              {visual.caption && <title>{visual.caption}</title>}
                              {visual.renderSvg(`${svgId}-node-${node.id}`)}
                            </svg>
                          </g>
                          <rect
                            x={previewX}
                            y={previewY}
                            width={previewW}
                            height={previewH}
                            rx={8}
                            fill="none"
                            stroke={isSelected ? '#4F46E5' : style.stroke}
                            strokeOpacity={isSelected ? 0.32 : 0.16}
                            strokeWidth={1}
                          />
                        </>
                      )}

                      {/* 左上角序号圆标 */}
                      <circle
                        cx={numberX}
                        cy={numberY}
                        r={8}
                        fill={isSelected ? '#4F46E5' : inCurrentStep ? style.stroke : '#64748B'}
                      />
                      <text
                        x={numberX}
                        y={numberY + 3.3}
                        textAnchor="middle"
                        fontSize={8.5}
                        fontWeight={700}
                        fill="#FFFFFF"
                        fontFamily="var(--font-mono)"
                      >
                        {node.order}
                      </text>

                      {/* 节点主标题与副标题 */}
                      {hasVisualCard ? (
                        <text
                          x={node.x}
                          y={node.y + node.h / 2 - 10.5}
                          textAnchor="middle"
                          fontSize={titleSize}
                          textLength={titleWidth}
                          lengthAdjust={titleWidth === undefined ? undefined : 'spacingAndGlyphs'}
                          fontWeight={700}
                          fill={style.text}
                          fontFamily="var(--font-sans)"
                        >
                          {node.label}
                        </text>
                      ) : (
                        <>
                          <text
                            x={node.x}
                            y={node.y + (node.sublabel ? (isDecision ? -3 : 1) : 4)}
                            textAnchor="middle"
                            fontSize={node.kind === 'dec' ? 11 : 11.8}
                            fontWeight={700}
                            fill={style.text}
                            fontFamily="var(--font-sans)"
                          >
                            {node.label}
                          </text>
                          {node.sublabel && (
                            <text
                              x={node.x}
                              y={node.y + (isDecision ? 12 : 14)}
                              textAnchor="middle"
                              fontSize={9.6}
                              fill="#64748B"
                              fontFamily="var(--font-mono)"
                            >
                              {node.sublabel}
                            </text>
                          )}
                        </>
                      )}

                      {/* 实时数值小角标（若有） */}
                      {metricChip && (() => {
                        const chipW = Math.ceil(estimateTextWidth(metricChip, 9.2)) + 14;
                        return (
                          <g
                            transform={`translate(${node.x + node.w / 2 - 2}, ${node.y - node.h / 2 - 5})`}
                          >
                            <rect
                              x={-chipW}
                              y={-8}
                              width={chipW}
                              height={16}
                              rx={8}
                              fill="#0F172A"
                              fillOpacity={0.9}
                            />
                            <text
                              x={-chipW / 2}
                              y={3.2}
                              textAnchor="middle"
                              fontSize={9.2}
                              fontWeight={600}
                              fill="#E2E8F0"
                              fontFamily="var(--font-mono)"
                            >
                              {metricChip}
                            </text>
                          </g>
                        );
                      })()}
                    </g>
                  );
                })}
              </svg>
            </div>
          </div>

          {/* 下方：通栏节点详情 + 宽幅关键代码区（左解说右代码，节省高度且字号清晰） */}
          <div
            className="grid grid-cols-1 gap-4 px-4 py-3.5 lg:grid-cols-[minmax(0,0.92fr)_minmax(0,1.28fr)] lg:items-stretch"
            style={{ background: 'rgba(255, 255, 255, 0.9)' }}
          >
            {/* 左列：节点定位、I/O 契约、原理解说与步骤标签 */}
            <div className="flex min-w-0 flex-col justify-between gap-2.5">
              <div className="space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex min-w-0 items-center gap-2">
                    <span
                      className="mono shrink-0 rounded-md px-2 py-0.5 text-[11px] font-bold"
                      style={{ background: theme.pillBg, color: theme.text }}
                    >
                      #{selectedNode.order} · {theme.badge}
                    </span>
                    <h3
                      className="truncate text-[15px] font-bold"
                      style={{ color: 'var(--text-primary)' }}
                    >
                      {selectedNode.label}
                    </h3>
                  </div>

                  <div className="flex shrink-0 items-center gap-1">
                    <button
                      type="button"
                      onClick={() => stepNodeBy(-1)}
                      disabled={selectedIdx <= 0}
                      title="上一个流程节点"
                      className="grid h-7 w-7 cursor-pointer place-items-center rounded-md border transition-colors hover:border-indigo-400 disabled:cursor-not-allowed disabled:opacity-40"
                      style={{
                        borderColor: 'var(--border-subtle)',
                        background: 'var(--bg-surface-solid)',
                        color: 'var(--text-secondary)',
                      }}
                    >
                      <ChevronLeft className="h-4 w-4" />
                    </button>
                    <span
                      className="mono px-1.5 text-xs font-semibold"
                      style={{ color: 'var(--text-muted)' }}
                    >
                      {selectedIdx + 1} / {orderedNodes.length}
                    </span>
                    <button
                      type="button"
                      onClick={() => stepNodeBy(1)}
                      disabled={selectedIdx >= orderedNodes.length - 1}
                      title="下一个流程节点"
                      className="grid h-7 w-7 cursor-pointer place-items-center rounded-md border transition-colors hover:border-indigo-400 disabled:cursor-not-allowed disabled:opacity-40"
                      style={{
                        borderColor: 'var(--border-subtle)',
                        background: 'var(--bg-surface-solid)',
                        color: 'var(--text-secondary)',
                      }}
                    >
                      <ChevronRight className="h-4 w-4" />
                    </button>
                  </div>
                </div>

                {/* 数据流输入 → 输出条 */}
                <div
                  className="mono grid grid-cols-1 gap-1.5 rounded-lg border px-3 py-2 text-xs sm:grid-cols-2"
                  style={{
                    background: 'var(--bg-surface-alt)',
                    borderColor: 'var(--border-subtle)',
                  }}
                >
                  <div className="truncate" title={selectedNode.inputSpec}>
                    <span style={{ color: 'var(--text-muted)' }}>IN </span>
                    <span style={{ color: 'var(--text-secondary)' }}>{selectedNode.inputSpec}</span>
                  </div>
                  <div className="truncate" title={selectedNode.outputSpec}>
                    <span style={{ color: 'var(--accent-primary)' }}>OUT </span>
                    <span className="font-semibold" style={{ color: 'var(--text-primary)' }}>
                      {selectedNode.outputSpec}
                    </span>
                  </div>
                </div>

                {/* 原理解说、放大示例图与实时态 */}
                <div className={selectedVisual ? 'grid grid-cols-1 items-center gap-3 sm:grid-cols-[minmax(0,216px)_minmax(0,1fr)]' : undefined}>
                  {selectedVisual && (
                    <figure
                      className="overflow-hidden rounded-xl border shadow-xs"
                      style={{
                        borderColor: 'var(--border-subtle)',
                        background: '#FFFFFF',
                      }}
                    >
                      <svg
                        viewBox="0 0 216 80"
                        className="block h-auto w-full"
                        role="img"
                        aria-label={`${selectedNode.label} 示例图`}
                      >
                        {selectedVisual.renderSvg(`${svgId}-detail-${selectedNode.id}`)}
                      </svg>
                      {selectedVisual.caption && (
                        <figcaption className="border-t px-2 py-1 text-xs" style={{ color: 'var(--text-muted)', borderColor: 'var(--border-subtle)' }}>
                          {selectedVisual.caption}
                        </figcaption>
                      )}
                    </figure>
                  )}
                  <p className="text-[13px] leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
                    {selectedNode.explanation}
                    {activeLiveMetric && (
                      <span
                        className="mono ml-2 inline-block rounded px-1.5 py-0.5 text-[11px] font-semibold"
                        style={{
                          background: 'var(--accent-secondary-soft)',
                          color: '#0E7490',
                        }}
                      >
                        实时：{activeLiveMetric}
                      </span>
                    )}
                  </p>
                </div>
              </div>

              {/* 底部所属阶段条 + 公式速览 */}
              <div className="flex flex-wrap items-center justify-between gap-2 pt-1 text-[11.5px]">
                <span
                  className="mono rounded-full px-2.5 py-0.5 font-semibold"
                  style={{
                    background: 'var(--accent-primary-soft)',
                    color: 'var(--accent-primary)',
                  }}
                >
                  对应下方 {stepLabelPrefix} {selectedNode.stepIndex + 1} · {selectedNode.stepName}
                </span>
                {selectedNode.formulaText && (
                  <span
                    className="mono truncate"
                    style={{ color: 'var(--text-muted)' }}
                    title={selectedNode.formulaText}
                  >
                    {selectedNode.formulaText}
                  </span>
                )}
              </div>
            </div>

            {/* 右列：宽幅关键代码暗色代码块 + Python / TS 切换 */}
            <div
              className="flex flex-col overflow-hidden rounded-xl border"
              style={{
                background: '#0F172A',
                borderColor: 'rgba(99, 102, 241, 0.3)',
              }}
            >
              <div
                className="flex flex-wrap items-center justify-between gap-2 border-b px-3.5 py-1.5"
                style={{
                  background: 'rgba(30, 41, 59, 0.85)',
                  borderColor: 'rgba(148, 163, 184, 0.18)',
                }}
              >
                <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-200">
                  <Code2 className="h-3.5 w-3.5 text-cyan-400" />
                  <span>节点关键代码</span>
                  {selectedNode.code.sourceRef && effectiveLang === 'typescript' && (
                    <span className="mono hidden text-[11px] text-slate-400 sm:inline">
                      · {selectedNode.code.sourceRef}
                    </span>
                  )}
                </div>

                <div
                  className="flex items-center gap-0.5 rounded-full p-0.5 text-[11px]"
                  style={{ background: 'rgba(15, 23, 42, 0.75)' }}
                >
                  <button
                    type="button"
                    onClick={() => setCodeLang('python')}
                    className="cursor-pointer rounded-full px-2.5 py-0.5 font-semibold transition-colors"
                    style={
                      effectiveLang === 'python'
                        ? { background: '#4F46E5', color: '#FFFFFF' }
                        : { color: '#94A3B8' }
                    }
                  >
                    Python
                  </button>
                  {hasTs && (
                    <button
                      type="button"
                      onClick={() => setCodeLang('typescript')}
                      className="cursor-pointer rounded-full px-2.5 py-0.5 font-semibold transition-colors"
                      style={
                        effectiveLang === 'typescript'
                          ? { background: '#0891B2', color: '#FFFFFF' }
                          : { color: '#94A3B8' }
                      }
                    >
                      TS 实算
                    </button>
                  )}
                </div>
              </div>

              <pre className="mono m-0 flex-1 overflow-auto px-3 py-2.5 text-[12.5px] leading-[1.68] text-slate-100">
                {codeLines.map((line, idx) => {
                  const hi = highlightSet.has(idx);
                  return (
                    <div
                      key={idx}
                      className="flex gap-3 rounded px-1.5"
                      style={
                        hi
                          ? {
                              background: 'rgba(79, 70, 229, 0.28)',
                              borderLeft: '2px solid #22D3EE',
                            }
                          : { borderLeft: '2px solid transparent' }
                      }
                    >
                      <span className="w-5 shrink-0 text-right text-[11px] text-slate-500 select-none">
                        {idx + 1}
                      </span>
                      <code className="whitespace-pre">{renderHighlightedLine(line, effectiveLang)}</code>
                    </div>
                  );
                })}
              </pre>
            </div>
          </div>
        </div>
      )}
    </section>
  );
};
