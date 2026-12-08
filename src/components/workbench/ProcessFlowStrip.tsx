import React from 'react';
import { ChevronRight } from 'lucide-react';

export interface ProcessFlowNode {
  id: string;
  title: string;
  inputLabel: string;
  outputLabel: string;
  metricLabel?: string;
  detailLabel?: string;
  /** 数据量或维度变化徽章，如 "1240 → 318" 或 "1×28×28 → 6×24×24" */
  shapeBadge?: string;
  /** 保留率/进度百分比（0-100），用于展示迷你进度条 */
  retentionPercent?: number;
  /** 当前阶段耗时标签，如 "1.4 ms" */
  latencyLabel?: string;
  /** 可选缩略图（dataURL 或图片路径） */
  thumbnailUrl?: string;
  /** 可选自定义迷你预览节点（如 SVG 小图或色块） */
  previewNode?: React.ReactNode;
}

interface ProcessFlowStripProps {
  title: string;
  nodes: ProcessFlowNode[];
  currentStep: number;
  onStepSelect?: (index: number) => void;
  /** 紧凑模式：适配画布正下方，缩略图作为宽画幅主体，卡片更矮 */
  compact?: boolean;
}

/** 将保留率百分比裁断为 0-100 的整数 */
function clampPercent(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(100, Math.round(value)));
}

export const ProcessFlowStrip: React.FC<ProcessFlowStripProps> = ({
  title,
  nodes,
  currentStep,
  onStepSelect,
  compact = false,
}) => {
  // 整条胶片带统一走紧凑卡片：只要有任一节点带缩略图/预览节点即可
  const compactCards =
    compact && nodes.some((n) => Boolean(n.thumbnailUrl) || Boolean(n.previewNode));

  return (
    <section className="spectral-card overflow-hidden">
      <div
        className={`flex flex-wrap items-center justify-between gap-2 border-b ${compact ? 'px-3 py-1.5' : 'px-4 py-2.5'}`}
        style={{ borderColor: 'var(--border-subtle)' }}
      >
        <div
          className={`font-bold ${compact ? 'text-[12px]' : 'text-xs'}`}
          style={{ color: 'var(--text-primary)' }}
        >
          {title}
        </div>
        <div className="mono text-[11px]" style={{ color: 'var(--text-muted)' }}>
          {onStepSelect ? '点击任一阶段跳转' : '实时流水线概览'}
        </div>
      </div>

      <div className={`flex items-stretch gap-1 overflow-x-auto ${compact ? 'px-2 py-2' : 'px-3 py-3'}`}>
        {nodes.map((node, idx) => {
          const active = idx === currentStep;
          const done = idx < currentStep;
          const hasThumb = Boolean(node.thumbnailUrl) || Boolean(node.previewNode);
          const retention =
            typeof node.retentionPercent === 'number' ? clampPercent(node.retentionPercent) : null;

          // 紧凑模式按整条胶片带统一判断：只要任一节点有缩略图，无图节点也用同高占位预览窗，避免高度突变
          if (compactCards) {
            return (
              <React.Fragment key={node.id}>
                <button
                  type="button"
                  onClick={() => onStepSelect?.(idx)}
                  disabled={!onStepSelect}
                  aria-current={active ? 'step' : undefined}
                  className={`group relative flex min-w-[124px] flex-1 flex-col overflow-hidden rounded-lg border text-left transition-all ${
                    active ? 'flow-node-active' : ''
                  } ${onStepSelect ? 'cursor-pointer' : 'cursor-default'}`}
                  style={{
                    borderColor: active ? 'var(--accent-primary)' : 'var(--border-subtle)',
                    background: active ? 'var(--accent-primary-soft)' : 'var(--bg-surface)',
                  }}
                >
                  {/* 宽画幅缩略图预览窗 */}
                  <div
                    className="relative w-full overflow-hidden"
                    style={{ height: 52, background: 'var(--bg-stage-light)' }}
                  >
                    {node.thumbnailUrl ? (
                      <img
                        src={node.thumbnailUrl}
                        alt={node.title}
                        className="h-full w-full object-cover"
                      />
                    ) : (
                      <div className="grid h-full w-full place-items-center">{node.previewNode}</div>
                    )}
                    {/* 步骤编号角标 */}
                    <span
                      className="mono absolute top-1 left-1 rounded px-1 py-0.5 text-[10px] font-bold shadow-sm"
                      style={{
                        background: active ? 'var(--accent-primary)' : 'rgba(15, 23, 42, 0.62)',
                        color: '#fff',
                      }}
                    >
                      {idx + 1}
                    </span>
                    {/* 维度/指标徽章 */}
                    {(node.shapeBadge || node.metricLabel) && (
                      <span
                        className="mono absolute right-1 bottom-1 max-w-[90%] truncate rounded px-1 py-0.5 text-[9.5px] font-semibold shadow-sm"
                        style={{
                          background: 'rgba(255, 255, 255, 0.9)',
                          color: 'var(--accent-secondary)',
                        }}
                      >
                        {node.metricLabel ?? node.shapeBadge}
                      </span>
                    )}
                    {done && (
                      <span
                        className="absolute inset-0"
                        style={{ boxShadow: 'inset 0 0 0 2px rgba(5, 150, 105, 0.35)' }}
                      />
                    )}
                  </div>
                  {/* 标题行 */}
                  <div className="px-1.5 pt-1 pb-0.5">
                    <div
                      className="truncate text-[11px] font-bold"
                      style={{ color: active ? 'var(--accent-primary)' : 'var(--text-primary)' }}
                    >
                      {node.title}
                    </div>
                    <div className="mono truncate text-[9.5px]" style={{ color: 'var(--text-muted)' }}>
                      {node.outputLabel}
                    </div>
                  </div>
                  {retention !== null && (
                    <div
                      className="mx-1.5 mb-1 h-[2px] w-auto overflow-hidden rounded-full"
                      style={{ background: 'var(--bg-surface-alt)' }}
                      title={`保留率 ${retention}%`}
                    >
                      <div
                        className="h-full rounded-full"
                        style={{
                          width: `${retention}%`,
                          background:
                            retention >= 60
                              ? 'var(--sem-inlier)'
                              : retention >= 30
                                ? 'var(--sem-anchor)'
                                : 'var(--sem-outlier)',
                        }}
                      />
                    </div>
                  )}
                </button>

                {idx < nodes.length - 1 && (
                  <div
                    className="flex items-center self-center px-0.5 transition-colors"
                    style={{
                      color: done
                        ? 'rgba(5, 150, 105, 0.55)'
                        : active
                          ? 'var(--accent-primary)'
                          : 'var(--text-muted)',
                    }}
                  >
                    <ChevronRight className="h-3.5 w-3.5" />
                  </div>
                )}
              </React.Fragment>
            );
          }

          // 标准模式（无缩略图或非紧凑模式）：保留原有详细卡片
          return (
            <React.Fragment key={node.id}>
              <button
                type="button"
                onClick={() => onStepSelect?.(idx)}
                disabled={!onStepSelect}
                aria-current={active ? 'step' : undefined}
                className={`relative flex min-w-[168px] flex-1 flex-col overflow-hidden rounded-xl border px-3 py-2 text-left transition-all ${
                  active ? 'flow-node-active' : ''
                } ${onStepSelect ? 'cursor-pointer' : 'cursor-default'}`}
                style={
                  active
                    ? {
                        borderColor: 'var(--accent-primary)',
                        background: 'var(--accent-primary-soft)',
                        boxShadow: '0 4px 16px rgba(79, 70, 229, 0.14)',
                      }
                    : {
                        borderColor: done ? 'rgba(5, 150, 105, 0.28)' : 'var(--border-subtle)',
                        background: 'var(--bg-surface)',
                      }
                }
              >
                {/* 顶部：编号、缩略图与指标 */}
                <div className="flex items-start justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span
                      className="mono rounded-full px-1.5 py-0.5 text-[10px] font-bold"
                      style={{
                        background: active ? 'var(--accent-primary)' : 'var(--bg-surface-alt)',
                        color: active ? '#fff' : 'var(--text-muted)',
                      }}
                    >
                      {idx + 1}
                    </span>
                    {node.metricLabel && (
                      <span
                        className="mono text-[10px] font-semibold"
                        style={{ color: 'var(--accent-secondary)' }}
                      >
                        {node.metricLabel}
                      </span>
                    )}
                  </div>

                  {hasThumb && (
                    <div
                      className="grid shrink-0 place-items-center overflow-hidden rounded-md border"
                      style={{
                        width: 48,
                        height: 36,
                        borderColor: 'var(--border-subtle)',
                        background: 'var(--bg-stage-light)',
                      }}
                    >
                      {node.thumbnailUrl ? (
                        <img
                          src={node.thumbnailUrl}
                          alt={node.title}
                          style={{ width: '100%', height: '100%', objectFit: 'cover' }}
                        />
                      ) : (
                        node.previewNode
                      )}
                    </div>
                  )}
                </div>

                <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
                  <span className="text-xs font-bold" style={{ color: 'var(--text-primary)' }}>
                    {node.title}
                  </span>
                  {node.shapeBadge && (
                    <span
                      className="mono rounded px-1.5 py-0.5 text-[10px] font-semibold"
                      style={{
                        background: 'var(--accent-secondary-soft)',
                        color: 'var(--accent-secondary)',
                      }}
                    >
                      {node.shapeBadge}
                    </span>
                  )}
                  {node.latencyLabel && (
                    <span className="mono text-[10px]" style={{ color: 'var(--text-muted)' }}>
                      {node.latencyLabel}
                    </span>
                  )}
                </div>

                <div className="mt-1.5 space-y-1 text-[11px] leading-relaxed">
                  <div>
                    <span style={{ color: 'var(--text-muted)' }}>输入 </span>
                    <span className="mono" style={{ color: 'var(--text-secondary)' }}>
                      {node.inputLabel}
                    </span>
                  </div>
                  <div>
                    <span style={{ color: 'var(--text-muted)' }}>输出 </span>
                    <span className="mono font-semibold" style={{ color: 'var(--text-primary)' }}>
                      {node.outputLabel}
                    </span>
                  </div>
                  {node.detailLabel && (
                    <div style={{ color: 'var(--text-muted)' }}>{node.detailLabel}</div>
                  )}
                </div>

                {/* 底部：保留率细进度条 */}
                {retention !== null && (
                  <div
                    className="mt-2 h-[3px] w-full overflow-hidden rounded-full"
                    style={{ background: 'var(--bg-surface-alt)' }}
                    title={`保留率 ${retention}%`}
                  >
                    <div
                      className="h-full rounded-full transition-all"
                      style={{
                        width: `${retention}%`,
                        background:
                          retention >= 60
                            ? 'var(--sem-inlier)'
                            : retention >= 30
                              ? 'var(--sem-anchor)'
                              : 'var(--sem-outlier)',
                      }}
                    />
                  </div>
                )}
              </button>

              {idx < nodes.length - 1 && (
                <div
                  className="flex items-center self-center px-0.5 transition-colors"
                  style={{
                    color: done
                      ? 'rgba(5, 150, 105, 0.55)'
                      : active
                        ? 'var(--accent-primary)'
                        : 'var(--text-muted)',
                  }}
                >
                  <ChevronRight className="h-4 w-4" />
                </div>
              )}
            </React.Fragment>
          );
        })}
      </div>
    </section>
  );
};
