import React from 'react';
import { MathFormula } from './MathFormula';

export interface LiveSubstitutionBlock {
  /** 如 "当前像素 (x=42, y=18) 实时代入" */
  label: string;
  /** 如 "D(18420) - B(9120) - C(8300) + A(4100)" */
  expression: string;
  /** 如 "= 5100 (均值 127.5)" */
  result: string;
  /** 如 "判定：强边缘保留 (>= 80)" */
  verdict?: string;
  verdictTone?: 'success' | 'danger' | 'neutral';
}

export interface FormulaCodeCardProps {
  title: string;
  description?: string;
  formula: string;
  pseudoCode?: string[];
  highlightLines?: number[];
  /** 当前选中/悬停样本的真实数值代入，支持单块或多块 */
  liveSubstitution?: LiveSubstitutionBlock | LiveSubstitutionBlock[];
}

const VERDICT_TONE_STYLE: Record<
  NonNullable<LiveSubstitutionBlock['verdictTone']>,
  { background: string; color: string }
> = {
  success: { background: 'rgba(5, 150, 105, 0.12)', color: 'var(--sem-inlier)' },
  danger: { background: 'rgba(225, 29, 72, 0.12)', color: 'var(--sem-outlier)' },
  neutral: { background: 'var(--accent-primary-soft)', color: 'var(--accent-primary)' },
};

function renderSubstitutionBlock(block: LiveSubstitutionBlock, key: React.Key) {
  const tone = block.verdictTone ?? 'neutral';
  const toneStyle = VERDICT_TONE_STYLE[tone];
  return (
    <div
      key={key}
      className="mono mt-2 space-y-1 rounded-md border px-2.5 py-2 text-xs"
      style={{
        background: 'var(--accent-primary-soft)',
        borderColor: 'var(--border-strong)',
      }}
    >
      <div
        className="text-[11px] font-bold"
        style={{ color: 'var(--accent-primary)', fontFamily: 'var(--font-sans)' }}
      >
        {block.label}
      </div>
      <div className="overflow-x-auto whitespace-nowrap leading-6" style={{ color: 'var(--text-secondary)' }}>
        {block.expression}
      </div>
      <div
        className="overflow-x-auto font-semibold whitespace-nowrap leading-6"
        style={{ color: 'var(--text-primary)' }}
      >
        {block.result}
      </div>
      {block.verdict && (
        <div>
          <span
            className="inline-block rounded px-1.5 py-0.5 text-[11px] font-semibold"
            style={{ background: toneStyle.background, color: toneStyle.color, fontFamily: 'var(--font-sans)' }}
          >
            {block.verdict}
          </span>
        </div>
      )}
    </div>
  );
}

export const FormulaCodeCard: React.FC<FormulaCodeCardProps> = ({
  title,
  description,
  formula,
  pseudoCode,
  highlightLines = [],
  liveSubstitution,
}) => {
  const blocks = Array.isArray(liveSubstitution)
    ? liveSubstitution
    : liveSubstitution
      ? [liveSubstitution]
      : [];

  return (
    <div
      className="border p-3.5 text-[13px]"
      style={{
        background: 'var(--bg-surface)',
        borderColor: 'var(--border-subtle)',
        borderLeft: '3px solid var(--accent-primary)',
        borderRadius: '0 var(--radius-inner) var(--radius-inner) 0',
        color: 'var(--text-secondary)',
      }}
    >
      <div className="mb-1.5 text-[13.5px] font-bold" style={{ color: 'var(--text-primary)' }}>
        {title}
      </div>
      {description && <div className="mb-2.5 text-xs leading-relaxed">{description}</div>}
      {/* 主公式区：KaTeX 真数学排版，居中并可横向自适应 */}
      <div
        className="rounded-md px-3 py-2.5"
        style={{ background: 'var(--bg-surface-alt)', color: 'var(--accent-primary)' }}
      >
        <MathFormula tex={formula} displayMode />
      </div>

      {blocks.map((block, idx) => renderSubstitutionBlock(block, idx))}

      {pseudoCode && pseudoCode.length > 0 && (
        <div
          className="mono mt-2.5 space-y-0.5 overflow-x-auto rounded-md border p-2.5 text-[12px] leading-6"
          style={{
            background: '#F8FAFC',
            borderColor: 'var(--border-subtle)',
          }}
        >
          {pseudoCode.map((line, idx) => {
            const hi = highlightLines.includes(idx);
            return (
              <div
                key={idx}
                className="flex items-center gap-2 rounded px-1.5 py-0.5 transition-colors"
                style={
                  hi
                    ? {
                        background: 'var(--accent-primary-soft)',
                        color: 'var(--accent-primary)',
                        fontWeight: 600,
                        boxShadow: 'inset 2px 0 0 var(--accent-primary)',
                      }
                    : { color: 'var(--text-secondary)' }
                }
              >
                <span className="w-4 shrink-0 select-none text-right opacity-50">{idx + 1}</span>
                <span className="whitespace-pre">{line}</span>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
