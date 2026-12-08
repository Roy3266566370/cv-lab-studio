import React, { useMemo } from 'react';
import katex from 'katex';
import { normalizeFormulaToLatex } from './mathNormalize';

export interface MathFormulaProps {
  /** 原始公式字符串（可为混合 Unicode 人读记号，内部自动规范化为 LaTeX） */
  tex: string;
  /** 行间公式模式：居中排印、整体更大气 */
  displayMode?: boolean;
  className?: string;
}

/**
 * KaTeX 真数学排版组件。
 * 输入兼容各模块既有的人读公式，渲染失败时静默降级为等宽公式块，绝不白屏。
 */
export const MathFormula: React.FC<MathFormulaProps> = ({ tex, displayMode = false, className }) => {
  const rendered = useMemo(() => {
    const normalized = normalizeFormulaToLatex(tex ?? '');
    if (!normalized) return { ok: false as const, html: '', reason: 'empty' };
    try {
      return {
        ok: true as const,
        html: katex.renderToString(normalized, {
          throwOnError: true,
          strict: 'ignore',
          displayMode,
          output: 'html',
        }),
      };
    } catch {
      return { ok: false as const, html: '', reason: 'error' };
    }
  }, [tex, displayMode]);

  if (!rendered.ok) {
    // 降级：保留原始公式文本的美观等宽块
    if (rendered.reason === 'empty') {
      return <span className={className}>（暂无公式）</span>;
    }
    return (
      <code
        className={`mono block overflow-x-auto rounded-md px-2.5 py-1.5 text-[12.5px] ${className ?? ''}`}
        style={{ background: 'var(--bg-surface-alt)', color: 'var(--accent-primary)' }}
      >
        {tex}
      </code>
    );
  }

  return (
    <div
      className={`math-formula overflow-x-auto ${displayMode ? 'py-1 text-center' : ''} ${className ?? ''}`}
      style={{ fontSize: displayMode ? 17 : 14 }}
      // KaTeX 输出的受信任静态 HTML，公式来源于本地模块常量，不涉及外部用户输入
      dangerouslySetInnerHTML={{ __html: rendered.html }}
    />
  );
};

export default MathFormula;
