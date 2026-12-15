import { describe, it, expect } from 'vitest';
import { normalizeFormulaToLatex } from '../mathNormalize';

describe('normalizeFormulaToLatex 公式规范化', () => {
  it('空字符串返回空串', () => {
    expect(normalizeFormulaToLatex('')).toBe('');
    expect(normalizeFormulaToLatex('   ')).toBe('');
  });

  it('常见 Unicode 数学符号被映射为 LaTeX 命令', () => {
    const tex = normalizeFormulaToLatex('a ∈ ℝ , b ≤ c ≥ d ≠ e ≈ f × g · h');
    expect(tex).toContain('\\in');
    expect(tex).toContain('\\mathbb{R}');
    expect(tex).toContain('\\le');
    expect(tex).toContain('\\ge');
    expect(tex).toContain('\\neq');
    expect(tex).toContain('\\approx');
    expect(tex).toContain('\\times');
    expect(tex).toContain('\\cdot');
  });

  it('根号与随后的圆括号配对为 \\sqrt{...}', () => {
    const tex = normalizeFormulaToLatex('G = √(G_x² + G_y²)');
    expect(tex).toContain('\\sqrt{G_x^{2}');
    expect(tex).toContain('G_y^{2}}');
    // 原圆括号不应残留为普通括号
    expect(tex).not.toContain('(');
  });

  it('连续 Unicode 上标合并为单个上标组，避免双上标', () => {
    expect(normalizeFormulaToLatex('M⁻¹')).toContain('M^{-1}');
    expect(normalizeFormulaToLatex('W₂⁽ⁱ⁾')).toBe('W_{2}^{(i)}');
    expect(normalizeFormulaToLatex('Fₗ₋₁')).toBe('F_{l-1}');
    expect(normalizeFormulaToLatex('Iᴴˣᵂˣ³')).toBe('I^{H\\times W\\times 3}');
  });

  it('集合花括号转义，而上下标花括号保留为分组', () => {
    const tex = normalizeFormulaToLatex('h = |{ d_i ∈ I }| , x^{28×28}');
    expect(tex).toContain('\\{');
    expect(tex).toContain('\\}');
    expect(tex).toContain('^{28');
  });

  it('中文说明包入 \\text，英文单词包入 \\mathrm', () => {
    const tex = normalizeFormulaToLatex('任一级为负立即 Reject');
    expect(tex).toContain('\\text{');
    expect(tex).toContain('\\mathrm{Reject}');
  });
});
