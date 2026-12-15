/**
 * 将各模块中既有的「混合 Unicode 公式字符串」安全规范化为标准 LaTeX。
 * 现有 15 个模块的公式多为人读记号（含中文说明、英文单词、√、Σ、∈ 等），
 * 这里做轻量转换：符号映射、英文单词/中文说明包入 \mathrm / \text、根号括号配对、
 * 连续上下标合并。目标不是逐字符学术级严谨，而是保证 KaTeX 不报错、版式美观、含义不丢。
 */

/** 单字符数学符号 → LaTeX 命令映射（先长后短，避免被截断） */
const SYMBOL_MAP: Record<string, string> = {
  '≤': '\\le ',
  '≥': '\\ge ',
  '≠': '\\neq ',
  '≈': '\\approx ',
  '×': '\\times ',
  '·': '\\cdot ',
  '±': '\\pm ',
  '¼': '\\frac{1}{4}',
  '½': '\\frac{1}{2}',
  '∈': '\\in ',
  '∉': '\\notin ',
  '∪': '\\cup ',
  '∩': '\\cap ',
  '∑': '\\sum ',
  'Σ': '\\sum ',
  '∇': '\\nabla ',
  '∂': '\\partial ',
  '∞': '\\infty ',
  '∧': '\\wedge ',
  '∨': '\\vee ',
  '∀': '\\forall ',
  '∃': '\\exists ',
  '→': '\\rightarrow ',
  '⇒': '\\Rightarrow ',
  '⇔': '\\Leftrightarrow ',
  '↝': '\\rightsquigarrow ',
  '↑': '\\uparrow ',
  '↓': '\\downarrow ',
  '‖': '\\|',
  '∥': '\\|',
  '⌊': '\\lfloor ',
  '⌋': '\\rfloor ',
  '⌈': '\\lceil ',
  '⌉': '\\rceil ',
  'ℝ': '\\mathbb{R} ',
  'ℕ': '\\mathbb{N} ',
  'ℤ': '\\mathbb{Z} ',
  'ℚ': '\\mathbb{Q} ',
  'ᵀ': '^{\\top}',
  '⊤': '^{\\top}',
  '°': '^{\\circ}',
  '\uE000': '\\mathbf{1}',
  '…': '\\ldots ',
  '∕': '/',
  '′': "'",
  'σ': '\\sigma ',
  'τ': '\\tau ',
  'θ': '\\theta ',
  'α': '\\alpha ',
  'β': '\\beta ',
  'γ': '\\gamma ',
  'δ': '\\delta ',
  'Δ': '\\Delta ',
  'ε': '\\varepsilon ',
  'ζ': '\\zeta ',
  'η': '\\eta ',
  'λ': '\\lambda ',
  'μ': '\\mu ',
  'ν': '\\nu ',
  'ξ': '\\xi ',
  'π': '\\pi ',
  'ρ': '\\rho ',
  'φ': '\\phi ',
  'χ': '\\chi ',
  'ψ': '\\psi ',
  'ω': '\\omega ',
  'Ω': '\\Omega ',
  'Λ': '\\Lambda ',
  'Φ': '\\Phi ',
  'Π': '\\Pi ',
};

/** Unicode 下标字符（数字与符号）→ 下标内容 */
const SUBSCRIPT_CHARS: Record<string, string> = {
  '₀': '0',
  '₁': '1',
  '₂': '2',
  '₃': '3',
  '₄': '4',
  '₅': '5',
  '₆': '6',
  '₇': '7',
  '₈': '8',
  '₉': '9',
  '₊': '+',
  '₋': '-',
  '₌': '=',
  '₍': '(',
  '₎': ')',
  'ₐ': 'a',
  'ₑ': 'e',
  'ₒ': 'o',
  'ₓ': 'x',
  'ᵢ': 'i',
  'ⱼ': 'j',
  'ₖ': 'k',
  'ₗ': 'l',
  'ₘ': 'm',
  'ₚ': 'p',
  '꜀': 'c',
  'ᵤ': 'u',
  'ᵥ': 'v',
  'ᵧ': 'y',
  'ₙ': 'n',
  'ₛ': 's',
  'ₜ': 't',
};

/** Unicode 上标字符（数字与符号）→ 上标内容 */
const SUPERSCRIPT_CHARS: Record<string, string> = {
  '⁰': '0',
  '¹': '1',
  '²': '2',
  '³': '3',
  '⁴': '4',
  '⁵': '5',
  '⁶': '6',
  '⁷': '7',
  '⁸': '8',
  '⁹': '9',
  '⁺': '+',
  '⁻': '-',
  '⁼': '=',
  '⁽': '(',
  '⁾': ')',
  'ⁿ': 'n',
  'ⁱ': 'i',
  'ᴴ': 'H',
  'ᵂ': 'W',
  'ˣ': '\\times ',
};

const isAsciiLetter = (ch: string) => /[A-Za-z]/.test(ch);
const isDigit = (ch: string) => /[0-9]/.test(ch);
/** 中文、全角标点与 CJK 符号：统一包入 \text */
const isCjk = (ch: string) => {
  const code = ch.codePointAt(0) ?? 0;
  return (
    (code >= 0x4e00 && code <= 0x9fff) ||
    (code >= 0x3000 && code <= 0x303f) ||
    (code >= 0xff00 && code <= 0xffef)
  );
};

/**
 * 规范化函数：把混合文本公式转成可被 KaTeX 接受的 LaTeX 字符串。
 * 空串或纯空白返回空串（调用方通常展示备用占位）。
 */
export function normalizeFormulaToLatex(raw: string): string {
  if (!raw || !raw.trim()) return '';

  // 代理对数学字符先折叠为 BMP 占位符，逐字符扫描才能正确识别
  const source = raw.replace(/\u{1D7D9}/gu, '\uE000');

  let out = '';
  let word = '';
  let cjk = '';
  let prevSpace = false;
  let prevSignificant = '';
  let parenDepth = 0;
  /** 根号待闭合深度栈：记录 \sqrt{ 之后应在哪一层括号闭合 */
  const sqrtStack: number[] = [];
  /** 花括号栈：group（^ / _ 后的分组）、cmdarg（LaTeX 命令参数分组）或 literal（集合花括号） */
  const braceStack: ('group' | 'cmdarg' | 'literal')[] = [];
  /** 刚透传了一个 LaTeX 命令（如 \frac），其后的 { 应视为参数分组 */
  let commandArgPending = false;

  const flushWord = () => {
    if (!word) return;
    out += word.length >= 2 ? `\\mathrm{${word}}` : word;
    word = '';
  };
  const flushCjk = () => {
    if (!cjk) return;
    out += `\\text{${cjk}}`;
    cjk = '';
  };

  let i = 0;
  while (i < source.length) {
    const ch = source[i];
    // 读取并清空「命令参数待定」标记，仅空格与参数花括号会延续它
    const argPending: boolean = commandArgPending;
    commandArgPending = false;

    // 组合附加符（如 ĥ 的抑扬符）：包裹前一个单字母
    if (ch === '\u0302' || ch === '\u0303' || ch === '\u0304' || ch === '\u0307') {
      const cmd = ch === '\u0303' ? 'tilde' : ch === '\u0304' ? 'bar' : ch === '\u0307' ? 'dot' : 'hat';
      if (word.length === 1) {
        out += `\\${cmd}{${word}}`;
        word = '';
      } else {
        flushWord();
        flushCjk();
        out += `\\${cmd}{}`;
      }
      prevSignificant = ch;
      prevSpace = false;
      i += 1;
      continue;
    }

    // 英文字母：累积成词，长度 ≥2 视为函数名/说明词，用 \mathrm 正体呈现
    if (isAsciiLetter(ch)) {
      flushCjk();
      word += ch;
      prevSignificant = ch;
      prevSpace = false;
      i += 1;
      continue;
    }

    // 中文与全角标点：累积成段，用 \text 呈现
    if (isCjk(ch)) {
      flushWord();
      cjk += ch;
      prevSignificant = ch;
      prevSpace = false;
      i += 1;
      continue;
    }

    // Unicode 下标/上标：连续同类字符合并为单个组，避免 “双上标” 报错
    if (SUBSCRIPT_CHARS[ch]) {
      flushWord();
      flushCjk();
      let content = '';
      while (i < source.length && SUBSCRIPT_CHARS[source[i]]) {
        content += SUBSCRIPT_CHARS[source[i]];
        i += 1;
      }
      out += `_{${content}}`;
      prevSignificant = ch;
      prevSpace = false;
      continue;
    }
    if (SUPERSCRIPT_CHARS[ch]) {
      flushWord();
      flushCjk();
      let content = '';
      while (i < source.length && SUPERSCRIPT_CHARS[source[i]]) {
        content += SUPERSCRIPT_CHARS[source[i]];
        i += 1;
      }
      out += `^{${content}}`;
      prevSignificant = ch;
      prevSpace = false;
      continue;
    }

    // 数字直出（前后刷新缓冲区）
    if (isDigit(ch)) {
      flushWord();
      flushCjk();
      out += ch;
      prevSignificant = ch;
      prevSpace = false;
      i += 1;
      continue;
    }

    // 根号：优先与其后的 ( ... ) 配对为 \sqrt{ ... }
    if (ch === '√') {
      flushWord();
      flushCjk();
      let j = i + 1;
      while (j < source.length && source[j] === ' ') j += 1;
      if (source[j] === '(') {
        out += '\\sqrt{';
        sqrtStack.push(parenDepth);
        prevSignificant = '√';
        parenDepth += 1; // 占位，配对的 ')' 会被吞掉
        i = j + 1;
        continue;
      }
      out += '\\surd ';
      prevSignificant = ch;
      prevSpace = false;
      i += 1;
      continue;
    }

    // 括号：维护深度，配合根号闭合
    if (ch === '(') {
      flushWord();
      flushCjk();
      out += '(';
      parenDepth += 1;
      prevSignificant = ch;
      prevSpace = false;
      i += 1;
      continue;
    }
    if (ch === ')') {
      flushWord();
      flushCjk();
      const top = sqrtStack[sqrtStack.length - 1];
      if (top !== undefined && top === parenDepth - 1) {
        out += '}';
        sqrtStack.pop();
      } else {
        out += ')';
      }
      parenDepth = Math.max(0, parenDepth - 1);
      prevSignificant = ch;
      prevSpace = false;
      i += 1;
      continue;
    }

    // 花括号：^ / _ 之后或 LaTeX 命令之后为分组，否则按集合字面意义转义
    if (ch === '{') {
      flushWord();
      flushCjk();
      const isGroup = prevSignificant === '^' || prevSignificant === '_' || argPending;
      out += isGroup ? '{' : '\\{';
      braceStack.push(argPending ? 'cmdarg' : isGroup ? 'group' : 'literal');
      prevSignificant = ch;
      prevSpace = false;
      i += 1;
      continue;
    }
    if (ch === '}') {
      flushWord();
      flushCjk();
      const kind = braceStack.pop();
      out += kind === 'literal' ? '\\}' : '}';
      // \frac{a}{b} 这类多参数命令：闭合一个参数后允许下一个 { 继续作为参数分组
      if (kind === 'cmdarg') commandArgPending = true;
      prevSignificant = ch;
      prevSpace = false;
      i += 1;
      continue;
    }

    // 空格：保留为显式间距，保证英文说明词之间不粘连
    if (ch === ' ') {
      flushWord();
      flushCjk();
      if (!prevSpace) out += '\\ ';
      prevSpace = true;
      commandArgPending = argPending;
      i += 1;
      continue;
    }

    // 数学模式需转义的特殊字符
    if (ch === '%' || ch === '#' || ch === '&' || ch === '$') {
      flushWord();
      flushCjk();
      out += `\\${ch}`;
      prevSignificant = ch;
      prevSpace = false;
      i += 1;
      continue;
    }
    if (ch === '@') {
      flushWord();
      flushCjk();
      out += '\\text{@}';
      prevSignificant = ch;
      prevSpace = false;
      i += 1;
      continue;
    }
    if (ch === '"') {
      flushWord();
      flushCjk();
      out += '\\text{"}';
      prevSignificant = ch;
      prevSpace = false;
      i += 1;
      continue;
    }
    if (ch === '~') {
      flushWord();
      flushCjk();
      out += '\\sim ';
      prevSignificant = ch;
      prevSpace = false;
      i += 1;
      continue;
    }
    if (ch === '\\') {
      // 以 \ 开头的合法 LaTeX 命令（如 \frac、\alpha）原样透传，避免被误转为 \backslash
      const cmd = /^\\[A-Za-z]+/.exec(source.slice(i));
      if (cmd) {
        flushWord();
        flushCjk();
        out += cmd[0];
        prevSignificant = ch;
        prevSpace = false;
        commandArgPending = true;
        i += cmd[0].length;
        continue;
      }
      // 其余反斜杠视为字面反斜杠，避免破坏 LaTeX
      flushWord();
      flushCjk();
      out += '\\backslash ';
      prevSignificant = ch;
      prevSpace = false;
      i += 1;
      continue;
    }

    // 其余常见 Unicode 数学符号
    if (SYMBOL_MAP[ch]) {
      flushWord();
      flushCjk();
      out += SYMBOL_MAP[ch];
      prevSignificant = ch;
      prevSpace = false;
      i += 1;
      continue;
    }

    // 其余字符（^ _ = + - * / < > , . : ; ! | ' [ ] 等）直接透传
    flushWord();
    flushCjk();
    out += ch;
    prevSignificant = ch;
    prevSpace = false;
    i += 1;
  }

  flushWord();
  flushCjk();
  // 兜底补全未闭合的根号分组，避免 KaTeX 解析失败
  while (sqrtStack.length > 0) {
    out += '}';
    sqrtStack.pop();
  }
  return out.trim();
}
