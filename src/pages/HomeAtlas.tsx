import React, { useEffect, useRef, useState } from 'react';
import { ChevronDown, Cpu, Layers, Palette, Sparkles } from 'lucide-react';
import { CHAPTER_REGISTRY, TOTAL_CHAPTER_ENTRIES } from '../core/registry';
import { HeroConstellationCanvas } from '../components/layout/PrismBackdrop';
import { ChapterCard } from './home/ChapterCard';
import { KnowledgeAtlas } from './home/KnowledgeAtlas';
import { TheatreStage } from './home/TheatreStage';
import { useReveal } from './home/useReveal';

const SEMANTIC_SWATCHES = [
  { label: '镜面纸白', hex: '#FAFBFD', note: '页面底色' },
  { label: '光谱靛紫', hex: '#4F46E5', note: '主强调色' },
  { label: '棱镜青', hex: '#06B6D4', note: '辅助强调色' },
  { label: '内点 / 保留', hex: '#059669', note: '匹配内点 · 保留框' },
  { label: '外点 / 抑制', hex: '#E11D48', note: '误匹配 · NMS 抑制' },
  { label: '锚框 / 候选', hex: '#D97706', note: 'Anchor · 候选框' },
  { label: '掩码 / 关键点', hex: '#7C3AED', note: '分割掩码 · 关键点' },
];

/** 数字滚动计数 */
const CountUp: React.FC<{ value: number }> = ({ value }) => {
  const [display, setDisplay] = useState(value);

  useEffect(() => {
    let cur = 0;
    let rafId = 0;
    const tick = () => {
      cur += Math.max(1, Math.ceil((value - cur) / 6));
      if (cur >= value) {
        setDisplay(value);
        return;
      }
      setDisplay(cur);
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [value]);

  return <>{display}</>;
};

export const HomeAtlas: React.FC = () => {
  const [legendOpen, setLegendOpen] = useState(false);
  const spotlightRef = useRef<HTMLDivElement | null>(null);
  const legendRef = useReveal<HTMLElement>();

  // 全局光标聚光：rAF 节流写入 CSS 变量
  useEffect(() => {
    const el = spotlightRef.current;
    if (!el) return;
    let pending = false;
    let cx = 0;
    let cy = 0;
    const onMove = (e: MouseEvent) => {
      cx = e.clientX;
      cy = e.clientY;
      if (pending) return;
      pending = true;
      requestAnimationFrame(() => {
        el.style.setProperty('--cx', `${cx}px`);
        el.style.setProperty('--cy', `${cy}px`);
        pending = false;
      });
    };
    window.addEventListener('mousemove', onMove, { passive: true });
    return () => window.removeEventListener('mousemove', onMove);
  }, []);

  return (
    <div className="space-y-7">
      <div className="ha-dots" aria-hidden="true" />
      <div className="ha-spotlight" ref={spotlightRef} aria-hidden="true" />

      {/* 镜头镀膜 Hero 区 + 特征点微星座交互 Canvas */}
      <section className="ha-hero spectral-card vf-corners">
        <div className="ha-hero-lens" aria-hidden="true" />
        <HeroConstellationCanvas />

        <div className="ha-hero-grid">
          <div>
            <div className="ha-eyebrow mono">
              <Sparkles className="h-3.5 w-3.5" />
              计算机视觉课程 · 算法过程可视化平台
            </div>

            <h1 className="ha-hero-title">
              <span className="ha-line">
                <span className="ha-grad-text">打开计算机视觉黑盒</span>：
              </span>
              <span className="ha-line">从像素卷积到深度视觉流水线</span>
            </h1>

            <p className="ha-hero-desc">
              按课程第 1–8 章脉络拆解核心视觉算法。逐步查看中间结果，调整参数即时重算，体验传统算子实时演算、深度模型浏览器离线推理与 7 次上机真实实验数据。
            </p>

            <div className="ha-traits">
              <span className="ha-trait">
                <i />
                算法逐步拆解
              </span>
              <span className="ha-trait">
                <i />
                参数即时联动
              </span>
              <span className="ha-trait">
                <i />
                公式与伪代码同步高亮
              </span>
              <span className="ha-trait">
                <i />
                摄像头实时体验
              </span>
            </div>

            <div className="ha-hero-stats">
              <div className="ha-stat">
                <div className="ha-stat-val mono">
                  <CountUp value={TOTAL_CHAPTER_ENTRIES} />
                </div>
                <div className="ha-stat-label">算法解剖入口</div>
              </div>
              <div className="ha-stat">
                <div className="ha-stat-val mono">
                  <CountUp value={CHAPTER_REGISTRY.length + 1} />
                </div>
                <div className="ha-stat-label">课程章节与专题</div>
              </div>
              <div className="ha-stat">
                <div className="ha-stat-val mono">
                  <CountUp value={7} />
                </div>
                <div className="ha-stat-label">次上机真实实验</div>
              </div>
            </div>
          </div>
        </div>
      </section>

      <TheatreStage />
      <section aria-labelledby="course-chapters">
        <header className="ha-sec-head">
          <div>
            <div className="ha-sec-title">
              <span className="ha-icon"><Layers className="h-5 w-5" aria-hidden="true" /></span>
              <h2 id="course-chapters">课程核心章节图谱</h2>
              <span className="ha-sec-chip mono" aria-hidden="true">CH2–CH8 CHAPTER ATLAS</span>
            </div>
            <p className="ha-sec-sub">选择算法直接查看对应实验。悬停或聚焦实验入口可预览交互内容。</p>
          </div>
          <div className="ha-sec-aside mono"><Cpu className="h-3.5 w-3.5" aria-hidden="true" />纯前端离线计算</div>
        </header>
        <div className="ha-atlas-grid">
          {CHAPTER_REGISTRY.filter((chapter) => !chapter.featured).map((chapter) => (
            <ChapterCard key={chapter.id} chapter={chapter} />
          ))}
        </div>
        <div className="ha-featured-wrap">
          {CHAPTER_REGISTRY.filter((chapter) => chapter.featured).map((chapter) => (
            <ChapterCard key={chapter.id} chapter={chapter} />
          ))}
        </div>
      </section>
      <KnowledgeAtlas />

      {/* 全站统一 CV 语义色图例：默认折叠为一行，点击展开 */}
      <section className="spectral-card ha-legend-card ha-reveal" ref={legendRef}>
        <button
          type="button"
          onClick={() => setLegendOpen((v) => !v)}
          aria-expanded={legendOpen}
          className="ha-legend-toggle"
        >
          <span className="left">
            <Palette className="h-4 w-4" style={{ color: 'var(--accent-primary)' }} />
            <span className="t">全站统一 CV 视觉语义色图例</span>
            <span className="s">跨模块检测框、匹配连线、阈值矩阵共用同一套语义颜色</span>
          </span>
          <span className="right">
            {legendOpen ? '收起' : '展开'}
            <ChevronDown className="chev h-3.5 w-3.5" />
          </span>
        </button>

        {legendOpen && (
          <div className="ha-legend-body">
            <div className="ha-swatches mono">
              {SEMANTIC_SWATCHES.map((s) => (
                <div key={s.hex} className="ha-swatch">
                  <i style={{ background: s.hex }} />
                  <span>{s.label}</span>
                  <em>
                    {s.hex} · {s.note}
                  </em>
                </div>
              ))}
            </div>

            <div className="ha-legend-demo" aria-hidden="true">
              <svg viewBox="0 0 340 116" fill="none">
                <rect x="6" y="10" width="112" height="96" rx="10" fill="#111A33" stroke="rgba(148,163,184,.25)" />
                <rect x="222" y="10" width="112" height="96" rx="10" fill="#111A33" stroke="rgba(148,163,184,.25)" />
                <path d="M240 96 C 252 56, 286 44, 322 62 L322 96 Z" fill="#7C3AED" opacity=".38" />
                <path d="M240 96 C 252 56, 286 44, 322 62" stroke="#A78BFA" strokeWidth="1.4" />
                <rect x="236" y="24" width="66" height="52" rx="5" stroke="#D97706" strokeWidth="1.6" strokeDasharray="5 4" />
                <rect x="236" y="24" width="26" height="11" fill="#D97706" />
                <g strokeWidth="1.4">
                  <line x1="34" y1="34" x2="248" y2="40" stroke="#059669" />
                  <line x1="58" y1="62" x2="272" y2="56" stroke="#059669" />
                  <line x1="86" y1="40" x2="296" y2="48" stroke="#059669" />
                  <line x1="46" y1="86" x2="262" y2="84" stroke="#059669" />
                  <line x1="96" y1="78" x2="306" y2="30" stroke="#E11D48" strokeDasharray="4 3" />
                  <line x1="24" y1="56" x2="238" y2="92" stroke="#E11D48" strokeDasharray="4 3" />
                </g>
                <g fill="#0B1224" strokeWidth="2">
                  <circle cx="34" cy="34" r="4" stroke="#34D399" />
                  <circle cx="58" cy="62" r="4" stroke="#34D399" />
                  <circle cx="86" cy="40" r="4" stroke="#34D399" />
                  <circle cx="46" cy="86" r="4" stroke="#34D399" />
                  <circle cx="96" cy="78" r="4" stroke="#FB7185" />
                  <circle cx="24" cy="56" r="4" stroke="#FB7185" />
                  <circle cx="248" cy="40" r="4" stroke="#34D399" />
                  <circle cx="272" cy="56" r="4" stroke="#34D399" />
                  <circle cx="296" cy="48" r="4" stroke="#34D399" />
                  <circle cx="262" cy="84" r="4" stroke="#34D399" />
                </g>
                <text x="14" y="22" fontSize="8" fill="#94A3B8" fontFamily="monospace">
                  LEFT VIEW
                </text>
                <text x="230" y="22" fontSize="8" fill="#94A3B8" fontFamily="monospace">
                  RIGHT VIEW
                </text>
              </svg>
            </div>
          </div>
        )}
      </section>

      {/* 页脚 */}
      <footer className="ha-footer">
        <div className="ha-footer-inner">
          <div>CV-Lab Studio · 计算机视觉算法过程可视化平台 · Spectral Glass 主题</div>
          <div className="ha-footer-note">零后端 · 纯静态离线运行</div>
        </div>
      </footer>
    </div>
  );
};

export default HomeAtlas;
