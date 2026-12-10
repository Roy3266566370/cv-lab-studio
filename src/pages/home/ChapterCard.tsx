import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import type { CSSProperties, PointerEvent } from 'react';
import { createPortal } from 'react-dom';
import { ArrowRight } from 'lucide-react';
import { Link } from 'react-router-dom';
import { chapterPath } from '../../core/registry';
import type { ChapterLabEntry, ChapterSpec } from '../../core/types';
import { ChapterMicroSvg, getChapterVisual, LayerDots } from './chapterVisuals';
import { useReveal } from './useReveal';

interface PreviewState {
  entry: ChapterLabEntry;
  anchor: DOMRect;
}

export function ChapterCard({ chapter }: { chapter: ChapterSpec }) {
  const cardRef = useReveal<HTMLElement>();
  const tooltipRef = useRef<HTMLDivElement>(null);
  const [preview, setPreview] = useState<PreviewState | null>(null);
  const visual = getChapterVisual(chapter);

  useEffect(() => {
    if (!preview) return;
    const hide = () => setPreview(null);
    window.addEventListener('scroll', hide, { capture: true, passive: true });
    window.addEventListener('resize', hide);
    return () => {
      window.removeEventListener('scroll', hide, true);
      window.removeEventListener('resize', hide);
    };
  }, [preview]);

  useLayoutEffect(() => {
    const tooltip = tooltipRef.current;
    if (!preview || !tooltip) return;
    const { width, height } = tooltip.getBoundingClientRect();
    const { anchor } = preview;
    const gap = 8;
    const margin = 12;
    const left = Math.max(margin, Math.min(anchor.right - width, window.innerWidth - width - margin));
    const below = anchor.bottom + gap;
    const above = anchor.top - gap - height;
    const top = below + height <= window.innerHeight - margin ? below : Math.max(margin, above);
    tooltip.style.left = `${left}px`;
    tooltip.style.top = `${top}px`;
  }, [preview]);

  function handlePointerMove(event: PointerEvent<HTMLElement>) {
    if (event.pointerType !== 'mouse') return;
    const card = event.currentTarget;
    const bounds = card.getBoundingClientRect();
    const x = event.clientX - bounds.left;
    const y = event.clientY - bounds.top;
    card.style.setProperty('--mx', `${x}px`);
    card.style.setProperty('--my', `${y}px`);
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    const rotateX = (y / bounds.height - 0.5) * -5;
    const rotateY = (x / bounds.width - 0.5) * 5;
    card.style.transform = `perspective(1100px) rotateX(${rotateX.toFixed(2)}deg) rotateY(${rotateY.toFixed(2)}deg) translateY(-4px)`;
  }

  function showPreview(anchor: HTMLElement, entry: ChapterLabEntry) {
    setPreview({ anchor: anchor.getBoundingClientRect(), entry });
  }

  return (
    <article
      ref={cardRef}
      aria-labelledby={chapter.id}
      className={`ha-mod-card spectral-card ha-reveal${chapter.featured ? ' ha-mod-card--featured' : ''}`}
      style={{ '--accent': visual.accent } as CSSProperties}
      onPointerMove={handlePointerMove}
      onPointerLeave={(event) => { event.currentTarget.style.transform = ''; }}
    >
      <span className="ha-glow" aria-hidden="true" />
      <span className="ha-edge" aria-hidden="true" />

      <div className="ha-featured-left">
        <div className="ha-mod-head">
          <span className="ha-mod-code mono">{chapter.code} · {chapter.chapterLabel}</span>
          <span className="ha-mod-engine mono">
            <LayerDots summary={chapter.engineSummary} />{chapter.engineSummary}
          </span>
        </div>
        <div className="ha-mod-visual" aria-hidden="true">
          <span className="ha-cap mono">{visual.caption}</span>
          <span className="ha-cap right mono">{visual.metric}</span>
          <ChapterMicroSvg chapterId={chapter.id} accent={visual.accent} />
        </div>
        <h3 id={chapter.id} className="ha-mod-title">{chapter.title}</h3>
        <p className="ha-mod-desc">{chapter.description}</p>
        <div className="ha-mod-tags">
          {chapter.tags.map((tag) => <span className="ha-mod-tag" key={tag}>{tag}</span>)}
        </div>
      </div>

      <div className="ha-featured-right">
        <ul className="ha-mod-labs">
          {chapter.entries.map((entry, index) => (
            <li key={entry.entryId}>
              <Link
                to={chapterPath(chapter.id, entry.entryId)}
                className="ha-lab-row"
                onMouseEnter={(event) => showPreview(event.currentTarget, entry)}
                onMouseLeave={() => setPreview(null)}
                onFocus={(event) => showPreview(event.currentTarget, entry)}
                onBlur={() => setPreview(null)}
              >
                <span className="ha-lab-idx mono" aria-hidden="true">{String(index + 1).padStart(2, '0')}</span>
                <span className="ha-lab-name">{entry.title}</span>
                <span className="ha-lab-engine mono" aria-hidden="true">{entry.engine}</span>
                <ArrowRight className="ha-lab-arrow h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              </Link>
            </li>
          ))}
        </ul>
        <div className="ha-mod-foot mono">
          <Link
            to={chapterPath(chapter.id)}
            className="ha-mod-enter"
            aria-label={`${chapter.featured ? '进入专题' : '进入章节'} · ${chapter.title}`}
          >
            {chapter.featured ? '进入专题' : '进入章节'} <span aria-hidden="true">→</span>
          </Link>
        </div>
      </div>

      {preview && createPortal(
        <div ref={tooltipRef} className="ha-lab-preview show" aria-hidden="true">
          <div className="ha-lp-top">
            <span className="ha-lp-engine mono"><LayerDots summary={preview.entry.engine} />{preview.entry.engine}</span>
            <span className="ha-lp-title">{preview.entry.title}</span>
          </div>
          <p className="ha-lp-sub">{preview.entry.subtitle}</p>
          <div className="ha-lp-tags">
            {preview.entry.tags.map((tag) => <span key={tag}>{tag}</span>)}
          </div>
        </div>,
        document.body,
      )}
    </article>
  );
}
