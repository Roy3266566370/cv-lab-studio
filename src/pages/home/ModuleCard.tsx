import React, { useEffect, useState } from 'react';
import { createPortal } from 'react-dom';
import { ArrowRight } from 'lucide-react';
import type { AlgorithmLabSpec, ModuleSpec } from '../../core/types';
import { getModuleVisual, LayerDots, ModuleMicroSvg } from './moduleVisuals';
import { useReveal } from './useReveal';

interface ModuleCardProps {
  mod: ModuleSpec;
  onOpenModule: (moduleId: string) => void;
  onOpenLab: (moduleId: string, labId: string) => void;
}

interface PreviewState {
  lab: AlgorithmLabSpec;
  left: number;
  top: number;
  width: number;
}

/** 单个模块卡片：3D 视差、光标聚光边框、实验室悬浮预览 */
export const ModuleCard: React.FC<ModuleCardProps> = React.memo(({ mod, onOpenModule, onOpenLab }) => {
  const cardRef = useReveal<HTMLElement>();
  const [preview, setPreview] = useState<PreviewState | null>(null);
  const visual = getModuleVisual(mod.id);

  useEffect(() => {
    if (!preview) return;
    const hide = () => setPreview(null);
    window.addEventListener('scroll', hide, { passive: true });
    return () => window.removeEventListener('scroll', hide);
  }, [preview]);

  const handleMouseMove = (e: React.MouseEvent<HTMLElement>) => {
    const el = cardRef.current;
    if (!el) return;
    const r = el.getBoundingClientRect();
    const x = e.clientX - r.left;
    const y = e.clientY - r.top;
    el.style.setProperty('--mx', `${x}px`);
    el.style.setProperty('--my', `${y}px`);
    const rx = (y / r.height - 0.5) * -5;
    const ry = (x / r.width - 0.5) * 5;
    el.style.transform = `perspective(1100px) rotateX(${rx.toFixed(2)}deg) rotateY(${ry.toFixed(2)}deg) translateY(-4px)`;
  };

  const handleMouseLeave = () => {
    const el = cardRef.current;
    if (el) el.style.transform = '';
  };

  const showPreview = (e: React.MouseEvent<HTMLButtonElement>, lab: AlgorithmLabSpec) => {
    const row = e.currentTarget;
    const r = row.getBoundingClientRect();
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const width = Math.min(320, vw - 24);
    const estimatedHeight = 120;
    let left = r.right - width;
    if (left < 12) left = 12;
    if (left + width > vw - 12) left = vw - width - 12;
    let top = r.bottom + 8;
    if (top + estimatedHeight > vh - 12) top = Math.max(12, r.top - estimatedHeight - 8);
    setPreview({ lab, left, top, width });
  };

  return (
    <>
      <article
        ref={cardRef}
        id={`mod-${mod.id}`}
        className="ha-mod-card spectral-card ha-reveal"
        style={{ ['--accent' as string]: visual.accent, borderStyle: mod.isExtension ? 'dashed' : undefined }}
        onClick={() => onOpenModule(mod.id)}
        onMouseMove={handleMouseMove}
        onMouseLeave={handleMouseLeave}
      >
        <span className="ha-glow" />
        <span className="ha-edge" />

        <div className="ha-mod-head">
          <span className="ha-mod-code mono">
            {mod.code} · {mod.chapter}
          </span>
          <span className="ha-mod-engine mono">
            <LayerDots summary={mod.engineSummary} />
            {mod.engineSummary}
          </span>
        </div>

        <div className="ha-mod-visual">
          <span className="ha-cap mono">{visual.caption}</span>
          <span className="ha-cap right mono">{visual.metric}</span>
          <ModuleMicroSvg moduleId={mod.id} accent={visual.accent} />
        </div>

        <div className="ha-mod-title-row">
          <h2 className="ha-mod-title">{mod.title}</h2>
          <span className="ha-mod-count mono">{mod.labs.length} LABS</span>
        </div>

        <p className="ha-mod-desc">{mod.description}</p>

        <div className="ha-mod-labs">
          {mod.labs.map((lab, idx) => (
            <button
              key={lab.id}
              type="button"
              className="ha-lab-row"
              onClick={(e) => {
                e.stopPropagation();
                onOpenLab(mod.id, lab.id);
              }}
              onMouseEnter={(e) => showPreview(e, lab)}
              onMouseLeave={() => setPreview(null)}
            >
              <span className="ha-lab-idx mono">{String(idx + 1).padStart(2, '0')}</span>
              <span className="ha-lab-name">{lab.title}</span>
              <span className="ha-lab-engine mono">{lab.engine}</span>
              <ArrowRight className="ha-lab-arrow h-3.5 w-3.5 shrink-0" />
            </button>
          ))}
        </div>

        <div className="ha-mod-tags">
          {mod.tags.map((tag) => (
            <span key={tag} className="ha-mod-tag">
              {tag}
            </span>
          ))}
        </div>

        <div className="ha-mod-foot mono">
          <span>{mod.engineSummary}</span>
          <span className="ha-mod-enter">
            进入模块 <span>→</span>
          </span>
        </div>
      </article>

      {preview &&
        createPortal(
          <div
            className="ha-lab-preview show"
            style={{ left: preview.left, top: preview.top, width: preview.width }}
            aria-hidden="true"
          >
            <div className="ha-lp-top">
              <span className="ha-lp-engine mono">{preview.lab.engine}</span>
              <span className="ha-lp-title">{preview.lab.title}</span>
            </div>
            <p className="ha-lp-sub">{preview.lab.subtitle}</p>
            <div className="ha-lp-tags">
              {preview.lab.tags.map((tag) => (
                <span key={tag}>{tag}</span>
              ))}
            </div>
          </div>,
          document.body,
        )}
    </>
  );
});

ModuleCard.displayName = 'ModuleCard';
