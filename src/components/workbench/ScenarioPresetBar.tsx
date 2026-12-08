import React, { useState } from 'react';
import { Lightbulb, Wand2 } from 'lucide-react';

export interface ScenarioPreset {
  id: string;
  label: string;
  badge?: string;
  /** 点击后向观众展示的一句现象观察提示 */
  observation: string;
  onApply: () => void;
}

export interface ScenarioPresetBarProps {
  title?: string;
  presets: ScenarioPreset[];
  className?: string;
}

/**
 * 一键示范预设条：点击预设即应用参数，并在下方以信息条展示可观察的现象。
 */
export const ScenarioPresetBar: React.FC<ScenarioPresetBarProps> = ({
  title = '一键示范预设',
  presets,
  className,
}) => {
  const [activeId, setActiveId] = useState<string | null>(null);
  const active = presets.find((p) => p.id === activeId) ?? null;

  return (
    <div className={`space-y-1.5 ${className ?? ''}`}>
      <div className="flex flex-wrap items-center gap-1.5">
        <span
          className="mono flex items-center gap-1 text-[11px] font-bold"
          style={{ color: 'var(--text-muted)' }}
        >
          <Wand2 className="h-3.5 w-3.5" style={{ color: 'var(--accent-primary)' }} />
          {title}
        </span>
        {presets.map((p) => {
          const on = p.id === activeId;
          return (
            <button
              key={p.id}
              type="button"
              onClick={() => {
                p.onApply();
                setActiveId(p.id);
              }}
              className="flex cursor-pointer items-center gap-1 rounded-full border px-2.5 py-1 text-[11px] font-semibold transition-all"
              style={
                on
                  ? {
                      borderColor: 'var(--accent-primary)',
                      background: 'var(--accent-primary-soft)',
                      color: 'var(--accent-primary)',
                    }
                  : {
                      borderColor: 'var(--border-subtle)',
                      background: 'var(--bg-surface)',
                      color: 'var(--text-secondary)',
                    }
              }
            >
              {p.label}
              {p.badge && (
                <span
                  className="mono rounded px-1 text-[9.5px]"
                  style={{
                    background: on ? 'var(--accent-primary)' : 'var(--bg-surface-alt)',
                    color: on ? '#fff' : 'var(--text-muted)',
                  }}
                >
                  {p.badge}
                </span>
              )}
            </button>
          );
        })}
      </div>

      {active && (
        <div
          className="flex items-start gap-1.5 rounded-md border px-2.5 py-1.5 text-[12px] leading-relaxed"
          style={{
            background: 'rgba(6, 182, 212, 0.08)',
            borderColor: 'rgba(6, 182, 212, 0.28)',
            color: 'var(--text-secondary)',
          }}
        >
          <Lightbulb className="mt-0.5 h-3.5 w-3.5 shrink-0" style={{ color: 'var(--accent-secondary)' }} />
          <span>{active.observation}</span>
        </div>
      )}
    </div>
  );
};

export default ScenarioPresetBar;
