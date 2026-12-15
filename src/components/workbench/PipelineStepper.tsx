import React, { useEffect } from 'react';
import { Play, Pause, ChevronLeft, ChevronRight, RotateCcw } from 'lucide-react';
import type { PipelineStep } from '../../core/types';

export interface PipelineStepperProps {
  steps: PipelineStep[];
  currentStep: number;
  onStepChange: (stepIndex: number) => void;
  isPlaying?: boolean;
  onTogglePlay?: () => void;
  speed?: number;
  onSpeedChange?: (speed: number) => void;
  onReset?: () => void;
  rightSlot?: React.ReactNode;
  enableKeyboard?: boolean;
  showControls?: boolean;
}

const SPEEDS = [0.5, 1, 2];

export const PipelineStepper: React.FC<PipelineStepperProps> = ({
  steps,
  currentStep,
  onStepChange,
  isPlaying,
  onTogglePlay,
  speed = 1,
  onSpeedChange,
  onReset,
  rightSlot,
  enableKeyboard = true,
  showControls = true,
}) => {
  useEffect(() => {
    if (!enableKeyboard) return;
    const handleKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.isComposing || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.closest?.('audio, video, [role="slider"], [role="textbox"]') ||
          target.isContentEditable)
      ) {
        return;
      }
      if (e.key === 'ArrowLeft') {
        e.preventDefault();
        onStepChange(Math.max(0, currentStep - 1));
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        onStepChange(Math.min(steps.length - 1, currentStep + 1));
      } else if (e.key === ' ' && onTogglePlay) {
        if (e.target instanceof Element && e.target.closest('button, [role="button"], [role="tab"]')) return;
        e.preventDefault();
        onTogglePlay();
      }
    };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, [enableKeyboard, currentStep, steps.length, onStepChange, onTogglePlay]);

  if (!showControls) return null;

  return (
    <div
      className="flex flex-wrap items-center justify-between gap-3 border-b px-5 py-3"
      style={{
        background: 'var(--bg-surface-alt)',
        borderColor: 'var(--border-subtle)',
      }}
    >
      <div className="flex flex-wrap items-center gap-2" role="tablist" aria-label="算法流水线步骤">
        {steps.map((step, idx) => {
          const active = idx === currentStep;
          return (
            <button
              key={step.id}
              type="button"
              role="tab"
              aria-selected={active}
              onClick={() => onStepChange(idx)}
              className="flex cursor-pointer items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-semibold transition-all"
              style={
                active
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
              <span
                className="mono grid h-[18px] w-[18px] place-items-center rounded-full text-[11px]"
                style={
                  active
                    ? { background: 'var(--accent-primary)', color: '#FFFFFF' }
                    : { background: 'var(--bg-surface-alt)', color: 'var(--text-muted)' }
                }
              >
                {idx + 1}
              </span>
              <span>{step.title}</span>
            </button>
          );
        })}
      </div>

      <div className="flex flex-wrap items-center gap-2">
        {rightSlot}

        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => onStepChange(Math.max(0, currentStep - 1))}
            disabled={currentStep <= 0}
            title="上一步 (←)"
            className="grid h-7 w-7 cursor-pointer place-items-center rounded-full border disabled:cursor-not-allowed disabled:opacity-40"
            style={{
              background: 'var(--bg-surface)',
              borderColor: 'var(--border-subtle)',
              color: 'var(--text-primary)',
            }}
          >
            <ChevronLeft className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => onStepChange(Math.min(steps.length - 1, currentStep + 1))}
            disabled={currentStep >= steps.length - 1}
            title="下一步 (→)"
            className="grid h-7 w-7 cursor-pointer place-items-center rounded-full border disabled:cursor-not-allowed disabled:opacity-40"
            style={{
              background: 'var(--bg-surface)',
              borderColor: 'var(--border-subtle)',
              color: 'var(--text-primary)',
            }}
          >
            <ChevronRight className="h-3.5 w-3.5" />
          </button>
        </div>

        {onSpeedChange && (
          <div
            className="mono flex items-center rounded-full border p-0.5 text-[11px]"
            style={{
              background: 'var(--bg-surface)',
              borderColor: 'var(--border-subtle)',
            }}
          >
            {SPEEDS.map((s) => (
              <button
                key={s}
                type="button"
                onClick={() => onSpeedChange(s)}
                className="cursor-pointer rounded-full px-2 py-0.5 font-semibold transition-all"
                style={
                  speed === s
                    ? { background: 'var(--accent-primary-soft)', color: 'var(--accent-primary)' }
                    : { color: 'var(--text-muted)' }
                }
              >
                {s}x
              </button>
            ))}
          </div>
        )}

        {onReset && (
          <button
            type="button"
            onClick={onReset}
            title="重置状态"
            className="flex cursor-pointer items-center gap-1 rounded-full border px-2.5 py-1.5 text-xs font-semibold transition-all"
            style={{
              background: 'var(--bg-surface)',
              borderColor: 'var(--border-subtle)',
              color: 'var(--text-secondary)',
            }}
          >
            <RotateCcw className="h-3.5 w-3.5" />
            重置
          </button>
        )}

        {onTogglePlay && (
          <button
            type="button"
            onClick={onTogglePlay}
            title="播放/暂停过程动画 (Space)"
            className="flex cursor-pointer items-center gap-1.5 rounded-full px-3.5 py-1.5 text-xs font-semibold text-white shadow-sm transition-opacity hover:opacity-92"
            style={{ background: 'var(--btn-gradient)' }}
          >
            {isPlaying ? (
              <>
                <Pause className="h-3.5 w-3.5" />
                暂停动画
              </>
            ) : (
              <>
                <Play className="h-3.5 w-3.5" />
                播放过程
              </>
            )}
          </button>
        )}
      </div>
    </div>
  );
};
