import React, { useCallback, useEffect } from 'react';
import { ChevronLeft, ChevronRight, Pause, Play, RotateCcw } from 'lucide-react';

export interface SubStepMarker {
  index: number;
  label: string;
  tone?: 'info' | 'success' | 'warning';
}

export interface SubStepScrubberProps {
  title: string;
  current: number;
  total: number;
  onChange: (index: number) => void;
  isPlaying?: boolean;
  onTogglePlay?: () => void;
  onReset?: () => void;
  stepSummary?: string;
  positionLabel?: string;
  markers?: SubStepMarker[];
  /** 默认 "轮"，可传 "跳" / "次" / "步" */
  unitLabel?: string;
  /** 播放时的自动步进间隔（毫秒），默认 700ms */
  autoPlayIntervalMs?: number;
}

const MARKER_TONE_COLOR: Record<NonNullable<SubStepMarker['tone']>, string> = {
  info: 'var(--accent-secondary)',
  success: 'var(--sem-inlier)',
  warning: 'var(--sem-anchor)',
};

export const SubStepScrubber: React.FC<SubStepScrubberProps> = ({
  title,
  current,
  total,
  onChange,
  isPlaying,
  onTogglePlay,
  onReset,
  stepSummary,
  positionLabel,
  markers = [],
  unitLabel = '轮',
  autoPlayIntervalMs = 700,
}) => {
  const maxIndex = Math.max(0, total - 1);
  const safeCurrent = Math.max(0, Math.min(maxIndex, current));

  const step = useCallback(
    (delta: number) => {
      const next = Math.max(0, Math.min(maxIndex, safeCurrent + delta));
      if (next !== safeCurrent) onChange(next);
    },
    [maxIndex, safeCurrent, onChange],
  );

  // 若调用方未自行接管播放，则组件内部驱动逐轮自动推进。
  useEffect(() => {
    if (!isPlaying) return;
    const timer = window.setInterval(() => {
      if (safeCurrent >= maxIndex) {
        onChange(0);
      } else {
        onChange(safeCurrent + 1);
      }
    }, autoPlayIntervalMs);
    return () => window.clearInterval(timer);
  }, [isPlaying, safeCurrent, maxIndex, onChange, autoPlayIntervalMs]);

  const percent = maxIndex > 0 ? (safeCurrent / maxIndex) * 100 : 0;

  return (
    <div
      className="rounded-xl border px-3.5 py-3"
      style={{
        background: 'var(--bg-surface-alt)',
        borderColor: 'var(--border-subtle)',
      }}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="text-xs font-bold" style={{ color: 'var(--text-primary)' }}>
          {title}
        </div>
        <div className="mono text-[11px]" style={{ color: 'var(--accent-primary)' }}>
          {positionLabel ?? `${unitLabel} ${safeCurrent} / ${maxIndex}`}
        </div>
      </div>

      {stepSummary && (
        <div className="mt-0.5 text-[11px] leading-relaxed" style={{ color: 'var(--text-secondary)' }}>
          {stepSummary}
        </div>
      )}

      {/* 滑块 + 标记点轨道 */}
      <div className="substep-track mt-2.5">
        {/* 已推进进度底轨 */}
        <div
          className="pointer-events-none absolute left-0 top-1/2 h-[4px] -translate-y-1/2 rounded-full"
          style={{ width: `${percent}%`, background: 'var(--accent-primary)', opacity: 0.28 }}
        />
        <input
          type="range"
          min={0}
          max={maxIndex}
          step={1}
          value={safeCurrent}
          onChange={(e) => onChange(Number(e.target.value))}
          aria-label={title}
          aria-valuetext={positionLabel}
        />
        {markers.map((marker) => {
          const left = maxIndex > 0 ? (marker.index / maxIndex) * 100 : 0;
          const reached = marker.index <= safeCurrent;
          const color = MARKER_TONE_COLOR[marker.tone ?? 'info'];
          return (
            <button
              key={`${marker.index}-${marker.label}`}
              type="button"
              title={marker.label}
              onClick={() => onChange(marker.index)}
              className="substep-marker grid h-3 w-3 place-items-center rounded-full border transition-transform hover:scale-125"
              style={{
                left: `${left}%`,
                background: reached ? color : 'var(--bg-surface)',
                borderColor: color,
              }}
            />
          );
        })}
      </div>

      {/* 控制按钮组 */}
      <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => step(-1)}
            disabled={safeCurrent <= 0}
            title="上一子步"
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
            onClick={() => step(1)}
            disabled={safeCurrent >= maxIndex}
            title="下一子步"
            className="grid h-7 w-7 cursor-pointer place-items-center rounded-full border disabled:cursor-not-allowed disabled:opacity-40"
            style={{
              background: 'var(--bg-surface)',
              borderColor: 'var(--border-subtle)',
              color: 'var(--text-primary)',
            }}
          >
            <ChevronRight className="h-3.5 w-3.5" />
          </button>

          {onTogglePlay && (
            <button
              type="button"
              onClick={onTogglePlay}
              title="播放/暂停逐轮推演 (Space)"
              className="ml-1 flex cursor-pointer items-center gap-1.5 rounded-full px-3 py-1.5 text-xs font-semibold text-white shadow-sm transition-opacity hover:opacity-90"
              style={{ background: 'var(--btn-gradient)' }}
            >
              {isPlaying ? (
                <>
                  <Pause className="h-3.5 w-3.5" />
                  暂停
                </>
              ) : (
                <>
                  <Play className="h-3.5 w-3.5" />
                  播放
                </>
              )}
            </button>
          )}
        </div>

        {onReset && (
          <button
            type="button"
            onClick={onReset}
            title="重置到起始子步"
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
      </div>
    </div>
  );
};
