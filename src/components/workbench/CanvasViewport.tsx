import React, { useState, useEffect, useRef } from 'react';
import { Moon, Sun } from 'lucide-react';
import type { PixelProbeInfo } from '../../core/types';

export interface CanvasViewportProps {
  children: React.ReactNode;
  width?: number;
  height?: number;
  defaultDarkSlot?: boolean;
  darkSlot?: boolean;
  onDarkSlotChange?: (dark: boolean) => void;
  probe?: PixelProbeInfo | null;
  enableAutoCanvasProbe?: boolean;
  onCanvasProbe?: (probe: PixelProbeInfo) => void;
  captionLeft?: React.ReactNode;
  captionRight?: React.ReactNode;
  topRightExtra?: React.ReactNode;
  showRulers?: boolean;
  minHeight?: number;
  /** 显式要求保留外置顶栏状态条（默认 false：切换按钮与额外工具悬浮于画布右上角） */
  showTopBar?: boolean;
}

export const CanvasViewport: React.FC<CanvasViewportProps> = ({
  children,
  width = 360,
  height = 240,
  defaultDarkSlot = true,
  darkSlot: controlledDark,
  onDarkSlotChange,
  probe: externalProbe,
  enableAutoCanvasProbe = true,
  onCanvasProbe,
  captionLeft,
  captionRight,
  topRightExtra,
  showRulers = true,
  minHeight = 330,
  showTopBar = false,
}) => {
  const [internalDark, setInternalDark] = useState(defaultDarkSlot);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const toolbarRef = useRef<HTMLDivElement | null>(null);
  // 悬浮工具栏宽度：用于让 X 轴标尺右侧留白，避免标尺刻度被按钮压住
  const [toolbarWidth, setToolbarWidth] = useState(0);

  const isDark = controlledDark !== undefined ? controlledDark : internalDark;
  const toggleDark = () => {
    const next = !isDark;
    if (controlledDark === undefined) setInternalDark(next);
    onDarkSlotChange?.(next);
  };

  useEffect(() => {
    if (showTopBar) return;
    const el = toolbarRef.current;
    if (!el) return;
    const update = () => setToolbarWidth(el.offsetWidth);
    update();
    if (typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, [showTopBar]);

  const xTicks = [
    '0px',
    String(Math.round(width * 0.25)),
    String(Math.round(width * 0.5)),
    String(Math.round(width * 0.75)),
    `${width}px`,
  ];
  const yTicks = [
    '0',
    String(Math.round(height * 0.25)),
    String(Math.round(height * 0.5)),
    String(Math.round(height * 0.75)),
    String(height),
  ];

  // 悬浮于画布上且带标尺时，切换按钮收成精简图标按钮，尽量少占标尺空间
  const compactFloating = !showTopBar && showRulers;

  const darkToggleButton = compactFloating ? (
    <button
      type="button"
      onClick={toggleDark}
      aria-pressed={isDark}
      aria-label={isDark ? '切换为纯浅色画布' : '切换为外浅内暗观察窗'}
      title={isDark ? '切换为纯浅色画布' : '切换为外浅内暗观察窗'}
      className="grid h-7 w-7 cursor-pointer place-items-center rounded-full border transition-all"
      style={{
        background: isDark ? '#1E2544' : 'var(--bg-surface-solid)',
        borderColor: isDark ? 'rgba(99, 102, 241, 0.45)' : 'var(--border-subtle)',
        color: isDark ? '#E2E8F0' : 'var(--text-primary)',
      }}
    >
      {isDark ? (
        <Moon className="h-3.5 w-3.5 text-cyan-300" />
      ) : (
        <Sun className="h-3.5 w-3.5 text-amber-500" />
      )}
    </button>
  ) : (
    <button
      type="button"
      onClick={toggleDark}
      aria-pressed={isDark}
      title="一键切换外浅内暗局部观察窗与纯浅色画布"
      className="flex cursor-pointer items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11.5px] font-semibold transition-all"
      style={{
        background: isDark ? '#1E2544' : 'var(--bg-surface-solid)',
        borderColor: isDark ? 'rgba(99, 102, 241, 0.45)' : 'var(--border-subtle)',
        color: isDark ? '#E2E8F0' : 'var(--text-primary)',
      }}
    >
      {isDark ? (
        <>
          <Moon className="h-3.5 w-3.5 text-cyan-300" />
          <span>外浅内暗观察窗</span>
        </>
      ) : (
        <>
          <Sun className="h-3.5 w-3.5 text-amber-500" />
          <span>纯浅色画布</span>
        </>
      )}
    </button>
  );

  return (
    <div className="flex flex-col gap-2.5">
      {/* 显式要求时才保留外置顶栏状态条（旧行为可回退） */}
      {showTopBar && (
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-xs" style={{ color: 'var(--text-secondary)' }}>
            <span
              className="inline-block h-2 w-2 rounded-full"
              style={{ background: isDark ? 'var(--accent-secondary)' : 'var(--accent-primary)' }}
            />
            <span className="font-semibold">
              {isDark ? '光学暗室观察窗（高对比荧光视图）' : '清透浅色画布（自然明亮视图）'}
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {topRightExtra}
            {darkToggleButton}
          </div>
        </div>
      )}

      {/* 核心画布视口 */}
      <div
        ref={stageRef}
        className="relative flex items-center justify-center overflow-hidden border transition-colors duration-300"
        style={{
          minHeight,
          borderRadius: 'var(--radius-inner)',
          background: isDark ? 'var(--bg-stage-dark)' : 'var(--bg-stage-light)',
          borderColor: isDark ? 'rgba(148, 163, 184, 0.25)' : 'var(--border-subtle)',
          // 悬浮工具栏独占顶部 44px 带区，避免压住图像右上角
          padding: showRulers
            ? `${showTopBar ? 28 : 44}px 18px 36px 34px`
            : `${showTopBar ? 18 : 44}px 18px 36px 18px`,
        }}
      >
        {showRulers && (
          <>
            <div
              className="mono pointer-events-none absolute top-0 left-[34px] flex h-[22px] items-center justify-between border-b border-dashed px-1 text-[11px]"
              style={{
                // 右侧为悬浮工具栏留白，标尺刻度不被按钮遮挡
                right: showTopBar ? 18 : 18 + (toolbarWidth > 0 ? toolbarWidth + 12 : 0),
                color: isDark ? '#94A3B8' : 'var(--text-muted)',
                borderColor: isDark ? 'rgba(148, 163, 184, 0.22)' : 'rgba(148, 163, 184, 0.32)',
              }}
            >
              {xTicks.map((t, idx) => (
                <span key={idx}>{t}</span>
              ))}
            </div>
            <div
              className="mono pointer-events-none absolute top-[28px] bottom-[18px] left-0 flex w-[28px] flex-col items-center justify-between border-r border-dashed py-1 text-[11px]"
              style={{
                color: isDark ? '#94A3B8' : 'var(--text-muted)',
                borderColor: isDark ? 'rgba(148, 163, 184, 0.22)' : 'rgba(148, 163, 184, 0.32)',
              }}
            >
              {yTicks.map((t, idx) => (
                <span key={idx}>{t}</span>
              ))}
            </div>
          </>
        )}

        <div className="relative flex w-full items-center justify-center">{children}</div>

        {/* 悬浮于画布右上角的毛玻璃紧凑工具栏：模式切换 + 额外工具 */}
        {!showTopBar && (
          <div
            ref={toolbarRef}
            className="absolute top-2 right-3 z-10 flex flex-wrap items-center justify-end gap-1.5 rounded-full border px-1.5 py-1 shadow-sm backdrop-blur-md"
            style={{
              background: isDark ? 'rgba(15, 23, 42, 0.72)' : 'rgba(255, 255, 255, 0.82)',
              borderColor: isDark ? 'rgba(148, 163, 184, 0.28)' : 'rgba(148, 163, 184, 0.35)',
            }}
          >
            {topRightExtra}
            {darkToggleButton}
          </div>
        )}

        <ProbeHud stageRef={stageRef} isDark={isDark} probe={externalProbe}
          enableAutoCanvasProbe={enableAutoCanvasProbe} onCanvasProbe={onCanvasProbe} />
      </div>

      {(captionLeft || captionRight) && (
        <div
          className="flex flex-wrap items-center justify-between gap-2 text-xs"
          style={{ color: 'var(--text-muted)' }}
        >
          <div>{captionLeft}</div>
          <div className="mono font-medium" style={{ color: 'var(--accent-primary)' }}>
            {captionRight ?? `${width} × ${height}`}
          </div>
        </div>
      )}
    </div>
  );
};

type ProbeProps = Pick<CanvasViewportProps, 'probe' | 'enableAutoCanvasProbe' | 'onCanvasProbe'> & {
  stageRef: React.RefObject<HTMLDivElement | null>;
  isDark: boolean;
};

// 探针状态只更新 HUD，连续移动时每帧只读取最后一个位置。
function ProbeHud({ stageRef, isDark, probe, enableAutoCanvasProbe, onCanvasProbe }: ProbeProps) {
  const [autoProbe, setAutoProbe] = useState<PixelProbeInfo | null>(null);
  const enabled = enableAutoCanvasProbe && (probe === undefined || !!onCanvasProbe);

  useEffect(() => {
    const stage = stageRef.current;
    if (!enabled || !stage) {
      setAutoProbe(null);
      return;
    }
    let frame: number | null = null;
    let latest: MouseEvent | null = null;

    function readPixel() {
      frame = null;
      const event = latest;
      latest = null;
      const canvas = event?.target;
      if (!event || !(canvas instanceof HTMLCanvasElement) || !stage?.contains(canvas)) return;
      const rect = canvas.getBoundingClientRect();
      if (!rect.width || !rect.height || !canvas.width || !canvas.height) return;
      const x = Math.max(0, Math.min(canvas.width - 1, Math.floor((event.clientX - rect.left) * canvas.width / rect.width)));
      const y = Math.max(0, Math.min(canvas.height - 1, Math.floor((event.clientY - rect.top) * canvas.height / rect.height)));
      let data: Uint8ClampedArray;
      try {
        const ctx = canvas.getContext('2d', { willReadFrequently: true });
        if (!ctx) return;
        data = ctx.getImageData(x, y, 1, 1).data;
      } catch {
        // 跨域或不支持读取的画布跳过本帧。
        return;
      }
      const [r, g, b] = data;
      const info = { x, y, r, g, b, gray: Math.round(0.299 * r + 0.587 * g + 0.114 * b) };
      setAutoProbe(info);
      onCanvasProbe?.(info);
    }

    function cancel() {
      if (frame !== null) cancelAnimationFrame(frame);
      frame = null;
      latest = null;
    }
    function move(event: MouseEvent) {
      if (!(event.target instanceof HTMLCanvasElement)) return cancel();
      latest = event;
      frame ??= requestAnimationFrame(readPixel);
    }
    stage.addEventListener('mousemove', move);
    stage.addEventListener('mouseleave', cancel);
    return () => {
      cancel();
      stage.removeEventListener('mousemove', move);
      stage.removeEventListener('mouseleave', cancel);
    };
  }, [enabled, stageRef, onCanvasProbe]);

  const activeProbe = probe !== undefined ? probe : enabled ? autoProbe : null;
  if (!activeProbe) return null;
  return (
    <div
      className="mono pointer-events-none absolute right-3 bottom-2.5 flex items-center gap-2 rounded-full border px-3 py-1 text-[11px] shadow-md backdrop-blur-md"
      style={
        isDark
          ? {
              background: 'rgba(15, 23, 42, 0.84)',
              color: '#E2E8F0',
              borderColor: 'rgba(148, 163, 184, 0.28)',
            }
          : {
              background: 'rgba(255, 255, 255, 0.88)',
              color: '#0F172A',
              borderColor: 'rgba(148, 163, 184, 0.35)',
            }
      }
    >
      <span
        className="inline-block h-2.5 w-2.5 rounded-[3px] border border-black/20"
        style={{ background: `rgb(${activeProbe.r}, ${activeProbe.g}, ${activeProbe.b})` }}
      />
      <span>
        XY({activeProbe.x}, {activeProbe.y}) · RGB({activeProbe.r}, {activeProbe.g},{' '}
        {activeProbe.b}) · G:{activeProbe.gray}
        {activeProbe.extraLabel ? ` · ${activeProbe.extraLabel}` : ''}
      </span>
    </div>
  );
}
