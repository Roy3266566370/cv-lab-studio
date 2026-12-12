import React, { useState, useEffect, useRef } from 'react';
import { MoveHorizontal } from 'lucide-react';

export interface SplitCompareProps {
  leftImageData?: ImageData | null;
  rightImageData?: ImageData | null;
  leftUrl?: string;
  rightUrl?: string;
  leftLabel?: string;
  rightLabel?: string;
  initialSplit?: number;
  maxWidth?: number;
}

const MIN_SPLIT = 4;
const MAX_SPLIT = 96;
const clampSplit = (value: number) => Math.max(MIN_SPLIT, Math.min(MAX_SPLIT, value));

export const SplitCompare: React.FC<SplitCompareProps> = ({
  leftImageData,
  rightImageData,
  leftUrl,
  rightUrl,
  leftLabel = '处理前 / 基准',
  rightLabel = '处理后 / 增强',
  initialSplit = 50,
  maxWidth = 560,
}) => {
  const [split, setSplit] = useState(() => clampSplit(initialSplit));
  const dragRef = useRef<{ pointerId: number; startX: number; startSplit: number } | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const leftCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const rightCanvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    if (leftImageData && leftCanvasRef.current) {
      leftCanvasRef.current.width = leftImageData.width;
      leftCanvasRef.current.height = leftImageData.height;
      leftCanvasRef.current.getContext('2d', { willReadFrequently: true })?.putImageData(leftImageData, 0, 0);
    }
  }, [leftImageData]);

  useEffect(() => {
    if (rightImageData && rightCanvasRef.current) {
      rightCanvasRef.current.width = rightImageData.width;
      rightCanvasRef.current.height = rightImageData.height;
      rightCanvasRef.current.getContext('2d', { willReadFrequently: true })?.putImageData(rightImageData, 0, 0);
    }
  }, [rightImageData]);

  const moveDrag = (event: React.PointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (drag?.pointerId !== event.pointerId) return;
    const width = containerRef.current?.getBoundingClientRect().width ?? 0;
    if (width > 0) {
      const delta = ((event.clientX - drag.startX) / width) * 100;
      setSplit(clampSplit(drag.startSplit + delta));
    }
  };

  const endDrag = (event: React.PointerEvent<HTMLDivElement>) => {
    if (dragRef.current?.pointerId === event.pointerId) dragRef.current = null;
  };

  const moveWithKey = (event: React.KeyboardEvent<HTMLDivElement>) => {
    switch (event.key) {
      case 'ArrowLeft':
      case 'ArrowDown':
        setSplit((value) => clampSplit(value - 1));
        break;
      case 'ArrowRight':
      case 'ArrowUp':
        setSplit((value) => clampSplit(value + 1));
        break;
      case 'Home':
        setSplit(MIN_SPLIT);
        break;
      case 'End':
        setSplit(MAX_SPLIT);
        break;
      default:
        return;
    }
    event.preventDefault();
  };

  return (
    <div
      ref={containerRef}
      className="relative w-full overflow-hidden rounded-xl border select-none"
      style={{
        maxWidth,
        borderColor: 'rgba(148, 163, 184, 0.35)',
      }}
    >
      {/* 底层：右侧图像 */}
      <div className="w-full">
        {rightImageData ? (
          <canvas ref={rightCanvasRef} className="block h-auto w-full" />
        ) : rightUrl ? (
          <img src={rightUrl} alt={rightLabel} draggable={false} className="block h-auto w-full object-contain" />
        ) : null}
      </div>

      {/* 顶层裁剪：左侧图像 */}
      <div
        className="pointer-events-none absolute inset-0 overflow-hidden"
        style={{ clipPath: `inset(0 ${100 - split}% 0 0)` }}
      >
        {leftImageData ? (
          <canvas ref={leftCanvasRef} className="block h-auto w-full" />
        ) : leftUrl ? (
          <img src={leftUrl} alt={leftLabel} draggable={false} className="block h-auto w-full object-contain" />
        ) : null}
      </div>

      {/* 卷帘分割线与手柄 */}
      <div
        className="pointer-events-none absolute inset-y-0 w-[2px] bg-white shadow-[0_0_10px_rgba(0,0,0,0.45)]"
        style={{ left: `${split}%` }}
      >
        <div
          role="slider"
          tabIndex={0}
          aria-label="图像对比滑块"
          aria-valuemin={MIN_SPLIT}
          aria-valuemax={MAX_SPLIT}
          aria-valuenow={Math.round(split)}
          aria-valuetext={`${Math.round(split)}%`}
          onPointerDown={(event) => {
            if (event.button !== 0 || dragRef.current) return;
            event.currentTarget.focus({ preventScroll: true });
            event.currentTarget.setPointerCapture(event.pointerId);
            dragRef.current = { pointerId: event.pointerId, startX: event.clientX, startSplit: split };
          }}
          onPointerMove={moveDrag}
          onPointerUp={endDrag}
          onPointerCancel={endDrag}
          onLostPointerCapture={endDrag}
          onKeyDown={moveWithKey}
          className="pointer-events-auto absolute top-1/2 -left-4 grid h-8 w-8 -translate-y-1/2 cursor-ew-resize touch-none place-items-center rounded-full border text-white shadow-md focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-white active:cursor-grabbing"
          style={{
            background: 'var(--btn-gradient)',
            borderColor: 'rgba(255,255,255,0.8)',
          }}
        >
          <MoveHorizontal className="h-4 w-4" aria-hidden="true" />
        </div>
      </div>

      {/* 左右标签 */}
      <span className="mono pointer-events-none absolute top-2.5 left-2.5 rounded-full bg-slate-900/75 px-2.5 py-0.5 text-[11px] font-semibold text-white backdrop-blur-sm">
        {leftLabel}
      </span>
      <span className="mono pointer-events-none absolute top-2.5 right-2.5 rounded-full bg-indigo-600/85 px-2.5 py-0.5 text-[11px] font-semibold text-white backdrop-blur-sm">
        {rightLabel}
      </span>
    </div>
  );
};
