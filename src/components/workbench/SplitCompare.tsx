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
  const [split, setSplit] = useState(initialSplit);
  const [dragging, setDragging] = useState(false);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const leftCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const rightCanvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    if (leftImageData && leftCanvasRef.current) {
      leftCanvasRef.current.width = leftImageData.width;
      leftCanvasRef.current.height = leftImageData.height;
      leftCanvasRef.current.getContext('2d')?.putImageData(leftImageData, 0, 0);
    }
  }, [leftImageData]);

  useEffect(() => {
    if (rightImageData && rightCanvasRef.current) {
      rightCanvasRef.current.width = rightImageData.width;
      rightCanvasRef.current.height = rightImageData.height;
      rightCanvasRef.current.getContext('2d')?.putImageData(rightImageData, 0, 0);
    }
  }, [rightImageData]);

  const updateFromClientX = (clientX: number) => {
    const el = containerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = Math.max(4, Math.min(96, ((clientX - rect.left) / rect.width) * 100));
    setSplit(pct);
  };

  return (
    <div
      ref={containerRef}
      onPointerDown={(e) => {
        setDragging(true);
        (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
        updateFromClientX(e.clientX);
      }}
      onPointerMove={(e) => {
        if (dragging) updateFromClientX(e.clientX);
      }}
      onPointerUp={() => setDragging(false)}
      className="relative w-full cursor-ew-resize overflow-hidden rounded-xl border select-none"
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
          <img src={rightUrl} alt={rightLabel} className="block h-auto w-full object-contain" />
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
          <img src={leftUrl} alt={leftLabel} className="block h-auto w-full object-contain" />
        ) : null}
      </div>

      {/* 卷帘分割线与手柄 */}
      <div
        className="pointer-events-none absolute inset-y-0 w-[2px] bg-white shadow-[0_0_10px_rgba(0,0,0,0.45)]"
        style={{ left: `${split}%` }}
      >
        <div
          className="absolute top-1/2 -left-4 grid h-8 w-8 -translate-y-1/2 place-items-center rounded-full border text-white shadow-md"
          style={{
            background: 'var(--btn-gradient)',
            borderColor: 'rgba(255,255,255,0.8)',
          }}
        >
          <MoveHorizontal className="h-4 w-4" />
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
