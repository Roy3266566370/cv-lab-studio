import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Columns2, Layers, Square, Crosshair } from 'lucide-react';

export type StageViewMode = 'single' | 'side-by-side' | 'overlay';

export interface CompareStageProps {
  beforeImageData?: ImageData | null;
  afterImageData?: ImageData | null;
  beforeLabel?: string;
  afterLabel?: string;
  mode: StageViewMode;
  onModeChange: (mode: StageViewMode) => void;
  /** 单图模式下渲染原有自定义画布（保留点击选点、矢量叠加等全部交互） */
  singleSlot: React.ReactNode;
  /** 原图叠层透明度（0~1） */
  overlayAlpha?: number;
  onOverlayAlphaChange?: (alpha: number) => void;
}

interface ProbeState {
  x: number;
  y: number;
  before: [number, number, number];
  after: [number, number, number];
}

const MODE_ICON: Record<StageViewMode, React.ReactNode> = {
  single: <Square className="h-3.5 w-3.5" />,
  'side-by-side': <Columns2 className="h-3.5 w-3.5" />,
  overlay: <Layers className="h-3.5 w-3.5" />,
};

const MODE_LABEL: Record<StageViewMode, string> = {
  single: '单图',
  'side-by-side': '左右对比',
  overlay: '叠加对比',
};

/** 将 ImageData 绘制到画布 */
function drawImageData(canvas: HTMLCanvasElement | null, img: ImageData | null | undefined) {
  if (!canvas || !img) return;
  canvas.width = img.width;
  canvas.height = img.height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.putImageData(img, 0, 0);
}

export const CompareStage: React.FC<CompareStageProps> = ({
  beforeImageData,
  afterImageData,
  beforeLabel = '上一步 / 原图',
  afterLabel = '当前结果',
  mode,
  onModeChange,
  singleSlot,
  overlayAlpha = 0.5,
  onOverlayAlphaChange,
}) => {
  const beforeRef = useRef<HTMLCanvasElement | null>(null);
  const afterRef = useRef<HTMLCanvasElement | null>(null);
  const overlayRef = useRef<HTMLCanvasElement | null>(null);
  const overlayTopRef = useRef<HTMLCanvasElement | null>(null);
  const [probe, setProbe] = useState<ProbeState | null>(null);

  const canCompare = Boolean(beforeImageData && afterImageData);

  useEffect(() => {
    if (mode === 'side-by-side') {
      drawImageData(beforeRef.current, beforeImageData);
      drawImageData(afterRef.current, afterImageData);
    } else if (mode === 'overlay') {
      drawImageData(overlayRef.current, beforeImageData);
    }
  }, [mode, beforeImageData, afterImageData]);

  // 叠加模式顶层画布：独立 ref + effect，避免拖动透明度时每帧整图重绘
  useEffect(() => {
    if (mode !== 'overlay') return;
    drawImageData(overlayTopRef.current, afterImageData);
  }, [mode, afterImageData]);

  const samplePixel = useCallback(
    (img: ImageData | null | undefined, x: number, y: number): [number, number, number] => {
      if (!img) return [0, 0, 0];
      const cx = Math.max(0, Math.min(img.width - 1, x));
      const cy = Math.max(0, Math.min(img.height - 1, y));
      const i = (cy * img.width + cx) * 4;
      return [img.data[i], img.data[i + 1], img.data[i + 2]];
    },
    [],
  );

  const handleMouseMove = useCallback(
    (e: React.MouseEvent<HTMLCanvasElement>, _stage: 'before' | 'after') => {
      const canvas = e.currentTarget;
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      // 向下取整并夹紧到画布边界，避免出现越界 1px 的坐标
      const x = Math.max(0, Math.min(canvas.width - 1, Math.floor(((e.clientX - rect.left) / rect.width) * canvas.width)));
      const y = Math.max(0, Math.min(canvas.height - 1, Math.floor(((e.clientY - rect.top) / rect.height) * canvas.height)));
      setProbe({
        x,
        y,
        before: samplePixel(beforeImageData, x, y),
        after: samplePixel(afterImageData, x, y),
      });
    },
    [beforeImageData, afterImageData, samplePixel],
  );

  const gray = (c: [number, number, number]) => Math.round(0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]);

  const modeBar = (
    <div
      className="flex flex-wrap items-center justify-between gap-2 rounded-full border px-1.5 py-1"
      style={{ background: 'var(--bg-surface-alt)', borderColor: 'var(--border-subtle)' }}
    >
      <div className="flex items-center gap-0.5">
        {(Object.keys(MODE_LABEL) as StageViewMode[]).map((m) => {
          const on = m === mode;
          const disabled = m !== 'single' && !canCompare;
          return (
            <button
              key={m}
              type="button"
              disabled={disabled}
              onClick={() => onModeChange(m)}
              title={disabled ? '需要前后两帧图像数据' : `切换为${MODE_LABEL[m]}`}
              className="flex cursor-pointer items-center gap-1 rounded-full px-2.5 py-1 text-[11px] font-semibold transition-all disabled:cursor-not-allowed disabled:opacity-40"
              style={
                on
                  ? {
                      background: 'var(--bg-surface-solid)',
                      color: 'var(--accent-primary)',
                      boxShadow: '0 2px 8px rgba(15, 23, 42, 0.08)',
                    }
                  : { color: 'var(--text-secondary)' }
              }
            >
              {MODE_ICON[m]}
              {MODE_LABEL[m]}
            </button>
          );
        })}
      </div>
      {mode === 'overlay' && onOverlayAlphaChange && (
        <div className="mono flex items-center gap-1.5 pr-1 text-[11px]" style={{ color: 'var(--text-muted)' }}>
          叠层
          <input
            type="range"
            min={0}
            max={100}
            value={Math.round(overlayAlpha * 100)}
            onChange={(e) => onOverlayAlphaChange(Number(e.target.value) / 100)}
            style={{ width: 72 }}
            aria-label="叠层透明度"
          />
          {Math.round(overlayAlpha * 100)}%
        </div>
      )}
    </div>
  );

  if (mode === 'single' || !canCompare) {
    return (
      <div className="space-y-2">
        {canCompare && modeBar}
        {singleSlot}
      </div>
    );
  }

  return (
    <div className="space-y-2">
      {modeBar}

      {mode === 'side-by-side' ? (
        <div className="relative">
          <div className="grid grid-cols-2 gap-2">
            {(
              [
                ['before', beforeRef, beforeImageData, beforeLabel],
                ['after', afterRef, afterImageData, afterLabel],
              ] as const
            ).map(([stage, ref, img, label]) => (
              <div
                key={stage}
                className="relative overflow-hidden rounded-lg border"
                style={{ borderColor: 'var(--border-subtle)', background: 'var(--bg-stage-light)' }}
              >
                <div
                  className="mono absolute top-1 left-1 z-10 rounded px-1.5 py-0.5 text-[10px] font-bold shadow-sm"
                  style={{
                    background: stage === 'before' ? 'rgba(15, 23, 42, 0.66)' : 'var(--accent-primary)',
                    color: '#fff',
                  }}
                >
                  {label}
                </div>
                {/* 画布与准星共用 w-fit 容器：竖图居中留白时准星仍与画布像素对齐 */}
                <div className="relative mx-auto w-fit">
                  <canvas
                    ref={ref}
                    onMouseMove={(e) => handleMouseMove(e, stage)}
                    onMouseLeave={() => setProbe(null)}
                    className="block h-auto max-h-[320px] w-auto max-w-full cursor-crosshair"
                    style={img ? { aspectRatio: `${img.width} / ${img.height}` } : undefined}
                  />
                  {/* 同步十字准星：在两侧画布同一 (x,y) 绘制 */}
                  {probe && img && (
                    <CrosshairOverlay x={probe.x} y={probe.y} width={img.width} height={img.height} />
                  )}
                </div>
              </div>
            ))}
          </div>

          {/* 差值对比徽章 */}
          {probe && (
            <div
              className="mono mt-2 flex flex-wrap items-center gap-2 rounded-md border px-2.5 py-1.5 text-[11px]"
              style={{ background: 'var(--bg-surface-alt)', borderColor: 'var(--border-subtle)' }}
            >
              <Crosshair className="h-3.5 w-3.5" style={{ color: 'var(--accent-secondary)' }} />
              <span style={{ color: 'var(--text-muted)' }}>XY({probe.x}, {probe.y})</span>
              <span style={{ color: 'var(--text-secondary)' }}>
                前: RGB({probe.before.join(', ')}) G{gray(probe.before)}
              </span>
              <span style={{ color: 'var(--accent-primary)' }}>
                → 后: RGB({probe.after.join(', ')}) G{gray(probe.after)}
              </span>
              <span
                className="rounded px-1.5 py-0.5 font-bold"
                style={{
                  background:
                    gray(probe.after) - gray(probe.before) === 0
                      ? 'rgba(148, 163, 184, 0.18)'
                      : gray(probe.after) - gray(probe.before) > 0
                        ? 'rgba(5, 150, 105, 0.14)'
                        : 'rgba(225, 29, 72, 0.14)',
                  color:
                    gray(probe.after) - gray(probe.before) === 0
                      ? 'var(--text-muted)'
                      : gray(probe.after) - gray(probe.before) > 0
                        ? 'var(--sem-inlier)'
                        : 'var(--sem-outlier)',
                }}
              >
                Δ {gray(probe.after) - gray(probe.before) > 0 ? '+' : ''}
                {gray(probe.after) - gray(probe.before)}
              </span>
            </div>
          )}
        </div>
      ) : (
        /* 叠加模式：底层原图 + 顶层当前结果按透明度叠加 */
        <div
          className="relative overflow-hidden rounded-lg border"
          style={{ borderColor: 'var(--border-subtle)', background: 'var(--bg-stage-light)' }}
        >
          {/* 两层画布用同一网格单元叠放，尺寸由图像固有比例决定，避免拉伸错位 */}
          <div className="relative mx-auto grid w-fit">
            <canvas
              ref={overlayRef}
              className="col-start-1 row-start-1 block h-auto max-h-[360px] w-auto max-w-full"
            />
            <canvas
              ref={overlayTopRef}
              className="col-start-1 row-start-1 block h-auto max-h-[360px] w-auto max-w-full"
              style={{ opacity: overlayAlpha }}
            />
          </div>
          <div
            className="mono absolute top-1 left-1 z-10 rounded px-1.5 py-0.5 text-[10px] font-bold shadow-sm"
            style={{ background: 'rgba(15, 23, 42, 0.66)', color: '#fff' }}
          >
            {afterLabel} · α={Math.round(overlayAlpha * 100)}%
          </div>
        </div>
      )}
    </div>
  );
};

/** 在画布上叠加同步十字准星（按图像坐标比例定位） */
const CrosshairOverlay: React.FC<{ x: number; y: number; width: number; height: number }> = ({
  x,
  y,
  width,
  height,
}) => {
  const leftPct = useMemo(() => `${(x / Math.max(1, width)) * 100}%`, [x, width]);
  const topPct = useMemo(() => `${(y / Math.max(1, height)) * 100}%`, [y, height]);
  return (
    <>
      <div
        className="pointer-events-none absolute h-full w-px"
        style={{ left: leftPct, top: 0, background: 'rgba(6, 182, 212, 0.55)' }}
      />
      <div
        className="pointer-events-none absolute w-full"
        style={{ top: topPct, left: 0, height: 1, background: 'rgba(6, 182, 212, 0.55)' }}
      />
    </>
  );
};

export default CompareStage;
