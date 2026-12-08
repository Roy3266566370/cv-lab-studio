import React, { useEffect, useRef } from 'react';

export interface LoupeCellOverlay {
  text?: string;
  borderColor?: string;
  highlight?: boolean;
}

export interface PixelLoupeProps {
  imageData: ImageData;
  centerX: number;
  centerY: number;
  /** 展示的邻域尺寸，默认 5×5 */
  gridSize?: 5 | 7;
  /** 每个像素格的自定义叠加（文字/边框/高亮） */
  cellOverlay?: (dx: number, dy: number, x: number, y: number) => LoupeCellOverlay | null;
  /** 梯度法向方向（弧度），用于在中心绘制方向箭头 */
  vectorAngleRad?: number;
  /** 放大镜画布边长，默认 168 */
  size?: number;
  className?: string;
}

/** 依据像素亮度选择黑/白文字保证可读性 */
function contrastText(r: number, g: number, b: number): string {
  const lum = 0.299 * r + 0.587 * g + 0.114 * b;
  return lum > 150 ? '#111827' : '#F8FAFC';
}

export const PixelLoupe: React.FC<PixelLoupeProps> = ({
  imageData,
  centerX,
  centerY,
  gridSize = 5,
  cellOverlay,
  vectorAngleRad,
  size = 168,
  className,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const dpr = typeof window !== 'undefined' ? Math.min(2, window.devicePixelRatio || 1) : 1;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !imageData) return;
    canvas.width = size * dpr;
    canvas.height = size * dpr;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, size, size);

    const cell = size / gridSize;
    const half = Math.floor(gridSize / 2);

    // 逐格绘制放大像素块
    for (let dy = 0; dy < gridSize; dy++) {
      for (let dx = 0; dx < gridSize; dx++) {
        const sx = centerX + dx - half;
        const sy = centerY + dy - half;
        const inBounds = sx >= 0 && sy >= 0 && sx < imageData.width && sy < imageData.height;
        const px = inBounds ? (sy * imageData.width + sx) * 4 : -1;
        const r = inBounds ? imageData.data[px] : 120;
        const g = inBounds ? imageData.data[px + 1] : 124;
        const b = inBounds ? imageData.data[px + 2] : 130;
        const x = dx * cell;
        const y = dy * cell;

        ctx.fillStyle = inBounds ? `rgb(${r}, ${g}, ${b})` : 'rgba(148, 163, 184, 0.25)';
        ctx.fillRect(x, y, cell, cell);

        const overlay = cellOverlay?.(dx, dy, sx, sy) ?? null;
        if (overlay?.highlight) {
          ctx.fillStyle = 'rgba(79, 70, 229, 0.22)';
          ctx.fillRect(x, y, cell, cell);
        }

        // 边界格：虚线描边提示虚拟/越界像素
        ctx.strokeStyle = overlay?.borderColor ?? (inBounds ? 'rgba(15,23,42,0.12)' : 'rgba(217,119,6,0.8)');
        ctx.lineWidth = overlay?.borderColor ? 2 : 1;
        if (!inBounds && !overlay?.borderColor) ctx.setLineDash([3, 2]);
        ctx.strokeRect(x + 0.5, y + 0.5, cell - 1, cell - 1);
        ctx.setLineDash([]);

        // 像素数值文字
        const label = overlay?.text ?? (inBounds ? String(Math.round((r + g + b) / 3)) : '·');
        ctx.fillStyle = inBounds ? contrastText(r, g, b) : '#B45309';
        ctx.font = `${Math.max(9, Math.round(cell * 0.34))}px var(--font-mono, monospace)`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(label, x + cell / 2, y + cell / 2);
      }
    }

    // 中心高亮框
    const c = half * cell;
    ctx.strokeStyle = '#4F46E5';
    ctx.lineWidth = 2;
    ctx.strokeRect(c + 1, c + 1, cell - 2, cell - 2);

    // 梯度法向方向箭头
    if (typeof vectorAngleRad === 'number') {
      const cx = c + cell / 2;
      const cy = c + cell / 2;
      const len = cell * (gridSize / 2);
      const ax = cx + Math.cos(vectorAngleRad) * len;
      const ay = cy + Math.sin(vectorAngleRad) * len;
      ctx.strokeStyle = '#059669';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(ax, ay);
      ctx.stroke();
      // 箭头头部
      ctx.fillStyle = '#059669';
      ctx.beginPath();
      ctx.arc(ax, ay, 2.6, 0, Math.PI * 2);
      ctx.fill();
    }
  }, [imageData, centerX, centerY, gridSize, cellOverlay, vectorAngleRad, size, dpr]);

  return (
    <div
      className={`overflow-hidden rounded-lg border shadow-lg ${className ?? ''}`}
      style={{ borderColor: 'var(--border-subtle)', background: 'var(--bg-surface-solid)' }}
    >
      <div
        className="mono flex items-center justify-between px-1.5 py-1 text-[10px] font-semibold"
        style={{ color: 'var(--text-secondary)', borderBottom: '1px solid var(--border-subtle)' }}
      >
        <span>{gridSize}×{gridSize} 像素放大镜</span>
        <span style={{ color: 'var(--accent-primary)' }}>({centerX},{centerY})</span>
      </div>
      <canvas ref={canvasRef} style={{ width: size, height: size, display: 'block' }} />
    </div>
  );
};

export default PixelLoupe;
