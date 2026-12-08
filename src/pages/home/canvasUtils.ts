/**
 * 首页实时画布公共工具：尺寸自适应、可见性节流、圆角矩形与程序化人体骨架
 */

export interface CanvasHandle {
  ctx: CanvasRenderingContext2D;
  state: { w: number; h: number };
  resize: () => boolean;
}

export function setupCanvas(canvas: HTMLCanvasElement): CanvasHandle {
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('2D canvas context unavailable');
  }
  const state = { w: 0, h: 0 };
  const resize = () => {
    const r = canvas.getBoundingClientRect();
    if (r.width < 10 || r.height < 10) return false;
    const dpr = window.devicePixelRatio || 1;
    state.w = r.width;
    state.h = r.height;
    canvas.width = Math.round(r.width * dpr);
    canvas.height = Math.round(r.height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return true;
  };
  return { ctx, state, resize };
}

/** 启动 rAF 循环：元素离开视口或页面隐藏时自动暂停绘制 */
export function startLoop(target: Element | null, draw: (now: number) => void): () => void {
  let visible = true;
  let observer: IntersectionObserver | null = null;
  if ('IntersectionObserver' in window && target) {
    observer = new IntersectionObserver(
      (entries) => {
        visible = entries[0].isIntersecting;
      },
      { threshold: 0.01 },
    );
    observer.observe(target);
  }
  let rafId = 0;
  const frame = (now: number) => {
    if (visible && !document.hidden) draw(now);
    rafId = requestAnimationFrame(frame);
  };
  rafId = requestAnimationFrame(frame);
  return () => {
    cancelAnimationFrame(rafId);
    observer?.disconnect();
  };
}

export function roundRectPath(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
): void {
  const rr = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rr, y);
  ctx.arcTo(x + w, y, x + w, y + h, rr);
  ctx.arcTo(x + w, y + h, x, y + h, rr);
  ctx.arcTo(x, y + h, x, y, rr);
  ctx.arcTo(x, y, x + w, y, rr);
  ctx.closePath();
}

export interface Box {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

/** 程序化行走骨架，返回包围盒用于叠加检测框 */
export function drawSkeleton(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  s: number,
  t: number,
  color: string,
): Box {
  const bob = Math.sin(t * 2.2) * 2.5 * s;
  const swing = Math.sin(t * 3.1);
  const P = {
    head: [cx, cy - 44 * s + bob],
    neck: [cx, cy - 32 * s + bob],
    lSh: [cx - 11 * s, cy - 29 * s + bob],
    rSh: [cx + 11 * s, cy - 29 * s + bob],
    lEl: [cx - 17 * s, cy - 16 * s + bob + swing * 3 * s],
    rEl: [cx + 17 * s, cy - 16 * s + bob - swing * 3 * s],
    lWr: [cx - 13 * s, cy - 3 * s + bob + swing * 6 * s],
    rWr: [cx + 13 * s, cy - 3 * s + bob - swing * 6 * s],
    hip: [cx, cy - 5 * s + bob],
    lKn: [cx - 7 * s + swing * 6 * s, cy + 15 * s],
    rKn: [cx + 7 * s - swing * 6 * s, cy + 15 * s],
    lAn: [cx - 7 * s + swing * 9 * s, cy + 33 * s],
    rAn: [cx + 7 * s - swing * 9 * s, cy + 33 * s],
  };
  const bones = [
    [P.head, P.neck],
    [P.lSh, P.rSh],
    [P.neck, P.hip],
    [P.lSh, P.lEl],
    [P.lEl, P.lWr],
    [P.rSh, P.rEl],
    [P.rEl, P.rWr],
    [P.hip, P.lKn],
    [P.lKn, P.lAn],
    [P.hip, P.rKn],
    [P.rKn, P.rAn],
  ];

  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = Math.max(1.6, 2.4 * s);
  ctx.lineCap = 'round';
  ctx.shadowColor = color;
  ctx.shadowBlur = 6;
  bones.forEach(([a, b]) => {
    ctx.beginPath();
    ctx.moveTo(a[0], a[1]);
    ctx.lineTo(b[0], b[1]);
    ctx.stroke();
  });
  ctx.shadowBlur = 0;
  Object.values(P).forEach((p) => {
    ctx.beginPath();
    ctx.arc(p[0], p[1], Math.max(1.8, 3 * s), 0, Math.PI * 2);
    ctx.fillStyle = '#F59E0B';
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.strokeStyle = '#FFFFFF';
    ctx.stroke();
  });
  ctx.restore();

  const pts = Object.values(P);
  return {
    x1: Math.min(...pts.map((p) => p[0])) - 8 * s,
    y1: Math.min(...pts.map((p) => p[1])) - 10 * s,
    x2: Math.max(...pts.map((p) => p[0])) + 8 * s,
    y2: Math.max(...pts.map((p) => p[1])) + 8 * s,
  };
}
