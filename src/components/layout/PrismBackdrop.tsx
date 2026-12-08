import React, { useEffect, useRef } from 'react';

export const PrismBackdrop: React.FC<{ dimmed?: boolean }> = ({ dimmed = false }) => {
  return <div className={`prism-aura ${dimmed ? 'dimmed' : ''}`} aria-hidden="true" />;
};

interface HeroConstellationCanvasProps {
  onHudUpdate?: (cursorPos: string, activeLinks: number) => void;
}

/**
 * 方案 B「镜头镀膜」首页 Hero 交互式特征点微星座与鼠标匹配连线画布
 */
export const HeroConstellationCanvas: React.FC<HeroConstellationCanvasProps> = ({
  onHudUpdate,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const onHudRef = useRef(onHudUpdate);
  onHudRef.current = onHudUpdate;

  useEffect(() => {
    const canvas = canvasRef.current;
    const parent = canvas?.parentElement;
    if (!canvas || !parent) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    interface Pt {
      x: number;
      y: number;
      vx: number;
      vy: number;
      r: number;
    }

    let pts: Pt[] = [];
    let width = 800;
    let height = 260;
    const mouse = { x: -999, y: -999, inside: false };
    let rafId = 0;

    const resize = () => {
      const rect = parent.getBoundingClientRect();
      width = Math.max(300, rect.width);
      height = Math.max(180, rect.height);
      const dpr = window.devicePixelRatio || 1;
      canvas.width = width * dpr;
      canvas.height = height * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const count = Math.max(26, Math.floor(width / 34));
      pts = Array.from({ length: count }, () => ({
        x: Math.random() * width,
        y: Math.random() * height,
        vx: (Math.random() - 0.5) * 0.28,
        vy: (Math.random() - 0.5) * 0.28,
        r: 1.8 + Math.random() * 1.8,
      }));
    };

    const onMouseMove = (e: MouseEvent) => {
      const rect = parent.getBoundingClientRect();
      mouse.x = e.clientX - rect.left;
      mouse.y = e.clientY - rect.top;
      mouse.inside = true;
    };

    const onMouseLeave = () => {
      mouse.inside = false;
    };

    resize();
    window.addEventListener('resize', resize);
    parent.addEventListener('mousemove', onMouseMove);
    parent.addEventListener('mouseleave', onMouseLeave);

    let frame = 0;
    const render = () => {
      ctx.clearRect(0, 0, width, height);
      let activeLinks = 0;

      for (const p of pts) {
        p.x += p.vx;
        p.y += p.vy;
        if (p.x < 0 || p.x > width) p.vx *= -1;
        if (p.y < 0 || p.y > height) p.vy *= -1;

        ctx.beginPath();
        ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(99, 102, 241, 0.34)';
        ctx.fill();

        if (mouse.inside) {
          const dist = Math.hypot(p.x - mouse.x, p.y - mouse.y);
          if (dist < 138) {
            activeLinks++;
            ctx.beginPath();
            ctx.moveTo(mouse.x, mouse.y);
            ctx.lineTo(p.x, p.y);
            ctx.strokeStyle = 'rgba(6, 182, 212, 0.36)';
            ctx.lineWidth = 1;
            ctx.stroke();

            ctx.beginPath();
            ctx.arc(p.x, p.y, p.r + 3.5, 0, Math.PI * 2);
            ctx.strokeStyle = 'rgba(6, 182, 212, 0.36)';
            ctx.stroke();
          }
        }
      }

      if (mouse.inside) {
        const mx = mouse.x;
        const my = mouse.y;
        ctx.strokeStyle = '#4F46E5';
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        ctx.moveTo(mx - 10, my);
        ctx.lineTo(mx - 4, my);
        ctx.moveTo(mx + 4, my);
        ctx.lineTo(mx + 10, my);
        ctx.moveTo(mx, my - 10);
        ctx.lineTo(mx, my - 4);
        ctx.moveTo(mx, my + 4);
        ctx.lineTo(mx, my + 10);
        ctx.stroke();
      }

      frame++;
      if (frame % 4 === 0 && onHudRef.current && mouse.inside) {
        const posStr = `${String(Math.max(0, Math.round(mouse.x))).padStart(3, '0')}, ${String(
          Math.max(0, Math.round(mouse.y)),
        ).padStart(3, '0')}`;
        onHudRef.current(posStr, activeLinks);
      }

      rafId = requestAnimationFrame(render);
    };

    rafId = requestAnimationFrame(render);

    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener('resize', resize);
      parent.removeEventListener('mousemove', onMouseMove);
      parent.removeEventListener('mouseleave', onMouseLeave);
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      className="pointer-events-none absolute inset-0 h-full w-full opacity-90"
      aria-hidden="true"
    />
  );
};
