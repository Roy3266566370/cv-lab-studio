import React, { useEffect, useRef } from 'react';
import { Link } from 'react-router-dom';
import { chapterPath } from '../../core/registry';
import { drawSkeleton, roundRectPath, setupCanvas, startLoop } from './canvasUtils';
import { useReveal } from './useReveal';

const KEYPOINTS = Array.from({ length: 12 }, (_, i) => ({
  x: 0.12 + ((i * 37) % 30) / 100,
  y: 0.16 + ((i * 53) % 62) / 100,
  r: 4 + (i % 3) * 2.4,
  ang: (i * 1.1) % (Math.PI * 2),
  inlier: i < 9,
}));

/** LAYER 01：滑动卷积核在像素格阵上提取边缘响应 */
function drawConvolution(ctx: CanvasRenderingContext2D, w: number, h: number, t: number): void {
  ctx.clearRect(0, 0, w, h);
  const cols = 12;
  const rows = 9;
  const pad = 14;
  const cw = (w - pad * 2) / cols;
  const ch = (h - pad * 2) / rows;
  const step = Math.floor(t * 2.4) % ((cols - 2) * (rows - 2));
  const kx = step % (cols - 2);
  const ky = Math.floor(step / (cols - 2));

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const wave = 0.5 + 0.5 * Math.sin(c * 0.6 + r * 0.45 + t * 1.5);
      const inK = c >= kx && c < kx + 3 && r >= ky && r < ky + 3;
      ctx.fillStyle = inK
        ? `rgba(6, 182, 212, ${(0.34 + wave * 0.5).toFixed(3)})`
        : `rgba(79, 70, 229, ${(0.07 + wave * 0.2).toFixed(3)})`;
      ctx.fillRect(pad + c * cw + 1.5, pad + r * ch + 1.5, cw - 3, ch - 3);
    }
  }

  const bx = pad + kx * cw;
  const by = pad + ky * ch;
  ctx.save();
  ctx.strokeStyle = '#0891B2';
  ctx.lineWidth = 2;
  ctx.shadowColor = 'rgba(6, 182, 212, 0.6)';
  ctx.shadowBlur = 10;
  ctx.strokeRect(bx, by, cw * 3, ch * 3);
  ctx.restore();

  const ly = Math.max(4, by - 18);
  ctx.fillStyle = 'rgba(255, 255, 255, 0.94)';
  ctx.fillRect(bx, ly, 68, 15);
  ctx.strokeStyle = 'rgba(8, 145, 178, 0.4)';
  ctx.lineWidth = 1;
  ctx.strokeRect(bx, ly, 68, 15);
  ctx.fillStyle = '#0E7490';
  ctx.font = '700 9.5px monospace';
  ctx.fillText('SOBEL 3×3', bx + 4, ly + 11);
}

/** LAYER 02：关键点匹配与内点 / 外点区分 */
function drawMatching(ctx: CanvasRenderingContext2D, w: number, h: number, t: number): void {
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.5)';
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(w / 2, 12);
  ctx.lineTo(w / 2, h - 12);
  ctx.stroke();
  ctx.setLineDash([]);

  KEYPOINTS.forEach((p, i) => {
    const dx = Math.sin(t + i) * 3;
    const dy = Math.cos(t * 0.8 + i) * 3;
    const x1 = p.x * w + dx;
    const y1 = p.y * h + dy;
    const x2 = (p.inlier ? p.x + 0.46 : 0.82 - p.x * 0.3) * w + dx;
    const y2 = (p.inlier ? p.y + 0.04 : 0.85 - p.y * 0.7) * h + dy;

    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.strokeStyle = p.inlier ? 'rgba(5, 150, 105, 0.6)' : 'rgba(225, 29, 72, 0.42)';
    ctx.lineWidth = p.inlier ? 1.4 : 1;
    ctx.stroke();

    [
      [x1, y1],
      [x2, y2],
    ].forEach(([px, py]) => {
      ctx.beginPath();
      ctx.arc(px, py, p.r, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(255, 255, 255, 0.9)';
      ctx.fill();
      ctx.strokeStyle = p.inlier ? '#059669' : '#E11D48';
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(px, py);
      ctx.lineTo(px + Math.cos(p.ang + t * 0.5) * p.r, py + Math.sin(p.ang + t * 0.5) * p.r);
      ctx.stroke();
    });
  });
}

/** LAYER 03：语义掩码 + 检测框 + 扫描线 */
function drawDetection(ctx: CanvasRenderingContext2D, w: number, h: number, t: number): void {
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = 'rgba(124, 58, 237, 0.16)';
  roundRectPath(ctx, w * 0.12, h * 0.24, w * 0.34, h * 0.6, 18);
  ctx.fill();
  ctx.strokeStyle = '#7C3AED';
  ctx.lineWidth = 1.5;
  ctx.stroke();

  ctx.fillStyle = 'rgba(6, 182, 212, 0.14)';
  roundRectPath(ctx, w * 0.52, h * 0.34, w * 0.36, h * 0.46, 14);
  ctx.fill();
  ctx.strokeStyle = '#0891B2';
  ctx.stroke();

  const pulse = Math.sin(t * 2.4) * 2.5;
  const boxes = [
    { x: w * 0.1 - pulse * 0.5, y: h * 0.2, bw: w * 0.38 + pulse, bh: h * 0.66, c: '#D97706', tag: 'person 0.96' },
    { x: w * 0.5, y: h * 0.3 - pulse * 0.4, bw: w * 0.4, bh: h * 0.52 + pulse, c: '#059669', tag: 'vehicle 0.92' },
  ];
  boxes.forEach((b) => {
    ctx.strokeStyle = b.c;
    ctx.lineWidth = 2;
    ctx.strokeRect(b.x, b.y, b.bw, b.bh);
    ctx.fillStyle = b.c;
    ctx.fillRect(b.x, b.y - 16, 80, 16);
    ctx.fillStyle = '#FFFFFF';
    ctx.font = '700 9.5px monospace';
    ctx.fillText(b.tag, b.x + 5, b.y - 5);
  });

  const sy = 14 + ((t * 48) % (h - 28));
  const grad = ctx.createLinearGradient(0, sy - 16, 0, sy + 2);
  grad.addColorStop(0, 'rgba(6, 182, 212, 0)');
  grad.addColorStop(1, 'rgba(6, 182, 212, 0.24)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, sy - 16, w, 18);
  ctx.fillStyle = '#06B6D4';
  ctx.fillRect(0, sy, w, 1.5);
}

/** LAYER 04：光流矢量场 + 卡尔曼平滑骨骼 */
function drawPose(ctx: CanvasRenderingContext2D, w: number, h: number, t: number): void {
  ctx.clearRect(0, 0, w, h);
  for (let r = 1; r <= 5; r++) {
    for (let c = 1; c <= 6; c++) {
      const x = (c / 7) * w;
      const y = (r / 6) * h;
      const ang = Math.sin(c * 0.7 + t) * 0.6 - 0.3;
      const len = 10 + Math.sin(r + t * 2) * 4;
      ctx.strokeStyle = 'rgba(6, 182, 212, 0.5)';
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(x + Math.cos(ang) * len, y + Math.sin(ang) * len);
      ctx.stroke();
    }
  }

  const box = drawSkeleton(ctx, w * 0.52, h * 0.5, h / 210, t, '#059669');

  ctx.strokeStyle = 'rgba(79, 70, 229, 0.65)';
  ctx.lineWidth = 1.5;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.arc(w * 0.52 + 16, h * 0.5 - 26, 30, -0.7, 0.8);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.strokeStyle = 'rgba(5, 150, 105, 0.5)';
  ctx.lineWidth = 1.2;
  ctx.strokeRect(box.x1, box.y1, box.x2 - box.x1, box.y2 - box.y1);
}

const LAYERS = [
  {
    num: 'LAYER 01',
    color: '#0891B2',
    formula: 'G = Σ K(i,j)·I(x+i,y+j)',
    title: '像素矩阵与空间卷积',
    desc: '滑动卷积核在像素格阵上实时提取梯度与边缘响应，构建底层视觉基元。',
    draw: drawConvolution,
  },
  {
    num: 'LAYER 02',
    color: '#4F46E5',
    formula: 'p′ ~ H·p · ‖p′−Hp‖ < ε',
    title: '局部特征与几何配准',
    desc: '尺度不变关键点匹配与翠绿内点筛选，剔除误配后求解单应性变换。',
    draw: drawMatching,
  },
  {
    num: 'LAYER 03',
    color: '#7C3AED',
    formula: 'Conf = P(Obj)·IoU · NMS',
    title: '语义掩码与目标检测',
    desc: '像素级语义区域分割叠加实时目标边界框与置信度，实现场景结构理解。',
    draw: drawDetection,
  },
  {
    num: 'LAYER 04',
    color: '#059669',
    formula: 'I_x·u + I_y·v + I_t = 0',
    title: '时序光流与骨骼姿态',
    desc: '跨帧光流矢量场驱动卡尔曼平滑骨骼跟踪，连续解析动态人体动作。',
    draw: drawPose,
  },
];

/** 四层视觉抽象实时剧场 */
export const TheatreStage: React.FC = React.memo(() => {
  const sectionRef = useReveal<HTMLElement>();
  const canvasRefs = useRef<Array<HTMLCanvasElement | null>>([null, null, null, null]);

  useEffect(() => {
    const section = sectionRef.current;
    const handles = canvasRefs.current.map((canvas) => (canvas ? setupCanvas(canvas) : null));
    if (handles.some((h) => !h)) return;
    const valid = handles.filter((h): h is NonNullable<typeof h> => h !== null);
    valid.forEach((h) => h.resize());

    const stop = startLoop(section, (now) => {
      const t = now * 0.001;
      valid.forEach((h, i) => {
        if (h.state.w < 10) return;
        LAYERS[i].draw(h.ctx, h.state.w, h.state.h, t);
      });
    });

    const onResize = () => valid.forEach((h) => h.resize());
    window.addEventListener('resize', onResize);
    return () => {
      stop();
      window.removeEventListener('resize', onResize);
    };
  }, []);

  return (
    <section className="ha-stage ha-reveal" id="theatre" ref={sectionRef}>
      <span className="ha-cm tl" />
      <span className="ha-cm tr" />
      <span className="ha-cm bl" />
      <span className="ha-cm br" />

      <div className="ha-stage-head">
        <div>
          <span className="ha-stage-chapter mono">CH1 · 第 1 章 计算机视觉概述</span>
          <div className="ha-stage-eyebrow mono">
            VISUAL ABSTRACTION PIPELINE · LOW-LEVEL PIXELS ⟶ HIGH-LEVEL MOTION SEMANTICS
          </div>
          <h2 className="ha-stage-title">计算机视觉概述 · 从像素到语义理解的四层视觉抽象</h2>
          <div className="ha-stage-desc">
            四个实时过程式画布，横向铺开计算机视觉的四层核心抽象：卷积滤波 → 特征匹配 → 语义检测 → 时序骨骼。
          </div>
        </div>
        <div className="ha-stage-meta mono">LIVE PROCEDURAL CANVAS · 60 FPS</div>
      </div>

      <div className="ha-layer-grid">
        {LAYERS.map((layer, i) => (
          <div key={layer.num} className="ha-layer-pane" style={{ ['--layer-color' as string]: layer.color }}>
            <div className="ha-layer-head">
              <span className="ha-layer-num mono">{layer.num}</span>
              <span className="ha-layer-formula mono">{layer.formula}</span>
            </div>
            <canvas
              className="ha-layer-canvas"
              ref={(el) => {
                canvasRefs.current[i] = el;
              }}
              aria-hidden="true"
            />
            <div className="ha-layer-title">{layer.title}</div>
            <div className="ha-layer-desc">{layer.desc}</div>
          </div>
        ))}
      </div>

      <div className="ha-stage-foot mono">
        <div className="ha-legend-inline">
          <span>
            <i className="ha-dot" style={{ background: '#0891B2' }} />
            基础入口
          </span>
          <span>
            <i className="ha-dot" style={{ background: '#4F46E5' }} />
            核心模块
          </span>
          <span>
            <i className="ha-dot" style={{ background: '#059669' }} />
            实时算法
          </span>
          <span>
            <i className="ha-dot" style={{ background: '#D97706' }} />
            候选 / 锚框
          </span>
        </div>
        <div className="ha-stage-links">
          <Link to={chapterPath('ch2-basics')}>从 CH2 开始实操 →</Link>
          <button
            type="button"
            onClick={() => {
              const atlas = document.getElementById('atlas');
              atlas?.focus({ preventScroll: true });
              atlas?.scrollIntoView({ behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth' });
            }}
          >
            查看知识脉络星图 ↓
          </button>
        </div>
      </div>
    </section>
  );
});

TheatreStage.displayName = 'TheatreStage';
