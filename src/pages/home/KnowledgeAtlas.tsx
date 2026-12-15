import React, { useEffect, useRef, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { CHAPTER_REGISTRY, chapterPath } from '../../core/registry';
import { setupCanvas, startLoop } from './canvasUtils';
import { useReveal } from './useReveal';

interface AtlasNode {
  id: string;
  label: string;
  group: string;
  to: string;
  x: number;
  y: number;
  r: number;
  badge: string;
  desc: string;
  formula: string;
}

const GROUP_COLORS = Object.fromEntries(CHAPTER_REGISTRY.map((chapter) => [chapter.id, chapter.accent]));

const NODES: AtlasNode[] = [
  { id: 'img', label: '像素矩阵 I(x,y)', group: 'ch2-basics', to: chapterPath('ch2-basics', 'rgb-gamma'), x: 0.07, y: 0.5, r: 15, badge: 'CH2 · 输入层', desc: '数字图像的三维张量表示，所有视觉感知算法均从像素亮度与颜色梯度出发。', formula: 'I ∈ ℝ^(H × W × 3)' },
  { id: 'conv', label: '空间卷积', group: 'ch2-basics', to: chapterPath('ch2-basics', 'conv-microscope'), x: 0.23, y: 0.2, r: 11, badge: 'CH2', desc: '用滑窗核函数提取边缘、平滑去噪与局部响应，也是 CNN 的数学基石。', formula: '(I * K)(x,y) = Σ I(x−i,y−j)·K(i,j)' },
  { id: 'hog', label: 'HOG 描述子', group: 'ch2-basics', to: chapterPath('ch2-basics', 'hog-descriptor'), x: 0.08, y: 0.34, r: 10, badge: 'CH2', desc: '把局部单元格内的梯度方向统计成方向直方图，块内归一化后得到对光照稳健的形状特征。', formula: 'h_k = Σ_cell m·[θ ∈ bin_k]' },
  { id: 'sift', label: 'SIFT 特征', group: 'ch2-basics', to: chapterPath('ch2-basics', 'sift-dog'), x: 0.23, y: 0.42, r: 11, badge: 'CH2', desc: '在 DoG 尺度空间检测关键点并构建 128 维梯度方向直方图描述子。', formula: 'D(x,y,σ) = G(x,y,kσ) − G(x,y,σ)' },
  { id: 'ransac', label: 'RANSAC 拼接', group: 'ch2-basics', to: chapterPath('ch2-basics', 'sift-stitch'), x: 0.41, y: 0.27, r: 10, badge: 'CH2', desc: '随机采样一致估计单应矩阵 H，剔除误匹配外点实现无缝全景拼接。', formula: 'p′ ~ H·p , inlier: ‖p′ − Hp‖ < ε' },
  { id: 'bovw', label: 'BoVW 词袋', group: 'ch3-classification', to: chapterPath('ch3-classification', 'bovw-svm'), x: 0.41, y: 0.46, r: 10, badge: 'CH3', desc: '通过 K-Means 聚类局部特征形成视觉词典，统计图像直方图完成分类。', formula: 'hist(I) = TF-IDF(assign(SIFT, C_k))' },
  { id: 'lenet', label: 'LeNet-5', group: 'ch3-classification', to: chapterPath('ch3-classification', 'lenet-studio'), x: 0.315, y: 0.105, r: 12, badge: 'CH3 · L2 实时推理', desc: '经典卷积神经网络，通过多层卷积-池化自动学习层次化空间特征。', formula: 'Conv → ReLU → Pool → FC → Softmax' },
  { id: 'alexnet', label: 'AlexNet', group: 'ch3-classification', to: chapterPath('ch3-classification', 'alexnet-cnn'), x: 0.412, y: 0.075, r: 10, badge: 'CH3 · L1', desc: '比较不同激活函数的梯度，观察训练时的随机失活。', formula: 'ReLU(z) = max(0, z)' },
  { id: 'vgg', label: 'VGG', group: 'ch3-classification', to: chapterPath('ch3-classification', 'vgg-stack'), x: 0.50, y: 0.06, r: 10, badge: 'CH3 · L1', desc: '逐层追踪小核堆叠的感受野，比较参数开销。', formula: 'RF = 2n + 1' },
  { id: 'googlenet', label: 'GoogLeNet', group: 'ch3-classification', to: chapterPath('ch3-classification', 'googlenet-inception'), x: 0.59, y: 0.08, r: 10, badge: 'CH3 · L1', desc: '四路特征沿通道拼接，用 1×1 卷积降低计算量。', formula: 'C_out = C₁ + C₃ + C₅ + C_pool' },
  { id: 'resnet', label: 'ResNet-18', group: 'ch3-classification', to: chapterPath('ch3-classification', 'resnet-cifar'), x: 0.69, y: 0.15, r: 11, badge: 'CH3', desc: '引入跨层恒等跳跃连接，解决深层网络梯度消失与退化难题。', formula: 'y = F(x, {W_i}) + x' },
  { id: 'canny', label: 'Canny 边缘检测', group: 'ch4-segmentation', to: chapterPath('ch4-segmentation', 'canny-edge'), x: 0.24, y: 0.72, r: 10, badge: 'CH4', desc: '用非极大值抑制细化梯度边缘，再通过双阈值滞后连接保留连续轮廓。', formula: '|∇I| = √(Iₓ² + Iᵧ²)' },
  { id: 'meanshift', label: 'Mean Shift 漂移', group: 'ch4-segmentation', to: chapterPath('ch4-segmentation', 'mean-shift'), x: 0.1, y: 0.88, r: 10, badge: 'CH4', desc: '沿核密度梯度方向反复漂移均值中心，收敛到密度峰后完成聚类式区域分割。', formula: 'm(x) = Σ xᵢ·K((x−xᵢ)/h) / Σ K((x−xᵢ)/h)' },
  { id: 'slic', label: 'SLIC 超像素', group: 'ch4-segmentation', to: chapterPath('ch4-segmentation', 'slic-superpixel'), x: 0.44, y: 0.62, r: 10, badge: 'CH4', desc: '在五维颜色-空间距离上对局部种子迭代聚类，得到紧贴物体边界的超像素块。', formula: 'd = √(d_c² + (m/S)²·d_s²)' },
  { id: 'fcn', label: 'FCN 语义分割', group: 'ch4-segmentation', to: chapterPath('ch4-segmentation', 'deconv-fcn'), x: 0.6, y: 0.34, r: 12, badge: 'CH4', desc: '全卷积网络配合反卷积上采样与跳跃融合（FCN-8s），输出像素级语义掩码。', formula: 'Up(Pool5) ⊕ Pool4 ⊕ Pool3 → Mask' },
  { id: 'viola', label: 'Viola–Jones 级联', group: 'ch5-detection', to: chapterPath('ch5-detection', 'viola-jones'), x: 0.78, y: 0.12, r: 10, badge: 'CH5', desc: '积分图 O(1) 求 Haar 特征，再用 AdaBoost 级联逐级淘汰背景窗口，实现实时人脸检测。', formula: 'H(x) = Σ α_t·h_t(x) − C' },
  { id: 'rcnn', label: 'Faster R-CNN', group: 'ch5-detection', to: chapterPath('ch5-detection', 'faster-rcnn'), x: 0.6, y: 0.56, r: 11, badge: 'CH5', desc: 'RPN 区域建议网络 + RoI Pooling 两阶段精准检测与边界框回归。', formula: 'L = L_cls + λ·L_reg(t_i, t_i*)' },
  { id: 'mask', label: 'Mask R-CNN', group: 'ch5-detection', to: chapterPath('ch5-detection', 'mask-rcnn'), x: 0.88, y: 0.42, r: 11, badge: 'CH5', desc: '在 Faster R-CNN 基础上并联 RoI Align 与掩码分支，同时完成检测、分类与像素级实例分割。', formula: 'L = L_cls + L_box + L_mask' },
  { id: 'yolov2', label: 'YOLOv2', group: 'ch5-detection', to: chapterPath('ch5-detection', 'yolov2-anchor'), x: 0.90, y: 0.20, r: 11, badge: 'CH5', desc: 'Darknet-19 提取特征，按宽高聚类得到先验框，Sigmoid 将预测中心约束在责任格内。', formula: 'd = 1 − IoU(box, centroid)' },
  { id: 'yolo', label: 'YOLOv3 检测', group: 'ch5-detection', to: chapterPath('ch5-detection', 'yolov3-nms'), x: 0.78, y: 0.32, r: 12, badge: 'CH5', desc: '在多尺度特征图上输出候选框，再使用非极大值抑制去除重复检测。', formula: 'Conf = P(Obj)·IoU(pred, gt)' },
  { id: 'lbp', label: 'LBP 人脸', group: 'ch6-recognition', to: chapterPath('ch6-recognition', 'lbp-face'), x: 0.69, y: 0.43, r: 10, badge: 'CH6', desc: '比较中心像素和八邻域，拼接局部纹理直方图，再计算卡方距离。', formula: '8 × 8 × 59 = 3776' },
  { id: 'face', label: '人脸特征嵌入', group: 'ch6-recognition', to: chapterPath('ch6-recognition', 'facenet-embed'), x: 0.78, y: 0.56, r: 12, badge: 'CH6', desc: '对齐关键点后将人脸映射至 128 维超球面嵌入空间，用欧氏距离判别身份。', formula: 'sim(u, v) = (u·v) / (‖u‖·‖v‖)' },
  { id: 'arcface', label: 'ArcFace', group: 'ch6-recognition', to: chapterPath('ch6-recognition', 'arcface-margin'), x: 0.86, y: 0.68, r: 11, badge: 'CH6', desc: '在单位超球面上增加真实类夹角，促使同类样本靠拢。', formula: 's · cos(θ + m)' },
  { id: 'kalman', label: '卡尔曼滤波', group: 'ch7-tracking', to: chapterPath('ch7-tracking', 'kalman-filter'), x: 0.41, y: 0.8, r: 11, badge: 'CH7', desc: '基于常速度状态空间模型的预测-更新递归估计，显著抑制观测噪声与遮挡抖动。', formula: 'x̂_k = x̂_k⁻ + K_k(z_k − H·x̂_k⁻)' },
  { id: 'flow', label: 'Lucas–Kanade 光流', group: 'ch7-tracking', to: chapterPath('ch7-tracking', 'lk-optical-flow'), x: 0.6, y: 0.8, r: 10, badge: 'CH7', desc: '利用亮度恒定假设求解相邻视频帧中的局部运动。', formula: 'I_x·u + I_y·v + I_t = 0' },
  { id: 'pose', label: '33 点骨骼动作', group: 'ch8-action', to: chapterPath('ch8-action', 'live-action'), x: 0.78, y: 0.8, r: 12, badge: 'CH8 · 动作识别专题', desc: 'MediaPipe 实时提取 33 个关节点，结合在线卡尔曼去抖与几何角度识别 7 类动作。', formula: 'θ = arccos((u·v)/(‖u‖‖v‖))' },
  { id: 'deepsort', label: 'DeepSORT 跟踪', group: 'ch7-tracking', to: chapterPath('ch7-tracking', 'deepsort-mot'), x: 0.92, y: 0.56, r: 13, badge: 'CH7', desc: '联合运动 IoU 与外观余弦代价，通过匈牙利算法实现多目标跨遮挡稳健跟踪。', formula: 'C_ij = λ(1−IoU) + (1−λ)·d_cos' },
  { id: 'i3d', label: 'I3D 时空卷积', group: 'ch8-action', to: chapterPath('ch8-action', 'i3d-action'), x: 0.92, y: 0.8, r: 10, badge: 'CH8 · 动作识别专题', desc: '沿时间维扩展卷积核，提取连续视频帧中的时空特征。', formula: 'W₃D[:, :, t] = W₂D / T' },
  { id: 'unet', label: 'U-Net', group: 'ch4-segmentation', to: chapterPath('ch4-segmentation', 'unet-skip'), x: 0.52, y: 0.465, r: 10, badge: 'CH4', desc: '对齐同级特征后沿通道维拼接，用 Dice 衡量小目标重叠。', formula: 'Dice = 2TP / (2TP + FP + FN)' },
  { id: 'deeplab', label: 'DeepLab', group: 'ch4-segmentation', to: chapterPath('ch4-segmentation', 'deeplab-aspp'), x: 0.535, y: 0.205, r: 10, badge: 'CH4', desc: '通过空洞卷积扩大感受野，用 ASPP 汇集多个尺度的上下文。', formula: 'k_eff = k + (k−1)(r−1)' },
];

const EDGES: Array<[string, string]> = [
  ['fcn', 'unet'], ['fcn', 'deeplab'], ['resnet', 'deeplab'],
  ['img', 'conv'], ['img', 'sift'], ['img', 'canny'], ['img', 'kalman'], ['img', 'hog'],
  ['hog', 'sift'],
  ['conv', 'lenet'], ['conv', 'canny'], ['conv', 'fcn'],
  ['sift', 'ransac'], ['sift', 'bovw'],
  ['lenet', 'alexnet'], ['alexnet', 'vgg'], ['vgg', 'googlenet'], ['googlenet', 'resnet'],
  ['lenet', 'fcn'], ['lenet', 'rcnn'],
  ['resnet', 'yolo'], ['resnet', 'face'], ['resnet', 'fcn'],
  ['canny', 'fcn'], ['canny', 'meanshift'], ['canny', 'slic'],
  ['meanshift', 'slic'], ['slic', 'fcn'],
  ['viola', 'yolov2'], ['rcnn', 'yolov2'], ['yolov2', 'yolo'],
  ['rcnn', 'face'], ['rcnn', 'mask'],
  ['conv', 'lbp'], ['hog', 'lbp'], ['lbp', 'face'], ['face', 'arcface'],
  ['yolo', 'deepsort'], ['face', 'deepsort'],
  ['kalman', 'flow'], ['kalman', 'pose'], ['kalman', 'deepsort'], ['flow', 'pose'],
  ['flow', 'i3d'], ['pose', 'i3d'],
];

const NODE_MAP: Record<string, AtlasNode> = Object.fromEntries(NODES.map((n) => [n.id, n]));

const GROUPS = [
  { key: 'all', label: '全部脉络' },
  ...CHAPTER_REGISTRY.map((chapter) => ({ key: chapter.id, label: `${chapter.code} ${chapter.shortTitle}` })),
];

function relatedSet(id: string): Set<string> {
  const set = new Set([id]);
  for (let pass = 0; pass < 2; pass++) {
    EDGES.forEach(([a, b]) => {
      if (set.has(a)) set.add(b);
      if (set.has(b)) set.add(a);
    });
  }
  return set;
}

/** 知识脉络星图：悬停节点点亮上下游两跳链路 */
export const KnowledgeAtlas: React.FC = React.memo(() => {
  const navigate = useNavigate();
  const sectionRef = useReveal<HTMLElement>();
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [activeGroup, setActiveGroup] = useState('all');
  const [hovered, setHovered] = useState<AtlasNode | null>(null);
  const hoveredRef = useRef<AtlasNode | null>(null);
  const groupRef = useRef('all');

  useEffect(() => {
    groupRef.current = activeGroup;
  }, [activeGroup]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const { ctx, state, resize } = setupCanvas(canvas);
    if (!resize()) return;

    const pulses = EDGES.map((_, i) => ({ t: (i * 0.17) % 1, speed: 0.0022 + (i % 4) * 0.0005 }));
    const fontFamily = getComputedStyle(document.body).fontFamily;

    const stop = startLoop(canvas, (now) => {
      const { w, h } = state;
      if (w < 10) return;
      ctx.clearRect(0, 0, w, h);
      const hover = hoveredRef.current;
      const rel = hover ? relatedSet(hover.id) : null;
      const group = groupRef.current;

      EDGES.forEach(([aId, bId], idx) => {
        const a = NODE_MAP[aId];
        const b = NODE_MAP[bId];
        const ax = a.x * w;
        const ay = a.y * h;
        const bx = b.x * w;
        const by = b.y * h;
        const cx = (ax + bx) / 2;
        const cy = (ay + by) / 2 - (bx - ax) * 0.08;
        const groupMatch = group === 'all' || a.group === group || b.group === group;
        const hi = rel ? rel.has(aId) && rel.has(bId) : groupMatch;

        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.quadraticCurveTo(cx, cy, bx, by);
        ctx.strokeStyle = hi
          ? rel
            ? 'rgba(79, 70, 229, 0.62)'
            : 'rgba(148, 163, 184, 0.5)'
          : 'rgba(148, 163, 184, 0.16)';
        ctx.lineWidth = hi && rel ? 2 : 1.2;
        ctx.stroke();

        if (!hi) return;
        const p = pulses[idx];
        p.t = (p.t + p.speed) % 1;
        const tt = p.t;
        const inv = 1 - tt;
        const px = inv * inv * ax + 2 * inv * tt * cx + tt * tt * bx;
        const py = inv * inv * ay + 2 * inv * tt * cy + tt * tt * by;
        ctx.beginPath();
        ctx.arc(px, py, rel ? 3 : 2.2, 0, Math.PI * 2);
        ctx.fillStyle = GROUP_COLORS[b.group];
        ctx.shadowColor = GROUP_COLORS[b.group];
        ctx.shadowBlur = 8;
        ctx.fill();
        ctx.shadowBlur = 0;
      });

      NODES.forEach((n, i) => {
        const nx = n.x * w;
        const ny = n.y * h + Math.sin(now * 0.0016 + i) * 2.2;
        const color = GROUP_COLORS[n.group];
        const groupMatch = group === 'all' || n.group === group;
        const hi = rel ? rel.has(n.id) : groupMatch;
        const isHover = hover?.id === n.id;

        ctx.globalAlpha = hi ? 1 : 0.3;

        ctx.beginPath();
        ctx.arc(nx, ny, n.r + (isHover ? 9 : 5), 0, Math.PI * 2);
        ctx.fillStyle = `${color}${isHover ? '2E' : '1A'}`;
        ctx.fill();

        if (isHover) {
          ctx.beginPath();
          ctx.arc(nx, ny, n.r + 12, 0, Math.PI * 2);
          ctx.strokeStyle = color;
          ctx.lineWidth = 1.4;
          ctx.stroke();
        }

        ctx.beginPath();
        ctx.arc(nx, ny, n.r, 0, Math.PI * 2);
        ctx.fillStyle = '#FFFFFF';
        ctx.fill();
        ctx.lineWidth = 2.2;
        ctx.strokeStyle = color;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(nx, ny, n.r * 0.42, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();

        ctx.font = `${isHover ? '700 12.5px' : '600 11.5px'} ${fontFamily}`;
        ctx.textAlign = 'center';
        ctx.fillStyle = isHover ? '#111827' : '#374151';
        ctx.fillText(n.label, nx, ny + n.r + 16);
        ctx.globalAlpha = 1;
      });
    });

    const onResize = () => resize();
    window.addEventListener('resize', onResize);
    return () => {
      stop();
      window.removeEventListener('resize', onResize);
    };
  }, []);

  function nodeAt(event: React.MouseEvent<HTMLCanvasElement>) {
    const { left, top, width, height } = event.currentTarget.getBoundingClientRect();
    const x = event.clientX - left;
    const y = event.clientY - top;
    let nearest: AtlasNode | null = null;
    let nearestDistance = Infinity;
    for (const node of NODES) {
      const distance = Math.hypot(x - node.x * width, y - node.y * height);
      if (distance <= node.r + 14 && distance < nearestDistance) {
        nearest = node;
        nearestDistance = distance;
      }
    }
    return nearest;
  }

  function highlight(node: AtlasNode | null) {
    hoveredRef.current = node;
    setHovered(node);
  }

  const tip = hovered ?? NODES[0];
  const tipColor = GROUP_COLORS[tip.group];

  return (
    <section className="ha-stage ha-reveal" id="atlas" aria-label="知识脉络星图" tabIndex={-1} ref={sectionRef}>
      <span className="ha-cm tl" />
      <span className="ha-cm tr" />
      <span className="ha-cm bl" />
      <span className="ha-cm br" />

      <div className="ha-kg-bar">
        <div className="ha-kg-title mono">
          <span className="ha-dot" style={{ background: '#10B981', boxShadow: '0 0 8px rgba(16,185,129,.8)' }} />
          CV KNOWLEDGE ATLAS · {NODES.length} NODES / {EDGES.length} DEPENDENCIES
        </div>
        <div className="ha-kg-pills">
          {GROUPS.map((g) => (
            <button
              key={g.key}
              type="button"
              className={`ha-kg-pill${activeGroup === g.key ? ' active' : ''}`}
              aria-pressed={activeGroup === g.key}
              onClick={() => {
                highlight(null);
                setActiveGroup(g.key);
              }}
            >
              {g.label}
            </button>
          ))}
        </div>
      </div>

      <div className="ha-kg-canvas-wrap">
        <div className="overflow-x-auto">
          <div className="ha-kg-stage min-w-[860px]">
            <canvas
              ref={canvasRef}
              className="ha-kg-canvas"
              onMouseMove={(event) => {
                const node = nodeAt(event);
                highlight(node);
                event.currentTarget.style.cursor = node ? 'pointer' : 'crosshair';
              }}
              onMouseLeave={() => highlight(null)}
              onClick={(event) => {
                const node = nodeAt(event);
                if (node) navigate(node.to);
              }}
              aria-hidden="true"
            />
            {NODES.map((node) => (
              <Link
                key={node.id}
                to={node.to}
                aria-label={`星图 · ${node.label}`}
                className="ha-kg-node"
                style={{ left: `${node.x * 100}%`, top: `${node.y * 100}%` }}
                onFocus={() => highlight(node)}
                onBlur={() => highlight(null)}
              />
            ))}
          </div>
        </div>

        <div className="ha-kg-legend mono">
          <span>
            <i className="ha-dot" style={{ background: '#0891B2' }} />
            基础入口
          </span>
          <span>
            <i className="ha-dot" style={{ background: '#4F46E5' }} />
            课程章节
          </span>
          <span>
            <i className="ha-dot" style={{ background: '#059669' }} />
            实时算法 / 依赖光脉冲
          </span>
        </div>

        <div className={`ha-kg-tooltip${hovered ? ' show' : ''}`} aria-hidden={!hovered}>
          <div className="ha-kg-tip-badge mono" style={{ background: `${tipColor}1F`, color: tipColor }}>
            {tip.badge}
          </div>
          <div className="ha-kg-tip-title">{tip.label}</div>
          <div className="ha-kg-tip-desc">{tip.desc}</div>
          <div className="ha-kg-tip-formula mono">{tip.formula}</div>
          <div className="ha-kg-tip-action">点击节点直接进入对应实验 →</div>
        </div>
      </div>
    </section>
  );
});

KnowledgeAtlas.displayName = 'KnowledgeAtlas';
