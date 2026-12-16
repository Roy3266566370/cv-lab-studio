import { POSE_IDX, POSE_SKELETON_EDGES, type ActionFrameResult, type PoseLandmark2D } from '../../core/algorithms/liveActionEngine';
import type { LiveDetection, OnlineMotUpdateResult } from '../../core/algorithms/liveMotTracker';

export type InspectStage = 0 | 1 | 2 | 3 | 4;
export type ActionPoints = Array<PoseLandmark2D & { rawX: number; rawY: number; extrapolated: boolean; valid?: boolean }>;

/** COCO 常见类别中文名（未收录的沿用模型原始英文名） */
const CLASS_CN: Record<string, string> = {
  person: '行人',
  cup: '杯子',
  'cell phone': '手机',
  book: '书',
  laptop: '笔电',
  bottle: '瓶子',
  chair: '椅子',
  'dining table': '餐桌',
  tv: '电视',
  keyboard: '键盘',
  mouse: '鼠标',
  'traffic light': '红绿灯',
  car: '汽车',
  bicycle: '自行车',
  'sports ball': '球',
  backpack: '背包',
  handbag: '手提包',
  umbrella: '雨伞',
  'potted plant': '盆栽',
  'wine glass': '酒杯',
  clock: '时钟',
  bench: '长椅',
};

/** 轨迹配色（按 trackId 轮转） */
const TRACK_COLORS = [
  '#06B6D4',
  '#F59E0B',
  '#10B981',
  '#EC4899',
  '#8B5CF6',
  '#EF4444',
  '#3B82F6',
  '#14B8A6',
];

export const trackColor = (id: number) => TRACK_COLORS[(Math.max(1, id) - 1) % TRACK_COLORS.length];

export const classLabel = (name: string) => CLASS_CN[name] ?? name;

// -------------------------------------------------------------------
// 模式 1 绘制：骨骼、原始抖动点、角度标注、动作胶囊
// -------------------------------------------------------------------
export function drawActionOverlay(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  points: ActionPoints,
  result: ActionFrameResult,
  stage: InspectStage,
  { mirrored, showRaw, showAngles }: { mirrored: boolean; showRaw: boolean; showAngles: boolean },
) {
  if (stage === 0) return;
  const mx = (nx: number) => (mirrored ? (1 - nx) * w : nx * w);
  const py = (ny: number) => ny * h;

  const isDrawable = (p: ActionPoints[number] | undefined): p is ActionPoints[number] =>
    Boolean(
      p &&
      p.valid !== false &&
      Number.isFinite(p.x) &&
      Number.isFinite(p.y) &&
      p.x >= -0.05 &&
      p.x <= 1.05 &&
      p.y >= -0.05 &&
      p.y <= 1.05,
    );

  const isRawDrawable = (p: ActionPoints[number] | undefined): p is ActionPoints[number] =>
    Boolean(
      p &&
      p.valid !== false &&
      !p.extrapolated &&
      Number.isFinite(p.rawX) &&
      Number.isFinite(p.rawY) &&
      p.rawX >= -0.05 &&
      p.rawX <= 1.05 &&
      p.rawY >= -0.05 &&
      p.rawY <= 1.05,
    );

  // 计算当前有效躯干尺度作为骨骼边长保险丝，拦截跨屏异常飞线
  const ls = points[POSE_IDX.leftShoulder];
  const rs = points[POSE_IDX.rightShoulder];
  const lh = points[POSE_IDX.leftHip];
  const rh = points[POSE_IDX.rightHip];
  const torsoLen = isDrawable(ls) && isDrawable(rs) && isDrawable(lh) && isDrawable(rh)
    ? Math.hypot((ls.x + rs.x) / 2 - (lh.x + rh.x) / 2, (ls.y + rs.y) / 2 - (lh.y + rh.y) / 2)
    : 0;
  const maxEdgeLen = torsoLen > 0.02 ? Math.max(0.45, torsoLen * 2.5) : 0.65;
  const isEdgeLengthSane = (ax: number, ay: number, bx: number, by: number) =>
    Math.hypot(ax - bx, ay - by) <= maxEdgeLen;
  // 半身画面（如 archery.mp4）踝部出镜时，MediaPipe 常将踝部折向箭筒/腰侧产生伪小腿线，予以屏蔽
  const isShinEdgeAnatomicallySane = (a: number, b: number, ay: number, by: number) => {
    if ((a === 25 && b === 27) || (a === 26 && b === 28)) {
      if (torsoLen > 0.02 && by <= ay + 0.12 * torsoLen) return false;
      if (a === 25 && result.legValid && !result.legValid.left && by <= ay + 0.2 * torsoLen) return false;
      if (a === 26 && result.legValid && !result.legValid.right && by <= ay + 0.2 * torsoLen) return false;
    }
    return true;
  };

  const hasDrawablePoints = points.some((p) => isDrawable(p));

  if (hasDrawablePoints) {
    if (stage === 1) {
      ctx.strokeStyle = 'rgba(248,113,113,0.62)';
      ctx.lineWidth = Math.max(1.5, w / 320);
      ctx.beginPath();
      for (const [a, b] of POSE_SKELETON_EDGES) {
        const pa = points[a];
        const pb = points[b];
        if (!isRawDrawable(pa) || !isRawDrawable(pb)) continue;
        if (!isEdgeLengthSane(pa.rawX, pa.rawY, pb.rawX, pb.rawY)) continue;
        if (!isShinEdgeAnatomicallySane(a, b, pa.rawY, pb.rawY)) continue;
        ctx.moveTo(mx(pa.rawX), py(pa.rawY));
        ctx.lineTo(mx(pb.rawX), py(pb.rawY));
      }
      ctx.stroke();
    }
    // 原始抖动红点在推理与去抖步骤强制显示（仅绘制可见有效原始点）。
    if (stage <= 2 || (stage === 4 && showRaw)) {
      ctx.fillStyle = 'rgba(239, 68, 68, 0.55)';
      for (const p of points) {
        if (!isRawDrawable(p)) continue;
        ctx.beginPath();
        ctx.arc(mx(p.rawX), py(p.rawY), 3, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    if (stage === 1) return;

    // 绿色卡尔曼平滑骨骼连线（仅连接两端均有效且长度合理的关节点）
    ctx.strokeStyle = '#22C55E';
    ctx.lineWidth = Math.max(2, w / 240);
    ctx.lineCap = 'round';
    for (const [a, b] of POSE_SKELETON_EDGES) {
      const pa = points[a];
      const pb = points[b];
      if (!isDrawable(pa) || !isDrawable(pb)) continue;
      if (!isEdgeLengthSane(pa.x, pa.y, pb.x, pb.y)) continue;
      if (!isShinEdgeAnatomicallySane(a, b, pa.y, pb.y)) continue;
      ctx.beginPath();
      ctx.moveTo(mx(pa.x), py(pa.y));
      ctx.lineTo(mx(pb.x), py(pb.y));
      ctx.stroke();
    }

    // 关节点：正常绿色实心点，低可见度短时外推点画琥珀色环
    for (const p of points) {
      if (!isDrawable(p)) continue;
      const cx = mx(p.x);
      const cy = py(p.y);
      if (p.extrapolated) {
        ctx.strokeStyle = '#F59E0B';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(cx, cy, 6, 0, Math.PI * 2);
        ctx.stroke();
      } else {
        ctx.fillStyle = '#16A34A';
        ctx.beginPath();
        ctx.arc(cx, cy, 3.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // 肘关节与膝关节实时角度标注（仅在对应三点均有效且非纯外推时标注，避免半身或漏检出现伪角度）
    if (stage === 3) {
      if (isDrawable(ls) && isDrawable(rs) && isDrawable(lh) && isDrawable(rh)) {
        ctx.strokeStyle = '#FDE047';
        ctx.lineWidth = 2;
        ctx.setLineDash([6, 4]);
        ctx.beginPath();
        ctx.moveTo(mx((ls.x + rs.x) / 2), py((ls.y + rs.y) / 2));
        ctx.lineTo(mx((lh.x + rh.x) / 2), py((lh.y + rh.y) / 2));
        ctx.stroke();
        ctx.setLineDash([]);
      }
    }
    if (stage === 3 || (stage === 4 && showAngles)) {
      const jointTripletVisible = (aIdx: number, bIdx: number, cIdx: number, checkLowerFrame = false) => {
        const a = points[aIdx];
        const b = points[bIdx];
        const c = points[cIdx];
        if (!isDrawable(a) || !isDrawable(b) || !isDrawable(c)) return false;
        if (a.extrapolated || b.extrapolated || c.extrapolated) return false;
        if (checkLowerFrame && (b.y > 0.98 || c.y > 0.985)) return false;
        return true;
      };
      const labels: Array<{ idx: number; text: string }> = [];
      if (jointTripletVisible(POSE_IDX.leftShoulder, POSE_IDX.leftElbow, POSE_IDX.leftWrist)) {
        labels.push({ idx: POSE_IDX.leftElbow, text: `${Math.round(result.angles.leftElbowDeg)}°` });
      }
      if (jointTripletVisible(POSE_IDX.rightShoulder, POSE_IDX.rightElbow, POSE_IDX.rightWrist)) {
        labels.push({ idx: POSE_IDX.rightElbow, text: `${Math.round(result.angles.rightElbowDeg)}°` });
      }
      if (
        (!result.legValid || result.legValid.left) &&
        jointTripletVisible(POSE_IDX.leftHip, POSE_IDX.leftKnee, POSE_IDX.leftAnkle, true)
      ) {
        labels.push({ idx: POSE_IDX.leftKnee, text: `${Math.round(result.angles.leftKneeDeg)}°` });
      }
      if (
        (!result.legValid || result.legValid.right) &&
        jointTripletVisible(POSE_IDX.rightHip, POSE_IDX.rightKnee, POSE_IDX.rightAnkle, true)
      ) {
        labels.push({ idx: POSE_IDX.rightKnee, text: `${Math.round(result.angles.rightKneeDeg)}°` });
      }
      ctx.font = w < 420 ? 'bold 10px monospace' : 'bold 12px monospace';
      ctx.textBaseline = 'middle';
      for (const { idx, text } of labels) {
        const p = points[idx];
        if (!isDrawable(p)) continue;
        const tw = ctx.measureText(text).width + 8;
        const cx = Math.max(6, Math.min(w - tw - 6, mx(p.x) + 8));
        const cy = Math.max(36, Math.min(h - 12, py(p.y)));
        ctx.fillStyle = 'rgba(15, 23, 42, 0.72)';
        ctx.fillRect(cx, cy - 9, tw, 18);
        ctx.fillStyle = '#FDE68A';
        ctx.fillText(text, cx + 4, cy);
      }
    }
  }

  if (stage !== 4) return;

  // 画面顶部居中动作胶囊（窄画幅自适应字号与最大宽度，避免右侧裁切）
  const compact = w < 420;
  const poseDetected = result.hasPose !== false && hasDrawablePoints;
  const pill = poseDetected
    ? `当前动作：${result.labelCn} (${Math.round(result.confidence * 100)}%) · 深蹲 ${result.counters.squat} · 举双手 ${result.counters.handsUp} · 挥手 ${result.counters.wave}`
    : `当前状态：未检测到有效人体姿态 · 深蹲 ${result.counters.squat} · 举双手 ${result.counters.handsUp} · 挥手 ${result.counters.wave}`;
  ctx.font = compact ? 'bold 11px sans-serif' : 'bold 14px sans-serif';
  const padX = compact ? 14 : 24;
  const pillH = compact ? 22 : 26;
  const pillY = compact ? 28 : 38;
  const maxPw = w - 12;
  const pw = Math.min(maxPw, ctx.measureText(pill).width + padX);
  const px = Math.max(6, (w - pw) / 2);
  ctx.fillStyle = 'rgba(15, 23, 42, 0.78)';
  ctx.fillRect(px, pillY, pw, pillH);
  ctx.fillStyle = poseDetected ? '#86EFAC' : '#FDE68A';
  ctx.textBaseline = 'middle';
  ctx.fillText(pill, px + padX / 2, pillY + pillH / 2, pw - padX);

}

// -------------------------------------------------------------------
// 模式 2 绘制：检测框、预测框、尾迹、保活框
// -------------------------------------------------------------------
export function drawMotOverlay(
  ctx: CanvasRenderingContext2D,
  w: number,
  res: OnlineMotUpdateResult,
  detections: LiveDetection[],
  stage: InspectStage,
  /** 静态图模式：单帧推理的检出均为 tentative，需直接绘制 */
  showTentative: boolean,
  { mirrored, focus, maxAge, showPredicted }: { mirrored: boolean; focus: number | null; maxAge: number; showPredicted: boolean },
) {
  if (stage === 0) return;
  const mx = (x: number) => (mirrored ? w - x : x);
  const boxX = (b: [number, number, number, number]) => {
    const x1 = mx(b[0]);
    const x2 = mx(b[2]);
    return { x: Math.min(x1, x2), y: b[1], bw: Math.abs(x2 - x1), bh: b[3] - b[1] };
  };
  const boxCenter = (box: LiveDetection['box']) => [mx((box[0] + box[2]) / 2), (box[1] + box[3]) / 2] as const;
  const drawPrediction = (box: LiveDetection['box'], [vx, vy]: [number, number]) => {
    const { x, y, bw, bh } = boxX(box);
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = '#22D3EE';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(x, y, bw, bh);
    ctx.setLineDash([]);

    const [cx, cy] = boxCenter(box);
    const dx = (mirrored ? -vx : vx) * 4;
    const dy = vy * 4;
    const length = Math.hypot(dx, dy);
    if (length < 1) return;
    const ex = cx + dx;
    const ey = cy + dy;
    const angle = Math.atan2(dy, dx);
    const head = Math.min(6, length);
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(ex, ey);
    ctx.lineTo(ex - head * Math.cos(angle - 0.45), ey - head * Math.sin(angle - 0.45));
    ctx.moveTo(ex, ey);
    ctx.lineTo(ex - head * Math.cos(angle + 0.45), ey - head * Math.sin(angle + 0.45));
    ctx.stroke();
  };

  if (stage < 4) {
    ctx.strokeStyle = stage === 1 ? '#E0F2FE' : 'rgba(226,232,240,0.35)';
    ctx.lineWidth = stage === 1 ? 2 : 1;
    for (const detection of detections) {
      const { x, y, bw, bh } = boxX(detection.box);
      ctx.strokeRect(x, y, bw, bh);
      if (stage !== 1) continue;
      const tag = `${classLabel(detection.className)} ${detection.score.toFixed(2)}`;
      ctx.font = 'bold 12px monospace';
      const width = ctx.measureText(tag).width + 8;
      const tx = Math.max(0, Math.min(w - width, x));
      ctx.fillStyle = 'rgba(15,23,42,0.8)';
      ctx.fillRect(tx, Math.max(0, y - 18), width, 18);
      ctx.fillStyle = '#E0F2FE';
      ctx.textBaseline = 'middle';
      ctx.fillText(tag, tx + 4, Math.max(9, y - 9));
    }
  }
  if (stage === 1) return;

  if (stage === 2) {
    if (res.predictedTracks.length > 0) {
      for (const track of res.predictedTracks) drawPrediction(track.box, track.velocity);
    } else if (showTentative) {
      for (const track of res.tracks) drawPrediction(track.predictedBox, track.velocity);
    }
    const selected = res.tracks.find((track) => track.trackId === focus && track.feature)
      ?? res.confirmedTracks.find((track) => track.feature)
      ?? (showTentative ? res.tracks.find((track) => track.feature) : undefined);
    const feature = selected?.feature;
    if (feature && selected) {
      const chartWidth = Math.min(218, w - 12);
      const binWidth = (chartWidth - 12) / feature.length;
      const peak = Math.max(1e-6, ...feature);
      ctx.fillStyle = 'rgba(15,23,42,0.82)';
      ctx.fillRect(6, 32, chartWidth, 45);
      ctx.fillStyle = '#E0F2FE';
      ctx.font = 'bold 10px monospace';
      ctx.textBaseline = 'middle';
      ctx.fillText(`ID #${selected.trackId} · RGB 外观 64 维`, 12, 43, chartWidth - 12);
      feature.forEach((value, index) => {
        const r = Math.floor(index / 16) * 70 + 38;
        const g = Math.floor(index / 4) % 4 * 70 + 38;
        const b = index % 4 * 70 + 38;
        const height = value * 20 / peak;
        ctx.fillStyle = `rgb(${r},${g},${b})`;
        ctx.fillRect(12 + index * binWidth, 72 - height, Math.max(1, binWidth - 0.5), height);
      });
    }
    return;
  }

  if (stage === 3) {
    ctx.strokeStyle = '#22D3EE';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 3]);
    for (const track of res.predictedTracks) {
      const { x, y, bw, bh } = boxX(track.box);
      ctx.strokeRect(x, y, bw, bh);
    }
    const drawPair = (prediction: LiveDetection['box'], detection: LiveDetection['box']) => {
      const [sx, sy] = boxCenter(prediction);
      const [ex, ey] = boxCenter(detection);
      ctx.moveTo(sx, sy);
      ctx.lineTo(ex, ey);
    };
    ctx.strokeStyle = 'rgba(239,68,68,0.55)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (const { trackIdx, detIdx } of res.association.gatedPairs) {
      const track = res.predictedTracks[trackIdx];
      const det = res.detections[detIdx];
      if (track && det && (focus === null || focus === track.trackId)) drawPair(track.box, det.box);
    }
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.strokeStyle = '#10B981';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    const predictions = new Map(res.predictedTracks.map((track) => [track.trackId, track.box]));
    for (const { trackId, detIdx } of res.association.matches) {
      const track = predictions.get(trackId);
      const det = res.detections[detIdx];
      if (track && det) drawPair(track, det.box);
    }
    ctx.stroke();
    return;
  }

  for (const t of res.tracks) {
    const color = trackColor(t.trackId);
    const isFocus = focus === t.trackId;
    const dimmed = focus !== null && !isFocus;

    // 历史运动尾迹
    if (t.trail.length > 1) {
      ctx.strokeStyle = color;
      ctx.globalAlpha = dimmed ? 0.25 : 0.75;
      ctx.lineWidth = 2;
      ctx.beginPath();
      t.trail.forEach(([tx, ty], i) => {
        const px = mx(tx);
        if (i === 0) ctx.moveTo(px, ty);
        else ctx.lineTo(px, ty);
      });
      ctx.stroke();
      ctx.globalAlpha = 1;
    }

    if (t.state === 'lost') {
      // 丢失保活期：红色虚线外推框
      const { x, y, bw, bh } = boxX(t.box);
      ctx.setLineDash([6, 4]);
      ctx.strokeStyle = '#EF4444';
      ctx.lineWidth = 2;
      ctx.strokeRect(x, y, bw, bh);
      ctx.setLineDash([]);
      const tag = `ID #${t.trackId} 保活 ${t.missedFrames}/${maxAge}`;
      ctx.font = 'bold 12px monospace';
      const tw = ctx.measureText(tag).width + 8;
      const tx = Math.max(0, Math.min(w - tw, x));
      ctx.fillStyle = 'rgba(239, 68, 68, 0.9)';
      ctx.fillRect(tx, Math.max(0, y - 18), tw, 18);
      ctx.fillStyle = '#FFFFFF';
      ctx.textBaseline = 'middle';
      ctx.fillText(tag, tx + 4, Math.max(9, y - 9));
      continue;
    }

    if (t.state !== 'confirmed' && !(showTentative && t.state === 'tentative')) continue;

    if (showPredicted && t.state === 'confirmed') {
      drawPrediction(t.predictedBox, t.velocity);
    }

    // confirmed 彩色实线框（静态图模式下 tentative 用虚线区分）
    const { x, y, bw, bh } = boxX(t.box);
    ctx.globalAlpha = dimmed ? 0.3 : 1;
    ctx.strokeStyle = color;
    ctx.lineWidth = isFocus ? 4 : 2.5;
    if (t.state === 'tentative') ctx.setLineDash([8, 4]);
    ctx.strokeRect(x, y, bw, bh);
    ctx.setLineDash([]);

    const tag = `ID #${t.trackId} · ${classLabel(t.className)} ${t.score.toFixed(2)}${
      t.state === 'tentative' ? ' · 待确认' : ''
    }`;
    ctx.font = 'bold 12px monospace';
    const tw = ctx.measureText(tag).width + 8;
    const tx = Math.max(0, Math.min(w - tw, x));
    ctx.fillStyle = color;
    ctx.fillRect(tx, Math.max(0, y - 18), tw, 18);
    ctx.fillStyle = '#FFFFFF';
    ctx.textBaseline = 'middle';
    ctx.fillText(tag, tx + 4, Math.max(9, y - 9));
    ctx.globalAlpha = 1;
  }

}
