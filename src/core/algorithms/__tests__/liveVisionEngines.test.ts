/**
 * M06 实时实战 · 在线动作识别与在线 DeepSORT 算法核单元测试
 *
 * 覆盖：在线卡尔曼去抖、骨骼几何特征、7 类动作白盒识别与滞后计数、
 * 在线 DeepSORT 状态机（转正 / 保活 / 淘汰 / 门控），以及视频时间戳单调保护。
 */
import { describe, expect, it } from 'vitest';
import {
  OnlineActionRecognizer,
  OnlinePoseKalmanSmoother,
  extractPoseGeometry,
  selectPrimaryPose,
  POSE_IDX,
  type PoseLandmark2D,
} from '../liveActionEngine';
import { OnlineDeepSortTracker, type LiveDetection } from '../liveMotTracker';
import { buildAppearanceDescriptor, type MotBox } from '../motAssociation';
import { nextVideoTimestamp } from '../visionLiveRuntime';

// ---------------------------------------------------------------------
// 合成 33 点关键点工具
// ---------------------------------------------------------------------
/** 自然站立基准姿态（归一化坐标，y 轴向下） */
function basePose(): PoseLandmark2D[] {
  const pts: PoseLandmark2D[] = Array.from({ length: 33 }, () => ({
    x: 0.5,
    y: 0.5,
    visibility: 0.95,
  }));
  const set = (idx: number, x: number, y: number) => {
    pts[idx] = { x, y, visibility: 0.95 };
  };
  set(POSE_IDX.nose, 0.5, 0.18);
  set(POSE_IDX.leftEar, 0.47, 0.18);
  set(POSE_IDX.rightEar, 0.53, 0.18);
  set(POSE_IDX.leftShoulder, 0.42, 0.3);
  set(POSE_IDX.rightShoulder, 0.58, 0.3);
  set(POSE_IDX.leftElbow, 0.4, 0.42);
  set(POSE_IDX.rightElbow, 0.6, 0.42);
  set(POSE_IDX.leftWrist, 0.39, 0.54);
  set(POSE_IDX.rightWrist, 0.61, 0.54);
  set(POSE_IDX.leftHip, 0.45, 0.55);
  set(POSE_IDX.rightHip, 0.55, 0.55);
  set(POSE_IDX.leftKnee, 0.45, 0.72);
  set(POSE_IDX.rightKnee, 0.55, 0.72);
  set(POSE_IDX.leftAnkle, 0.45, 0.9);
  set(POSE_IDX.rightAnkle, 0.55, 0.9);
  return pts;
}

/** 举双手：双腕明显高于鼻尖与同侧肩 */
function handsUpPose(): PoseLandmark2D[] {
  const pts = basePose();
  pts[POSE_IDX.leftElbow] = { x: 0.41, y: 0.19, visibility: 0.95 };
  pts[POSE_IDX.rightElbow] = { x: 0.59, y: 0.19, visibility: 0.95 };
  pts[POSE_IDX.leftWrist] = { x: 0.4, y: 0.08, visibility: 0.95 };
  pts[POSE_IDX.rightWrist] = { x: 0.6, y: 0.08, visibility: 0.95 };
  return pts;
}

/** 双臂平举：双肘伸直、双腕与肩同高、展开 > 2.2×肩宽 */
function tPosePose(): PoseLandmark2D[] {
  const pts = basePose();
  pts[POSE_IDX.leftElbow] = { x: 0.3, y: 0.3, visibility: 0.95 };
  pts[POSE_IDX.leftWrist] = { x: 0.18, y: 0.3, visibility: 0.95 };
  pts[POSE_IDX.rightElbow] = { x: 0.7, y: 0.3, visibility: 0.95 };
  pts[POSE_IDX.rightWrist] = { x: 0.82, y: 0.3, visibility: 0.95 };
  return pts;
}

/** 深蹲：髋部下沉、双膝明显弯曲（平均膝角约 120°） */
function squatPose(): PoseLandmark2D[] {
  const pts = basePose();
  pts[POSE_IDX.leftHip] = { x: 0.45, y: 0.62, visibility: 0.95 };
  pts[POSE_IDX.rightHip] = { x: 0.55, y: 0.62, visibility: 0.95 };
  pts[POSE_IDX.leftKnee] = { x: 0.38, y: 0.7, visibility: 0.95 };
  pts[POSE_IDX.rightKnee] = { x: 0.62, y: 0.7, visibility: 0.95 };
  return pts;
}

/** 挥手：仅右腕高举，并按给定相位横向摆动（y 保持不变以排除开合跳） */
function wavingPose(phase: number): PoseLandmark2D[] {
  const pts = basePose();
  const swing = 0.1 * Math.sin(phase);
  pts[POSE_IDX.rightElbow] = { x: 0.6 + swing * 0.5, y: 0.24, visibility: 0.95 };
  pts[POSE_IDX.rightWrist] = { x: 0.62 + swing, y: 0.15, visibility: 0.95 };
  return pts;
}

/** 拉弓射箭：左臂前伸持弓（约 165°），右臂高位屈肘拉弦（约 45°），并模拟半身视频踝部出镜 */
function archeryPose(): PoseLandmark2D[] {
  const pts = basePose();
  // 左臂持弓伸直
  pts[POSE_IDX.leftElbow] = { x: 0.3, y: 0.31, visibility: 0.95 };
  pts[POSE_IDX.leftWrist] = { x: 0.18, y: 0.3, visibility: 0.95 };
  // 右臂高位屈肘拉弦至颌/肩附近
  pts[POSE_IDX.rightElbow] = { x: 0.72, y: 0.29, visibility: 0.95 };
  pts[POSE_IDX.rightWrist] = { x: 0.56, y: 0.24, visibility: 0.95 };
  // 模拟半身视频：踝关节出镜且出现折叠误检（伪锐角膝角），验证不会误触发深蹲
  pts[POSE_IDX.leftKnee] = { x: 0.45, y: 0.92, visibility: 0.55 };
  pts[POSE_IDX.rightKnee] = { x: 0.55, y: 0.93, visibility: 0.55 };
  pts[POSE_IDX.leftAnkle] = { x: 0.46, y: 0.78, visibility: 0.2 };
  pts[POSE_IDX.rightAnkle] = { x: 0.56, y: 0.8, visibility: 0.2 };
  return pts;
}

/** archery.mp4 约 6.55 s 的原始观测，远侧肘腕低于默认滤波门槛。 */
function occludedProfile(): PoseLandmark2D[] {
  const pts = basePose();
  pts[POSE_IDX.nose] = { x: 0.5594, y: 0.2526, visibility: 0.9795 };
  pts[POSE_IDX.leftShoulder] = { x: 0.5227, y: 0.325, visibility: 0.9965 };
  pts[POSE_IDX.rightShoulder] = { x: 0.4976, y: 0.3186, visibility: 0.9958 };
  pts[POSE_IDX.leftElbow] = { x: 0.5794, y: 0.3448, visibility: 0.2776 };
  pts[POSE_IDX.rightElbow] = { x: 0.5748, y: 0.3388, visibility: 0.8706 };
  pts[POSE_IDX.leftWrist] = { x: 0.565, y: 0.3349, visibility: 0.1768 };
  pts[POSE_IDX.rightWrist] = { x: 0.5655, y: 0.285, visibility: 0.6536 };
  pts[POSE_IDX.leftHip] = { x: 0.5171, y: 0.634, visibility: 0.9996 };
  pts[POSE_IDX.rightHip] = { x: 0.4889, y: 0.6438, visibility: 0.9994 };
  return pts;
}

/** 确定性伪随机（-1~1），保证测试可复现 */
function detNoise(seed: number): number {
  const s = Math.sin(seed * 12.9898) * 43758.5453;
  return (s - Math.floor(s)) * 2 - 1;
}

const SMOOTHER_OPTS = {
  enabled: true,
  processNoiseQ: 1e-6,
  measurementNoiseR: 1e-4,
  minVisibility: 0.5,
};

// =====================================================================
describe('OnlinePoseKalmanSmoother 在线骨骼卡尔曼去抖', () => {
  it('带噪坐标序列滤波后抖动 RMS 明显降低', () => {
    const smoother = new OnlinePoseKalmanSmoother();
    let last = smoother.update(basePose(), SMOOTHER_OPTS);
    // 连续 60 帧：线性漂移 + 确定性噪声（抖动统计窗口取最近 30 帧，已收敛）
    for (let k = 1; k < 60; k++) {
      const frame = basePose().map((p, i) => ({
        x: p.x + 0.0005 * k + detNoise(i * 31 + k) * 0.008,
        y: p.y + detNoise(i * 57 + k + 100) * 0.008,
        visibility: 0.95,
      }));
      last = smoother.update(frame, SMOOTHER_OPTS);
    }
    expect(last.rawJitterRms).toBeGreaterThan(0);
    expect(last.smoothedJitterRms).toBeLessThan(last.rawJitterRms);
    expect(last.jitterReductionPct).toBeGreaterThan(20);
  });

  it('低可见度帧仅执行 Predict 外推，不会跳零', () => {
    const smoother = new OnlinePoseKalmanSmoother();
    for (let k = 0; k < 10; k++) smoother.update(basePose(), SMOOTHER_OPTS);

    const frame = basePose();
    frame[POSE_IDX.leftWrist] = { x: 0.39, y: 0.54, visibility: 0.1 };
    const res = smoother.update(frame, SMOOTHER_OPTS);
    const pt = res.points[POSE_IDX.leftWrist];

    expect(pt.extrapolated).toBe(true);
    expect(pt.x).toBeGreaterThan(0.2);
    expect(pt.y).toBeGreaterThan(0.2);
    // 外推位置应贴近上一帧位置，而非被错误拉向 0
    expect(Math.abs(pt.x - 0.39)).toBeLessThan(0.02);
    expect(Math.abs(pt.y - 0.54)).toBeLessThan(0.02);
  });

  it('enabled=false 时原样透传原始点', () => {
    const smoother = new OnlinePoseKalmanSmoother();
    const frame = basePose();
    const res = smoother.update(frame, { ...SMOOTHER_OPTS, enabled: false });
    res.points.forEach((p, i) => {
      expect(p.x).toBe(frame[i].x);
      expect(p.y).toBe(frame[i].y);
      expect(p.extrapolated).toBe(false);
    });
  });

  it('reset() 后滤波器重新贴合首个观测', () => {
    const smoother = new OnlinePoseKalmanSmoother();
    for (let k = 0; k < 10; k++) smoother.update(basePose(), SMOOTHER_OPTS);
    smoother.reset();
    const frame = basePose();
    frame[POSE_IDX.nose] = { x: 0.3, y: 0.2, visibility: 0.95 };
    const res = smoother.update(frame, SMOOTHER_OPTS);
    expect(res.points[POSE_IDX.nose].x).toBeCloseTo(0.3, 6);
    expect(res.points[POSE_IDX.nose].y).toBeCloseTo(0.2, 6);
  });

  it('未检测到人体时不输出 (0,0) 占位点，且连续丢检超限后清空幽灵骨架', () => {
    const smoother = new OnlinePoseKalmanSmoother();
    expect(smoother.update([], SMOOTHER_OPTS).points).toEqual([]);

    // 建立向右运动速度
    for (let k = 0; k < 12; k++) {
      const moving = basePose().map((p) => ({ ...p, x: p.x + k * 0.015 }));
      smoother.update(moving, SMOOTHER_OPTS);
    }

    // 连续丢检期间短时保活不越界，超限后清空不再飞出屏幕
    let last = smoother.update([], SMOOTHER_OPTS);
    expect(last.points).toHaveLength(33);
    for (let k = 0; k < 6; k++) {
      last = smoother.update([], SMOOTHER_OPTS);
      for (const pt of last.points) {
        if (pt.valid !== false) {
          expect(pt.x).toBeGreaterThanOrEqual(-0.08);
          expect(pt.x).toBeLessThanOrEqual(1.08);
        }
      }
    }
    expect(last.points).toEqual([]);
  });

  it('多人切换发生位置跳变时自动重置滤波器，避免旧目标低可见度关节跨屏残留', () => {
    const smoother = new OnlinePoseKalmanSmoother();
    const leftPerson = basePose().map((p) => ({ ...p, x: p.x - 0.28 }));
    for (let k = 0; k < 10; k++) smoother.update(leftPerson, SMOOTHER_OPTS);

    const rightPerson = basePose().map((p) => ({ ...p, x: p.x + 0.28 }));
    rightPerson[POSE_IDX.leftWrist] = { x: 0.67, y: 0.54, visibility: 0.1 };
    const res = smoother.update(rightPerson, SMOOTHER_OPTS);

    // 核心点立即贴合新目标，不被拖在两个行人之间
    expect(res.points[POSE_IDX.nose].x).toBeCloseTo(rightPerson[POSE_IDX.nose].x, 4);
    expect(res.points[POSE_IDX.leftShoulder].valid).toBe(true);
    // 新目标上不可见的手腕不应沿用旧行人在左侧的坐标
    expect(res.points[POSE_IDX.leftWrist].valid).toBe(false);
  });

  it('单点连续低可见度超过保活帧数后标记无效，避免滞留旧位置拉出长线', () => {
    const smoother = new OnlinePoseKalmanSmoother();
    for (let k = 0; k < 8; k++) smoother.update(basePose(), SMOOTHER_OPTS);

    let last = smoother.update(basePose(), SMOOTHER_OPTS);
    for (let k = 1; k <= 8; k++) {
      const frame = basePose().map((p) => ({ ...p, x: p.x + k * 0.01 }));
      frame[POSE_IDX.leftWrist] = { x: frame[POSE_IDX.leftWrist].x, y: 0.54, visibility: 0.1 };
      last = smoother.update(frame, SMOOTHER_OPTS);
      if (k === 1) expect(last.points[POSE_IDX.leftWrist].valid).toBe(true);
    }
    expect(last.points[POSE_IDX.leftWrist].valid).toBe(false);
  });

  it('关闭卡尔曼去抖再重新开启时，重新贴合当前位置不从陈旧状态回弹', () => {
    const smoother = new OnlinePoseKalmanSmoother();
    for (let k = 0; k < 8; k++) smoother.update(basePose(), SMOOTHER_OPTS);

    const moved = basePose().map((p) => ({ ...p, x: p.x + 0.08 }));
    smoother.update(moved, { ...SMOOTHER_OPTS, enabled: false });

    const resumed = smoother.update(moved, SMOOTHER_OPTS);
    expect(resumed.points[POSE_IDX.nose].x).toBeCloseTo(moved[POSE_IDX.nose].x, 5);
  });
});

// =====================================================================
describe('extractPoseGeometry 骨骼几何特征', () => {
  it('正确计算躯干尺度、肩宽与肘角', () => {
    const g = extractPoseGeometry(basePose());
    expect(g.valid).toBe(true);
    // 肩中点 (0.5,0.30) 到髋中点 (0.5,0.55) 距离 = 0.25
    expect(g.torsoScale).toBeCloseTo(0.25, 5);
    // 左右肩距离 = 0.16
    expect(g.shoulderWidth).toBeCloseTo(0.16, 5);
    // 自然站立时手臂近似伸直，肘角应大于 150°
    expect(g.leftElbowDeg).toBeGreaterThan(150);
    expect(g.rightElbowDeg).toBeGreaterThan(150);
    // 自然站立时腿部伸直，膝角应大于 170°
    expect(g.leftKneeDeg).toBeGreaterThan(170);
    expect(g.rightKneeDeg).toBeGreaterThan(170);
    // 双腕低于肩部
    expect(g.leftWristAboveShoulder).toBeLessThan(0);
    expect(g.rightWristAboveShoulder).toBeLessThan(0);
  });

  it('关键点缺失时返回 valid=false 的安全默认值', () => {
    const g = extractPoseGeometry([]);
    expect(g.valid).toBe(false);
    expect(g.torsoScale).toBeGreaterThan(0);
  });
});

// =====================================================================
describe('OnlineActionRecognizer 在线动作识别', () => {
  it('准确识别举双手 hands_up', () => {
    const rec = new OnlineActionRecognizer();
    let res = rec.update(handsUpPose());
    for (let k = 0; k < 12; k++) res = rec.update(handsUpPose());
    expect(res.smoothedAction).toBe('hands_up');
    expect(res.labelCn).toBe('举双手');
    expect(res.scores.hands_up).toBeGreaterThan(0.5);
    expect(res.reason).toContain('举双手');
  });

  it('准确识别双臂平举 t_pose', () => {
    const rec = new OnlineActionRecognizer();
    let res = rec.update(tPosePose());
    for (let k = 0; k < 12; k++) res = rec.update(tPosePose());
    expect(res.smoothedAction).toBe('t_pose');
    expect(res.angles.leftElbowDeg).toBeGreaterThanOrEqual(145);
    expect(res.angles.rightElbowDeg).toBeGreaterThanOrEqual(145);
    expect(res.reason).toContain('双臂平举');
  });

  it('准确识别拉弓射箭 archery，且踝部出镜/折叠误检不会误判为深蹲', () => {
    const rec = new OnlineActionRecognizer();
    let res = rec.update(archeryPose());
    for (let k = 0; k < 12; k++) res = rec.update(archeryPose());
    expect(res.smoothedAction).toBe('archery');
    expect(res.labelCn).toBe('拉弓射箭');
    expect(res.smoothedScores.archery).toBeCloseTo(res.confidence, 6);
    expect(res.smoothedScores.archery).toBeGreaterThan(0.5);
    expect(res.counters.squat).toBe(0);
    expect(res.reason).toContain('拉弓射箭');
  });

  it('准确识别侧身纵深瞄准拉弓 archery（双肘透视缩短且垂腿伪膝角不误判深蹲）', () => {
    const rec = new OnlineActionRecognizer();
    const pts = basePose();
    // 侧身站位：肩宽明显收窄（0.06 / 0.25 = 0.24 <= 0.55）
    pts[POSE_IDX.leftShoulder] = { x: 0.48, y: 0.3, visibility: 0.95 };
    pts[POSE_IDX.rightShoulder] = { x: 0.54, y: 0.3, visibility: 0.95 };
    // 双臂均抬至肩/颌高度且在 2D 投影下呈锐角（模拟 archery.mp4 侧后机位）
    pts[POSE_IDX.leftElbow] = { x: 0.57, y: 0.27, visibility: 0.9 };
    pts[POSE_IDX.leftWrist] = { x: 0.52, y: 0.23, visibility: 0.85 };
    pts[POSE_IDX.rightElbow] = { x: 0.62, y: 0.28, visibility: 0.95 };
    pts[POSE_IDX.rightWrist] = { x: 0.55, y: 0.24, visibility: 0.95 };
    // 模拟箭筒干扰导致单腿出现 120° 伪膝角，但大腿几乎垂直下垂（非深蹲）
    pts[POSE_IDX.leftHip] = { x: 0.49, y: 0.55, visibility: 0.9 };
    pts[POSE_IDX.rightHip] = { x: 0.53, y: 0.55, visibility: 0.9 };
    pts[POSE_IDX.leftKnee] = { x: 0.49, y: 0.74, visibility: 0.45 };
    pts[POSE_IDX.leftAnkle] = { x: 0.49, y: 0.92, visibility: 0.2 };
    pts[POSE_IDX.rightKnee] = { x: 0.53, y: 0.74, visibility: 0.85 };
    pts[POSE_IDX.rightAnkle] = { x: 0.43, y: 0.88, visibility: 0.85 };

    let res = rec.update(pts);
    for (let k = 0; k < 12; k++) res = rec.update(pts);
    expect(res.smoothedAction).toBe('archery');
    expect(res.labelCn).toBe('拉弓射箭');
    expect(res.counters.squat).toBe(0);
    expect(res.reason).toContain('拉弓射箭');
  });

  it('两人出镜时优先分析中央人物，检测顺序变化不切换主体', () => {
    const center = occludedProfile();
    const other = basePose().map(p => ({ ...p, x: p.x - 0.25 }));
    expect(selectPrimaryPose([other, center])).toBe(center);
    expect(selectPrimaryPose([center, other])).toBe(center);
    expect(selectPrimaryPose([other])).toBe(other);
    expect(selectPrimaryPose([])).toEqual([]);
  });

  it('selectPrimaryPose 过滤全低可见度噪声候选并支持跨帧位置连续锚定', () => {
    const ghost = basePose().map((p) => ({ ...p, visibility: 0.1 }));
    expect(selectPrimaryPose([ghost])).toEqual([]);

    const center = basePose();
    const left = basePose().map((p) => ({ ...p, x: p.x - 0.24 }));
    // 提供左侧行人上一帧锚点时，保持连续跟踪左侧行人，不向中央跳变
    expect(selectPrimaryPose([center, left], { previousCenter: { x: 0.27, y: 0.3 } })).toBe(left);
  });

  it('未检测到人体时输出清晰无姿态状态而不计入误动作', () => {
    const rec = new OnlineActionRecognizer();
    const res = rec.update([]);
    expect(res.hasPose).toBe(false);
    expect(res.labelCn).toBe('未检测到人体');
    expect(res.confidence).toBe(0);
  });

  it('目标切换 poseSwitched=true 时清空时序滑窗防误判但保留已有累计计数', () => {
    const rec = new OnlineActionRecognizer();
    for (let k = 0; k < 8; k++) rec.update(handsUpPose());
    for (let k = 0; k < 8; k++) rec.update(basePose());
    expect(rec.update(basePose()).counters.handsUp).toBe(1);

    // 正在举双手半途发生目标切换，新目标处于站立态时平滑判定应立即回到站立且保留计数 1
    for (let k = 0; k < 6; k++) rec.update(handsUpPose(), 0, { raw: handsUpPose(), timeMs: 1000 + k * 33 });
    const switched = rec.update(basePose(), 0, {
      raw: basePose(),
      timeMs: 1300,
      poseSwitched: true,
    });
    expect(switched.smoothedAction).toBe('standing');
    expect(switched.counters.handsUp).toBe(1);
  });

  it.each([false, true])('侧身遮挡使用多帧原始观测，避免误计挥手，左右互换 %s', (swap) => {
    const rec = new OnlineActionRecognizer();
    const smoother = new OnlinePoseKalmanSmoother();
    for (let i = 0; i < 10; i++) smoother.update(basePose(), SMOOTHER_OPTS);
    const frames = Array.from({ length: 20 }, (_, i) => {
      const raw = occludedProfile();
      raw[POSE_IDX.rightWrist].x += 0.025 * Math.sin(i * Math.PI / 4);
      if (swap) {
        for (const j of [11, 13, 15, 23]) [raw[j], raw[j + 1]] = [raw[j + 1], raw[j]];
      }
      const smoothed = smoother.update(raw, SMOOTHER_OPTS);
      return rec.update(smoothed.points, 0, { raw, timeMs: 33 * i });
    });
    expect(frames[1].rawAction).not.toBe('archery');
    expect(frames[2].rawAction).toBe('archery');
    expect(frames[19].labelCn).toBe('拉弓射箭');
    expect(frames[19].reason).toContain('可见度低');
    expect(frames[19].counters.wave).toBe(0);
    expect(rec.update(basePose(), 0, { raw: basePose(), timeMs: 0 }).smoothedAction).toBe('standing');
  });

  it('两腕均不可见、远侧手臂下垂或关节丢失时不使用遮挡补判', () => {
    const hidden = occludedProfile();
    hidden[POSE_IDX.rightWrist].visibility = 0.25;
    const down = occludedProfile();
    down[POSE_IDX.leftWrist].y = 0.62;
    const lost = occludedProfile();
    lost[POSE_IDX.leftElbow].visibility = 0;
    for (const raw of [hidden, down, lost, []]) {
      const rec = new OnlineActionRecognizer();
      for (let i = 0; i < 15; i++) {
        expect(rec.update(occludedProfile(), 0, { raw, timeMs: i * 40 }).rawAction).not.toBe('archery');
      }
    }
  });

  it('深度遮挡只能短暂延续已确认姿态，手臂放下后立即停止补判', () => {
    const rec = new OnlineActionRecognizer();
    const raw = occludedProfile();
    raw[POSE_IDX.rightWrist].visibility = 0.91;
    const step = (timeMs: number, visibility: number) => {
      raw[POSE_IDX.leftWrist].visibility = visibility;
      return rec.update(raw, 0, { raw, timeMs }).rawAction;
    };
    for (const t of [0, 50, 100, 150]) expect(step(t, 0.05)).not.toBe('archery');
    for (const t of [200, 250, 300]) step(t, 0.2);
    expect(step(400, 0.05)).toBe('archery');
    expect(step(900, 0.05)).toBe('archery');
    expect(step(1000, 0.05)).not.toBe('archery');
    for (const t of [1100, 1150, 1200]) step(t, 0.2);
    raw[POSE_IDX.rightWrist].y = 0.6;
    expect(step(1250, 0.05)).not.toBe('archery');
  });

  it('相隔太久或重置前的姿态不参与遮挡判定', () => {
    const rec = new OnlineActionRecognizer();
    const raw = occludedProfile();
    const step = (timeMs: number) => rec.update(raw, 0, { raw, timeMs }).rawAction;
    for (const t of [0, 30, 600, 630]) expect(step(t)).not.toBe('archery');
    rec.reset();
    expect(step(660)).not.toBe('archery');
  });

  it('半身站立时踝关节低可见度或伪折叠膝角不会误触发深蹲', () => {
    const rec = new OnlineActionRecognizer();
    const croppedStanding = basePose();
    // 膝关节略可见但踝关节低可见度且上折，形成 16° 级别的伪膝角
    croppedStanding[POSE_IDX.leftKnee] = { x: 0.45, y: 0.9, visibility: 0.6 };
    croppedStanding[POSE_IDX.rightKnee] = { x: 0.55, y: 0.9, visibility: 0.6 };
    croppedStanding[POSE_IDX.leftAnkle] = { x: 0.47, y: 0.75, visibility: 0.25 };
    croppedStanding[POSE_IDX.rightAnkle] = { x: 0.53, y: 0.76, visibility: 0.25 };
    let res = rec.update(croppedStanding);
    for (let k = 0; k < 15; k++) res = rec.update(croppedStanding);
    expect(res.smoothedAction).toBe('standing');
    expect(res.counters.squat).toBe(0);
  });

  it('准确识别深蹲 squat，且下蹲→起立后计数 +1', () => {
    const rec = new OnlineActionRecognizer();
    for (let k = 0; k < 12; k++) rec.update(basePose());
    let res = rec.update(squatPose());
    for (let k = 0; k < 12; k++) res = rec.update(squatPose());
    expect(res.smoothedAction).toBe('squat');
    expect(res.counters.squat).toBe(0);

    // 起立回到站立态，滞后计数器完成一次完整深蹲
    for (let k = 0; k < 12; k++) res = rec.update(basePose());
    expect(res.smoothedAction).toBe('standing');
    expect(res.counters.squat).toBe(1);
  });

  it.each(['left', 'right'] as const)('摄像头去抖开启时识别肩高附近的小幅挥手 %s', (side) => {
    const rec = new OnlineActionRecognizer();
    const smoother = new OnlinePoseKalmanSmoother();
    const run = (frame: number) => {
      const raw = basePose();
      if (frame >= 15 && frame < 50) {
        const wrist = raw[POSE_IDX[`${side}Wrist`]];
        wrist.x += 0.025 * Math.sin((frame - 15) * Math.PI / 12);
        wrist.y = 0.31;
      }
      const pose = smoother.update(raw, {
        enabled: true, processNoiseQ: 1e-6, measurementNoiseR: 1e-4, minVisibility: 0.5,
      });
      return rec.update(pose.points, pose.jitterReductionPct, { raw, timeMs: frame * 1000 / 30 });
    };
    const results = Array.from({ length: 70 }, (_, i) => run(i));
    expect(results[45].smoothedAction).toBe('waving');
    expect(results[49].counters.wave).toBe(1);
    expect(results[69].smoothedAction).toBe('standing');
  });

  it.each([0.2, 0.95])('近景坐姿只转动手掌，另一侧肩可见度为 %s', (visibility) => {
    const rec = new OnlineActionRecognizer();
    const pose = basePose();
    for (const p of pose) p.visibility = 0.1;
    pose[0] = { x: 0.35, y: 0.87, visibility: 1 };
    pose[11] = { x: 0.08, y: 0.99, visibility };
    pose[12] = { x: 0.66, y: 0.93, visibility: 0.95 };
    pose[16] = { x: 0.76, y: 0.74, visibility: 0.95 };
    const frames = Array.from({ length: 90 }, (_, i) => {
      const tilt = i < 25 ? 0 : 0.037 * Math.sin((i - 25) * Math.PI / 20);
      pose[18] = { x: 0.73 + tilt, y: 0.61, visibility: 0.92 };
      pose[20] = { x: 0.69 + tilt, y: 0.56, visibility: 0.93 };
      return rec.update(pose, 0, { raw: pose, timeMs: i * 1000 / 74 });
    });
    expect(frames[80].smoothedAction).toBe('waving');
    expect(frames[89].counters.wave).toBe(1);
    expect(frames[24].labelCn).toBe('未识别到动作');
    expect(frames[24].reason).not.toContain('站立');
  });

  it('手腕基本不动时可通过食指摆动识别挥手', () => {
    const rec = new OnlineActionRecognizer();
    for (let i = 0; i < 30; i++) {
      const pose = wavingPose(0);
      pose[20] = { x: 0.62 + 0.035 * Math.sin(i * Math.PI / 6), y: 0.08, visibility: 0.9 };
      const result = rec.update(pose);
      if (i === 29) expect(result.smoothedAction).toBe('waving');
    }
  });

  it('静态举手、整体平移、微抖和低可见度摆动均不计为挥手', () => {
    const rec = new OnlineActionRecognizer();
    for (let i = 0; i < 60; i++) {
      const pose = wavingPose(0);
      const dx = Math.sin(i * Math.PI / 4);
      if (i >= 15) for (const point of pose) point.x += dx * 0.07;
      pose[16].x += i === 24 ? 0.09 : 0.003 * dx;
      if (i >= 40) {
        pose[16].visibility = 0.1;
        pose[16].x += dx * 0.08;
      }
      expect(rec.update(pose).rawAction).not.toBe('waving');
    }
  });

  it('准确识别挥手 waving（手腕横向周期摆动）', () => {
    const rec = new OnlineActionRecognizer();
    let res = rec.update(wavingPose(0));
    for (let k = 1; k < 30; k++) res = rec.update(wavingPose((k * Math.PI) / 4));
    expect(res.smoothedAction).toBe('waving');
    expect(res.labelCn).toBe('挥手打招呼');
    expect(res.counters.wave).toBeGreaterThanOrEqual(1);
  });

  it('未触发任何门限时判定为自然站立 standing', () => {
    const rec = new OnlineActionRecognizer();
    let res = rec.update(basePose());
    for (let k = 0; k < 12; k++) res = rec.update(basePose());
    expect(res.smoothedAction).toBe('standing');
    expect(res.rawAction).toBe('standing');
    expect(res.counters).toEqual({ squat: 0, handsUp: 0, wave: 0 });
  });

  it('resetCounters() 清零计数并保留滑窗（瞬时判定立即生效）', () => {
    const rec = new OnlineActionRecognizer();
    for (let k = 0; k < 8; k++) rec.update(handsUpPose());
    for (let k = 0; k < 8; k++) rec.update(basePose());
    expect(rec.update(basePose()).counters.handsUp).toBe(1);

    rec.resetCounters();
    const res = rec.update(handsUpPose());
    // 计数器立即清零
    expect(res.counters).toEqual({ squat: 0, handsUp: 0, wave: 0 });
    // 滑窗保留，因此瞬时判定立即为举双手，平滑判定需随新帧累积才切换
    expect(res.rawAction).toBe('hands_up');
    expect(res.scores.hands_up).toBeGreaterThan(0.5);
  });

  it('16:9 宽屏下按画幅宽高比校正角度，真实 120° 侧身深蹲不漏检且单手高举不误判射箭', () => {
    const ar = 16 / 9;
    // 构造 16:9 画面中真实 120° 屈膝的侧身深蹲：大腿相对水平倾角 30°（Δx_px/H = 0.866*L, Δy/H = 0.5*L）
    const squat16x9 = basePose();
    const L = 0.2;
    const kneeDx = (L * Math.cos(Math.PI / 6)) / ar;
    const kneeDy = L * Math.sin(Math.PI / 6);
    squat16x9[POSE_IDX.leftHip] = { x: 0.48, y: 0.52, visibility: 0.95 };
    squat16x9[POSE_IDX.rightHip] = { x: 0.52, y: 0.52, visibility: 0.95 };
    squat16x9[POSE_IDX.leftKnee] = { x: 0.48 + kneeDx, y: 0.52 + kneeDy, visibility: 0.95 };
    squat16x9[POSE_IDX.rightKnee] = { x: 0.52 + kneeDx, y: 0.52 + kneeDy, visibility: 0.95 };
    squat16x9[POSE_IDX.leftAnkle] = { x: 0.48 + kneeDx, y: 0.52 + kneeDy + L, visibility: 0.95 };
    squat16x9[POSE_IDX.rightAnkle] = { x: 0.52 + kneeDx, y: 0.52 + kneeDy + L, visibility: 0.95 };

    // 未校正时会被误拉大到 ~135.8°；校正后精确回到 120°
    expect(extractPoseGeometry(squat16x9, 1).leftKneeDeg).toBeGreaterThan(133);
    expect(extractPoseGeometry(squat16x9, ar).leftKneeDeg).toBeCloseTo(120, 1);

    const rec = new OnlineActionRecognizer();
    let res = rec.update(squat16x9, 0, { raw: squat16x9, timeMs: 0, aspectRatio: ar });
    for (let k = 1; k <= 12; k++) {
      res = rec.update(squat16x9, 0, { raw: squat16x9, timeMs: k * 33, aspectRatio: ar });
    }
    expect(res.smoothedAction).toBe('squat');
    expect(res.legValid).toEqual({ left: true, right: true });

    // 正面 16:9 单臂高举纸牌、另一臂微弯于胸前，不应误判为拉弓射箭
    const signHold = basePose();
    signHold[POSE_IDX.leftShoulder] = { x: 0.45, y: 0.3, visibility: 0.95 };
    signHold[POSE_IDX.rightShoulder] = { x: 0.55, y: 0.3, visibility: 0.95 };
    signHold[POSE_IDX.leftElbow] = { x: 0.4, y: 0.16, visibility: 0.95 };
    signHold[POSE_IDX.leftWrist] = { x: 0.36, y: 0.04, visibility: 0.95 }; // 远高于头顶
    signHold[POSE_IDX.rightElbow] = { x: 0.58, y: 0.38, visibility: 0.95 };
    signHold[POSE_IDX.rightWrist] = { x: 0.53, y: 0.34, visibility: 0.95 };
    const rec2 = new OnlineActionRecognizer();
    let signRes = rec2.update(signHold, 0, { raw: signHold, timeMs: 0, aspectRatio: ar });
    for (let k = 1; k <= 12; k++) {
      signRes = rec2.update(signHold, 0, { raw: signHold, timeMs: k * 33, aspectRatio: ar });
    }
    expect(signRes.smoothedAction).not.toBe('archery');
  });

  it('坐姿近景（无髋部入镜）也能稳定识别举双手并计数，且支持双臂平举', () => {
    const stripHips = (pts: PoseLandmark2D[]) => {
      const next = pts.map((p) => ({ ...p }));
      for (const idx of [POSE_IDX.leftHip, POSE_IDX.rightHip, POSE_IDX.leftKnee, POSE_IDX.rightKnee, POSE_IDX.leftAnkle, POSE_IDX.rightAnkle]) {
        next[idx] = { x: 0.5, y: 1.25, visibility: 0.05 };
      }
      return next;
    };
    const smoother = new OnlinePoseKalmanSmoother();
    const rec = new OnlineActionRecognizer();

    const seatedHandsUp = stripHips(handsUpPose());
    const seatedBase = stripHips(basePose());
    const seatedTPose = stripHips(tPosePose());

    let res = rec.update(smoother.update(seatedHandsUp, SMOOTHER_OPTS).points, 0, { raw: seatedHandsUp, timeMs: 0 });
    for (let k = 1; k <= 12; k++) {
      const sm = smoother.update(seatedHandsUp, SMOOTHER_OPTS);
      res = rec.update(sm.points, 0, { raw: seatedHandsUp, timeMs: k * 33 });
    }
    expect(res.smoothedAction).toBe('hands_up');
    expect(res.labelCn).toBe('举双手');

    for (let k = 13; k <= 24; k++) {
      const sm = smoother.update(seatedBase, SMOOTHER_OPTS);
      res = rec.update(sm.points, 0, { raw: seatedBase, timeMs: k * 33 });
    }
    expect(res.counters.handsUp).toBe(1);

    const recT = new OnlineActionRecognizer();
    const smootherT = new OnlinePoseKalmanSmoother();
    let resT = recT.update(smootherT.update(seatedTPose, SMOOTHER_OPTS).points, 0, { raw: seatedTPose, timeMs: 0 });
    for (let k = 1; k <= 12; k++) {
      const sm = smootherT.update(seatedTPose, SMOOTHER_OPTS);
      resT = recT.update(sm.points, 0, { raw: seatedTPose, timeMs: k * 33 });
    }
    expect(resT.smoothedAction).toBe('t_pose');
    expect(resT.labelCn).toBe('双臂平举 (T-Pose)');
  });

  it('正面深蹲（双膝前屈、大腿投影显著收缩）可准确识别并计数', () => {
    const frontSquat = basePose();
    // 正面对镜头下蹲：髋显著下沉靠近膝，膝略外展但 2D 投影膝角仍 > 140°
    frontSquat[POSE_IDX.leftHip] = { x: 0.45, y: 0.66, visibility: 0.95 };
    frontSquat[POSE_IDX.rightHip] = { x: 0.55, y: 0.66, visibility: 0.95 };
    frontSquat[POSE_IDX.leftKnee] = { x: 0.43, y: 0.73, visibility: 0.95 };
    frontSquat[POSE_IDX.rightKnee] = { x: 0.57, y: 0.73, visibility: 0.95 };
    frontSquat[POSE_IDX.leftAnkle] = { x: 0.45, y: 0.9, visibility: 0.95 };
    frontSquat[POSE_IDX.rightAnkle] = { x: 0.55, y: 0.9, visibility: 0.95 };

    const g = extractPoseGeometry(frontSquat);
    expect(g.leftKneeDeg).toBeGreaterThan(140);
    expect(g.leftThighDropRatio).toBeLessThan(0.35);

    const rec = new OnlineActionRecognizer();
    for (let k = 0; k < 6; k++) rec.update(basePose(), 0, { raw: basePose(), timeMs: k * 33 });
    let res = rec.update(frontSquat, 0, { raw: frontSquat, timeMs: 200 });
    for (let k = 1; k <= 12; k++) {
      res = rec.update(frontSquat, 0, { raw: frontSquat, timeMs: 200 + k * 33 });
    }
    expect(res.smoothedAction).toBe('squat');
    expect(res.reason).toContain('正面深蹲');

    for (let k = 1; k <= 12; k++) {
      res = rec.update(basePose(), 0, { raw: basePose(), timeMs: 700 + k * 33 });
    }
    expect(res.counters.squat).toBe(1);
  });

  it.each([30, 60])('开合跳 jumping_jack 在 %s FPS 时间窗下稳定识别且不误计举双手', (fps) => {
    const rec = new OnlineActionRecognizer();
    const dt = 1000 / fps;
    let sawJumpingJack = false;
    let last = rec.update(basePose(), 0, { raw: basePose(), timeMs: 0 });
    const totalFrames = Math.round(fps * 2.2);
    for (let k = 1; k <= totalFrames; k++) {
      const t = k * dt;
      // 周期约 0.8s 的标准开合跳：双腕大幅上下往复 + 躯干同步起伏
      const phase = (2 * Math.PI * t) / 800;
      const up = (1 - Math.cos(phase)) / 2; // 0 -> 1 -> 0
      const pts = basePose();
      const bounce = -0.04 * up;
      for (const p of pts) p.y += bounce;
      pts[POSE_IDX.leftWrist] = { x: 0.34 + 0.08 * up, y: 0.54 - 0.44 * up + bounce, visibility: 0.95 };
      pts[POSE_IDX.rightWrist] = { x: 0.66 - 0.08 * up, y: 0.54 - 0.44 * up + bounce, visibility: 0.95 };
      pts[POSE_IDX.leftElbow] = { x: 0.34, y: 0.42 - 0.22 * up + bounce, visibility: 0.95 };
      pts[POSE_IDX.rightElbow] = { x: 0.66, y: 0.42 - 0.22 * up + bounce, visibility: 0.95 };
      last = rec.update(pts, 0, { raw: pts, timeMs: t });
      if (last.smoothedAction === 'jumping_jack') sawJumpingJack = true;
    }
    expect(sawJumpingJack).toBe(true);
    expect(last.counters.handsUp).toBe(0);
  });
});

// =====================================================================
describe('OnlineDeepSortTracker 在线 DeepSORT 跟踪', () => {
  const box = (x: number): MotBox => [x, 100, x + 50, 200];
  const det = (x: number, cls = 'person', score = 0.9): LiveDetection => ({
    box: box(x),
    className: cls,
    score,
  });

  it('连续移动框保持同一 trackId 并转为 confirmed', () => {
    const tracker = new OnlineDeepSortTracker();
    let res = tracker.update([det(100)]);
    expect(res.tracks).toHaveLength(1);
    expect(res.tracks[0].state).toBe('tentative');

    for (let k = 1; k < 5; k++) res = tracker.update([det(100 + 2 * k)]);
    expect(res.tracks).toHaveLength(1);
    expect(res.tracks[0].trackId).toBe(1);
    expect(res.tracks[0].state).toBe('confirmed');
    expect(res.confirmedTracks).toHaveLength(1);
    expect(res.stats.totalCreated).toBe(1);
  });

  it('短暂消失 4 帧（< maxAge）进入 lost 并按速度外推，重现后保持原 trackId', () => {
    const tracker = new OnlineDeepSortTracker();
    // 先建立稳定速度（每帧 +4 px）
    for (let k = 0; k < 10; k++) tracker.update([det(100 + 4 * k)]);
    const beforeX = tracker.update([det(136)]).tracks[0].box[0];

    // 目标消失 4 帧
    let res = tracker.update([]);
    for (let k = 0; k < 3; k++) res = tracker.update([]);
    expect(res.tracks).toHaveLength(1);
    expect(res.tracks[0].state).toBe('lost');
    expect(res.lostTracks).toHaveLength(1);
    expect(res.tracks[0].missedFrames).toBe(4);
    // 丢失期间按速度继续向右外推
    expect(res.tracks[0].box[0]).toBeGreaterThan(beforeX);

    // 在外推位置重现，应重关联到原 ID
    res = tracker.update([{ box: res.tracks[0].box, className: 'person', score: 0.9 }]);
    expect(res.tracks).toHaveLength(1);
    expect(res.tracks[0].trackId).toBe(1);
    expect(res.tracks[0].state).toBe('confirmed');
    expect(res.tracks[0].missedFrames).toBe(0);
  });

  it('消失超过 maxAge 后淘汰，重新出现分配新 ID', () => {
    const tracker = new OnlineDeepSortTracker({ maxAge: 3 });
    for (let k = 0; k < 6; k++) tracker.update([det(100 + 2 * k)]);
    let res = tracker.update([]);
    for (let k = 0; k < 5; k++) res = tracker.update([]);
    expect(res.tracks).toHaveLength(0);

    res = tracker.update([det(150)]);
    expect(res.tracks).toHaveLength(1);
    expect(res.tracks[0].trackId).toBe(2);
    expect(res.stats.totalCreated).toBe(2);
  });

  it('调整 gateThreshold 能正确反映到 association.gatedPairs', () => {
    const tracker = new OnlineDeepSortTracker();
    tracker.update([det(100)]);
    tracker.update([det(102)]);

    // 严格门控：全部配对被拒
    tracker.setOptions({ gateThreshold: 0.001 });
    let res = tracker.update([det(104)]);
    expect(res.association.gatedPairs.length).toBeGreaterThan(0);
    expect(res.association.matches).toHaveLength(0);

    // 宽松门控：全部配对放行
    tracker.setOptions({ gateThreshold: 1 });
    res = tracker.update([det(106)]);
    expect(res.association.gatedPairs).toHaveLength(0);
    expect(res.association.matches).toHaveLength(1);
  });

  it('传入 RGBA 帧时复用 buildAppearanceDescriptor 提取 64 维外观特征', () => {
    const width = 320;
    const height = 240;
    const rgba = new Uint8ClampedArray(width * height * 4);
    for (let i = 0; i < rgba.length; i += 4) {
      rgba[i] = 200;
      rgba[i + 1] = 120;
      rgba[i + 2] = 60;
      rgba[i + 3] = 255;
    }
    const tracker = new OnlineDeepSortTracker();
    const res = tracker.update([det(100)], rgba, width, height);
    const feature = res.detections[0].feature;
    expect(feature).toBeDefined();
    expect(feature).toHaveLength(64);
    // 与直接调用 L1 引擎的结果一致，证明未重复造轮子
    const expected = buildAppearanceDescriptor(rgba, width, height, box(100), 4);
    expect(Array.from(feature!)).toEqual(expected);
  });

  it('reset() 清空轨迹并重新从 ID 1 编号', () => {
    const tracker = new OnlineDeepSortTracker();
    for (let k = 0; k < 4; k++) tracker.update([det(100 + k)]);
    tracker.reset();
    const res = tracker.update([det(100)]);
    expect(res.tracks[0].trackId).toBe(1);
    expect(res.stats.totalCreated).toBe(1);
  });

  it('过滤非法或零面积检测框，并提前淘汰移出画布边界的 lost 保活轨迹', () => {
    const tracker = new OnlineDeepSortTracker({ maxAge: 20 });
    const bad = tracker.update([
      { box: [Number.NaN, 10, 50, 50], className: 'person', score: 0.9 },
      { box: [20, 20, 20, 60], className: 'person', score: 0.9 },
    ]);
    expect(bad.tracks).toHaveLength(0);

    // 目标靠近右边界并快速向右移动离开 320×240 画布
    for (let k = 0; k < 6; k++) {
      tracker.update([{ box: [240 + k * 14, 80, 280 + k * 14, 160], className: 'person', score: 0.9 }], undefined, 320, 240);
    }
    let res = tracker.update([], undefined, 320, 240);
    for (let k = 0; k < 5; k++) {
      res = tracker.update([], undefined, 320, 240);
    }
    // 远低于 maxAge=20 但框已完全飞出右边界，应被提前淘汰
    expect(res.tracks).toHaveLength(0);
  });
});

// =====================================================================
describe('MediaPipe 视频时间戳单调保护', () => {
  it('nextVideoTimestamp() 严格单调递增', () => {
    let prev = 0;
    for (let i = 0; i < 200; i++) {
      const ts = nextVideoTimestamp();
      expect(ts).toBeGreaterThan(prev);
      prev = ts;
    }
    // 同一毫秒内连续调用也必须递增
    const a = nextVideoTimestamp();
    const b = nextVideoTimestamp();
    expect(b).toBeGreaterThan(a);
  });
});
