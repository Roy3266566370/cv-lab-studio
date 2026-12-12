import { useLabJson } from '../../components/workbench/useLabResource';
import React, { useEffect, useMemo, useRef, useState } from 'react';
import { AlgorithmWorkbench } from '../../components/workbench/AlgorithmWorkbench';
import { AlgorithmFlowchartPanel } from '../../components/workbench/AlgorithmFlowchartPanel';
import { CanvasViewport } from '../../components/workbench/CanvasViewport';
import { FormulaCodeCard, type LiveSubstitutionBlock } from '../../components/workbench/FormulaCodeCard';
import { MetricChart } from '../../components/charts/MetricChart';
import { ProcessFlowStrip } from '../../components/workbench/ProcessFlowStrip';
import { ScenarioPresetBar } from '../../components/workbench/ScenarioPresetBar';
import { SubStepScrubber } from '../../components/workbench/SubStepScrubber';
import {
  computeTraceRmse,
  filterBodyJointTrajectory,
  generateNoisy2DTrack,
  runKalman2DTrace,
  type BodyJointFrame,
} from '../../core/algorithms/kalman';
import { resolveAssetUrl } from '../../core/assetLoader';
import type { PipelineStep } from '../../core/types';
import { KALMAN_FLOWCHART } from './flowcharts';

interface KalmanAsset {
  note: string;
  width: number;
  height: number;
  fps: number;
  jointNames: string[];
  edges: Array<[number, number]>;
  keyframeUrls: Array<{ frame: number; url: string; width: number; height: number }>;
  frames: BodyJointFrame[];
}

const SANDBOX_W = 560;
const SANDBOX_H = 340;
const JOINT_CANVAS_W = 640;
const JOINT_CANVAS_H = 400;
const TRACK_LENGTH = 120;
const DROPOUT_START = 50;
const DROPOUT_END = 61;

const STEPS: PipelineStep[] = [
  {
    id: 'kf-predict',
    title: '状态预测与不确定性膨胀 (Predict)',
    summary: '用状态转移矩阵 F 把上一帧状态外推到当前帧，先验协方差随过程噪声 Q 一起膨胀',
    formulaTitle: '卡尔曼预测步',
    formulaLatex:
      '\\hat{x}_{k|k-1} = F \\hat{x}_{k-1|k-1} ,  P_{k|k-1} = F P_{k-1|k-1} F^{\\top} + Q',
    takeaway: '没有观测时椭圆也会变大——这就是「不确定性膨胀」',
  },
  {
    id: 'kf-update',
    title: '卡尔曼增益与观测更新 (Update)',
    summary: '卡尔曼增益 K 在「相信模型预测」与「相信带噪观测」之间动态加权，可逐帧回放看 K 的数值',
    formulaTitle: '卡尔曼更新步',
    formulaLatex:
      'S_k = H P_{k|k-1} H^{\\top} + R ,  K_k = P_{k|k-1} H^{\\top} S_k^{-1} ,  \\hat{x}_{k|k} = \\hat{x}_{k|k-1} + K_k (z_k - H \\hat{x}_{k|k-1})',
    pseudoCode: [
      'x_pred = F @ x ;  P_pred = F @ P @ F.T + Q',
      'if measurement is None: x, P = x_pred, P_pred   // 丢帧只预测',
      'S = H @ P_pred @ H.T + R ;  K = P_pred @ H.T @ inv(S)',
      'x = x_pred + K @ (z - H @ x_pred) ;  P = (I - K @ H) @ P_pred',
    ],
    highlightLines: [1, 2, 3],
    takeaway: 'R 大 → K 小 → 更信模型；R 小 → K 大 → 更信观测',
  },
  {
    id: 'kf-dropout',
    title: '遮挡丢帧惯性外推实验',
    summary: '一键开启「中间遮挡 12 帧」：红色观测点消失区间内蓝色协方差椭圆持续放大，目标重现瞬间迅速收敛',
    formulaTitle: '丢帧纯预测（协方差单调膨胀）',
    formulaLatex: '\\hat{x}_{k|k} = \\hat{x}_{k|k-1} ,  P_{k|k} = P_{k|k-1}  (z_k = \\varnothing)',
    takeaway: '遮挡越久椭圆越大；观测重现后椭圆在 1~2 帧内迅速收缩',
  },
  {
    id: 'kf-joints',
    title: '上机 7 实战：205 帧人体关节点去抖',
    summary:
      '加载真实 body_joint_kalman.json：红色虚线为原始抖动骨架，绿色实线为实时卡尔曼滤波骨架，琥珀环为低置信外推点',
    formulaTitle: '关节轨迹去抖与抖动 RMS',
    formulaLatex: 'Jitter = √( \\tfrac{1}{N} Σ_k ‖ p_{k+1} - 2 p_k + p_{k-1} ‖² )',
    takeaway: '拖动置信度阈值观察哪些帧被判定为丢观测，抖动 RMS 降幅随之变化',
  },
];

export const KalmanTrackingLab: React.FC = () => {
  const [step, setStep] = useState(2);
  const [asset, setAsset] = useState<KalmanAsset | null>(null);
  const [qLog, setQLog] = useState(0);
  const [rLog, setRLog] = useState(1.6);
  const [dropoutOn, setDropoutOn] = useState(true);
  const [frameIdx, setFrameIdx] = useState(30);
  const [playing, setPlaying] = useState(false);
  const [jointIdx, setJointIdx] = useState(9);
  const [confThresh, setConfThresh] = useState(0.15);
  const [speed, setSpeed] = useState(1);
  const [darkSlot, setDarkSlot] = useState(true);

  const sandboxRef = useRef<HTMLCanvasElement | null>(null);
  const jointRef = useRef<HTMLCanvasElement | null>(null);

  const assetNotice = useLabJson<KalmanAsset>('data/m6-video/body_joint_kalman.json', setAsset);

  const Q = Math.pow(10, qLog);
  const R = Math.pow(10, rLog);

  const track = useMemo(
    () =>
      generateNoisy2DTrack({
        length: TRACK_LENGTH,
        noiseStd: 6,
        dropoutStart: dropoutOn ? DROPOUT_START : undefined,
        dropoutEnd: dropoutOn ? DROPOUT_END : undefined,
        seed: 20261203,
      }),
    [dropoutOn],
  );

  const trace = useMemo(
    () => runKalman2DTrace(track.measurements, { dt: 1, processNoiseQ: Q, measurementNoiseR: R }),
    [track, Q, R],
  );

  const rmse = useMemo(() => computeTraceRmse(trace, track.groundTruth), [trace, track]);

  const isJointMode = step === 3;
  const totalFrames = isJointMode ? asset?.frames.length ?? 0 : TRACK_LENGTH;
  const safeFrame = Math.max(0, Math.min(frameIdx, Math.max(0, totalFrames - 1)));

  // 真实关节：17 个关节全部实时滤波，供画布绘制绿色骨架
  const jointFilters = useMemo(() => {
    if (!asset) return [];
    return asset.jointNames.map((_, j) =>
      filterBodyJointTrajectory(asset.frames, j, {
        processNoiseQ: Q,
        measurementNoiseR: R,
        confThreshold: confThresh,
      }),
    );
  }, [asset, Q, R, confThresh]);

  const selectedFilter = jointFilters[jointIdx] ?? null;

  const jointBounds = useMemo(() => {
    if (!asset) return { minX: 0, maxX: 1, minY: 0, maxY: 1 };
    let minX = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    let minY = Number.POSITIVE_INFINITY;
    let maxY = Number.NEGATIVE_INFINITY;
    for (const frame of asset.frames) {
      for (const row of frame) {
        if (row[3] !== 1) continue;
        minX = Math.min(minX, row[0]);
        maxX = Math.max(maxX, row[0]);
        minY = Math.min(minY, row[1]);
        maxY = Math.max(maxY, row[1]);
      }
    }
    if (!Number.isFinite(minX)) return { minX: 0, maxX: asset.width, minY: 0, maxY: asset.height };
    return { minX, maxX, minY, maxY };
  }, [asset]);

  // ------------------------------------------------------------------
  // 沙盒画布：真值 / 观测 / 预测 / 估计 / 协方差椭圆
  // ------------------------------------------------------------------
  useEffect(() => {
    if (isJointMode) return;
    const canvas = sandboxRef.current;
    if (!canvas) return;
    canvas.width = SANDBOX_W;
    canvas.height = SANDBOX_H;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;
    ctx.clearRect(0, 0, SANDBOX_W, SANDBOX_H);

    // 背景坐标网格
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
    ctx.lineWidth = 1;
    for (let x = 0; x <= SANDBOX_W; x += 40) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, SANDBOX_H);
      ctx.stroke();
    }
    for (let y = 0; y <= SANDBOX_H; y += 40) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(SANDBOX_W, y);
      ctx.stroke();
    }

    // 真值轨迹（灰）
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.8)';
    ctx.lineWidth = 1.4;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    track.groundTruth.forEach((p, i) => {
      if (i === 0) ctx.moveTo(p.x, p.y);
      else ctx.lineTo(p.x, p.y);
    });
    ctx.stroke();
    ctx.setLineDash([]);

    // 估计轨迹（绿）
    ctx.strokeStyle = '#059669';
    ctx.lineWidth = 2;
    ctx.beginPath();
    trace.records.forEach((rec, i) => {
      if (i === 0) ctx.moveTo(rec.est.x, rec.est.y);
      else ctx.lineTo(rec.est.x, rec.est.y);
    });
    ctx.stroke();

    // 观测点（红）
    for (const m of track.measurements) {
      if (!m) continue;
      ctx.beginPath();
      ctx.arc(m.x, m.y, 2.6, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(225, 29, 72, 0.85)';
      ctx.fill();
    }

    // 当前帧：协方差椭圆 + 预测点 + 估计点
    const rec = trace.records[safeFrame];
    if (rec) {
      ctx.save();
      ctx.translate(rec.est.x, rec.est.y);
      ctx.rotate(rec.covAngleRad);
      ctx.beginPath();
      ctx.ellipse(0, 0, Math.max(1, rec.covRadiusX), Math.max(1, rec.covRadiusY), 0, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(6, 182, 212, 0.16)';
      ctx.fill();
      ctx.strokeStyle = '#06B6D4';
      ctx.lineWidth = 1.6;
      ctx.stroke();
      ctx.restore();

      ctx.beginPath();
      ctx.arc(rec.pred.x, rec.pred.y, 4, 0, Math.PI * 2);
      ctx.fillStyle = '#38BDF8';
      ctx.fill();

      ctx.beginPath();
      ctx.arc(rec.est.x, rec.est.y, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = '#059669';
      ctx.fill();
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }
  }, [isJointMode, track, trace, safeFrame]);

  // ------------------------------------------------------------------
  // 真实关节骨架画布
  // ------------------------------------------------------------------
  useEffect(() => {
    if (!isJointMode) return;
    const canvas = jointRef.current;
    if (!canvas || !asset || jointFilters.length === 0) return;
    canvas.width = JOINT_CANVAS_W;
    canvas.height = JOINT_CANVAS_H;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;
    ctx.clearRect(0, 0, JOINT_CANVAS_W, JOINT_CANVAS_H);

    const pad = 28;
    const spanX = Math.max(1, jointBounds.maxX - jointBounds.minX);
    const spanY = Math.max(1, jointBounds.maxY - jointBounds.minY);
    const scale = Math.min((JOINT_CANVAS_W - pad * 2) / spanX, (JOINT_CANVAS_H - pad * 2) / spanY);
    const offX = (JOINT_CANVAS_W - spanX * scale) / 2 - jointBounds.minX * scale;
    const offY = (JOINT_CANVAS_H - spanY * scale) / 2 - jointBounds.minY * scale;
    const tx = (x: number) => x * scale + offX;
    const ty = (y: number) => y * scale + offY;

    const frame = asset.frames[safeFrame];
    if (!frame) return;

    // 原始骨架（红色虚线）
    ctx.save();
    ctx.strokeStyle = 'rgba(225, 29, 72, 0.85)';
    ctx.lineWidth = 1.6;
    ctx.setLineDash([5, 4]);
    for (const [a, b] of asset.edges) {
      const ka = frame[a];
      const kb = frame[b];
      if (!ka || !kb || ka[3] !== 1 || kb[3] !== 1) continue;
      ctx.beginPath();
      ctx.moveTo(tx(ka[0]), ty(ka[1]));
      ctx.lineTo(tx(kb[0]), ty(kb[1]));
      ctx.stroke();
    }
    ctx.restore();

    // 滤波骨架（绿色实线）
    ctx.strokeStyle = '#059669';
    ctx.lineWidth = 2.4;
    for (const [a, b] of asset.edges) {
      const fa = jointFilters[a]?.series[safeFrame];
      const fb = jointFilters[b]?.series[safeFrame];
      if (!fa || !fb) continue;
      ctx.beginPath();
      ctx.moveTo(tx(fa.estX), ty(fa.estY));
      ctx.lineTo(tx(fb.estX), ty(fb.estY));
      ctx.stroke();
    }

    // 关节圆点：原始红点 / 低置信外推琥珀环 / 选中关节白环
    frame.forEach((row, j) => {
      const f = jointFilters[j]?.series[safeFrame];
      if (!f) return;
      if (f.hasMeasurement) {
        ctx.beginPath();
        ctx.arc(tx(row[0]), ty(row[1]), 3, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(225, 29, 72, 0.9)';
        ctx.fill();
      } else {
        ctx.beginPath();
        ctx.arc(tx(f.estX), ty(f.estY), 6, 0, Math.PI * 2);
        ctx.strokeStyle = '#F59E0B';
        ctx.lineWidth = 2;
        ctx.stroke();
      }
      ctx.beginPath();
      ctx.arc(tx(f.estX), ty(f.estY), 3.4, 0, Math.PI * 2);
      ctx.fillStyle = '#059669';
      ctx.fill();
      if (j === jointIdx) {
        ctx.beginPath();
        ctx.arc(tx(f.estX), ty(f.estY), 8, 0, Math.PI * 2);
        ctx.strokeStyle = '#FFFFFF';
        ctx.lineWidth = 2;
        ctx.stroke();
      }
    });
  }, [isJointMode, asset, jointFilters, jointBounds, safeFrame, jointIdx]);

  const currentRecord = trace.records[safeFrame];

  const liveSubstitution = useMemo<LiveSubstitutionBlock | undefined>(() => {
    if (isJointMode) {
      const pt = selectedFilter?.series[safeFrame];
      if (!pt) return undefined;
      return {
        label: `关节「${asset?.jointNames[jointIdx] ?? ''}」第 ${safeFrame} 帧实时代入`,
        expression: `观测 (${pt.rawX.toFixed(1)}, ${pt.rawY.toFixed(1)}) · conf=${pt.conf.toFixed(3)} · 阈值=${confThresh.toFixed(2)}`,
        result: pt.hasMeasurement
          ? `滤波后 (${pt.estX.toFixed(1)}, ${pt.estY.toFixed(1)}) · K=(${pt.kalmanGainPos[0].toFixed(3)}, ${pt.kalmanGainPos[1].toFixed(3)})`
          : `丢观测 → 纯预测 (${pt.estX.toFixed(1)}, ${pt.estY.toFixed(1)})`,
        verdict: pt.hasMeasurement ? '有观测：执行 Update' : '丢观测：仅 Predict（琥珀环）',
        verdictTone: pt.hasMeasurement ? 'success' : 'neutral',
      };
    }
    if (!currentRecord) return undefined;
    return {
      label: `第 ${safeFrame} 帧实时代入（dt=1）`,
      expression: currentRecord.hasMeasurement
        ? `z=(${currentRecord.raw?.x.toFixed(1)}, ${currentRecord.raw?.y.toFixed(1)}) · 预测=(${currentRecord.pred.x.toFixed(1)}, ${currentRecord.pred.y.toFixed(1)})`
        : `z=∅（遮挡丢帧） · 预测=(${currentRecord.pred.x.toFixed(1)}, ${currentRecord.pred.y.toFixed(1)})`,
      result: `估计=(${currentRecord.est.x.toFixed(1)}, ${currentRecord.est.y.toFixed(1)}) · K_pos=(${currentRecord.kalmanGainPos[0].toFixed(3)}, ${currentRecord.kalmanGainPos[1].toFixed(3)})`,
      verdict: currentRecord.hasMeasurement
        ? `新息范数 ${currentRecord.innovationNorm.toFixed(2)} px · 2σ 椭圆 ${currentRecord.covRadiusX.toFixed(1)}×${currentRecord.covRadiusY.toFixed(1)}`
        : `无观测：协方差膨胀到 ${currentRecord.covRadiusX.toFixed(1)}×${currentRecord.covRadiusY.toFixed(1)}`,
      verdictTone: currentRecord.hasMeasurement ? 'success' : 'neutral',
    };
  }, [isJointMode, selectedFilter, safeFrame, asset, jointIdx, confThresh, currentRecord]);

  const xChartOption = useMemo(() => {
    if (!selectedFilter) return {};
    return {
      grid: { left: 44, right: 12, top: 20, bottom: 22 },
      tooltip: { trigger: 'axis' },
      legend: { top: 0, data: ['原始 X', '滤波 X'], textStyle: { fontSize: 10 } },
      xAxis: { type: 'category', data: selectedFilter.series.map((p) => p.step), axisLabel: { fontSize: 9 } },
      yAxis: { type: 'value', scale: true, axisLabel: { fontSize: 9 } },
      series: [
        {
          name: '原始 X',
          type: 'line',
          data: selectedFilter.series.map((p) => (p.hasMeasurement ? Number(p.rawX.toFixed(1)) : null)),
          showSymbol: false,
          lineStyle: { width: 1, type: 'dashed', color: '#E11D48' },
          itemStyle: { color: '#E11D48' },
        },
        {
          name: '滤波 X',
          type: 'line',
          data: selectedFilter.series.map((p) => Number(p.estX.toFixed(1))),
          showSymbol: false,
          lineStyle: { width: 1.8, color: '#059669' },
          itemStyle: { color: '#059669' },
        },
      ],
    };
  }, [selectedFilter]);

  const yChartOption = useMemo(() => {
    if (!selectedFilter) return {};
    return {
      grid: { left: 44, right: 12, top: 20, bottom: 22 },
      tooltip: { trigger: 'axis' },
      legend: { top: 0, data: ['原始 Y', '滤波 Y'], textStyle: { fontSize: 10 } },
      xAxis: { type: 'category', data: selectedFilter.series.map((p) => p.step), axisLabel: { fontSize: 9 } },
      yAxis: { type: 'value', scale: true, axisLabel: { fontSize: 9 } },
      series: [
        {
          name: '原始 Y',
          type: 'line',
          data: selectedFilter.series.map((p) => (p.hasMeasurement ? Number(p.rawY.toFixed(1)) : null)),
          showSymbol: false,
          lineStyle: { width: 1, type: 'dashed', color: '#E11D48' },
          itemStyle: { color: '#E11D48' },
        },
        {
          name: '滤波 Y',
          type: 'line',
          data: selectedFilter.series.map((p) => Number(p.estY.toFixed(1))),
          showSymbol: false,
          lineStyle: { width: 1.8, color: '#059669' },
          itemStyle: { color: '#059669' },
        },
      ],
    };
  }, [selectedFilter]);

  const flowNodes = useMemo(
    () => [
      {
        id: 'predict',
        title: 'Predict 预测',
        inputLabel: `Q=${Q.toExponential(1)}`,
        outputLabel: '先验协方差膨胀',
        metricLabel: currentRecord ? `2σ=${currentRecord.covRadiusX.toFixed(1)}px` : '—',
        previewNode: <div className="mono text-[10px]" style={{ color: 'var(--accent-secondary)' }}>x⁻ = F·x</div>,
      },
      {
        id: 'update',
        title: 'Update 更新',
        inputLabel: `R=${R.toExponential(1)}`,
        outputLabel: currentRecord ? `K=${currentRecord.kalmanGainPos[0].toFixed(2)}` : '—',
        metricLabel: `RMSE ${rmse.rawRmse.toFixed(1)}→${rmse.filteredRmse.toFixed(1)}`,
        previewNode: <div className="mono text-[10px]" style={{ color: 'var(--sem-inlier)' }}>x = x⁻ + K·y</div>,
      },
      {
        id: 'dropout',
        title: '遮挡丢帧',
        inputLabel: dropoutOn ? `帧 ${DROPOUT_START}~${DROPOUT_END}` : '关闭',
        outputLabel: dropoutOn ? '12 帧纯预测' : '全程有观测',
        metricLabel: '椭圆膨胀',
        previewNode: <div className="mono text-[10px]" style={{ color: 'var(--sem-anchor)' }}>z = ∅</div>,
      },
      {
        id: 'joints',
        title: '真实关节去抖',
        inputLabel: `${asset?.frames.length ?? 0} 帧 × 17 关节`,
        outputLabel: selectedFilter ? `抖动降 ${selectedFilter.reductionPct.toFixed(1)}%` : '加载中',
        metricLabel: asset?.jointNames[jointIdx] ?? '',
        thumbnailUrl: asset?.keyframeUrls[0] ? resolveAssetUrl(asset.keyframeUrls[0].url) : undefined,
      },
    ],
    [Q, R, currentRecord, rmse, dropoutOn, asset, selectedFilter, jointIdx],
  );

  const activeStep = STEPS[step];
  const handleStepChange = (index: number) => {
    setStep(index);
    setPlaying(false);
    setFrameIdx(index === 3 ? 100 : 30);
  };

  return (
    <AlgorithmWorkbench
      resourceNotice={assetNotice}
      title="卡尔曼滤波沙盒 & 人体关节点去抖跟踪"
      subtitle="2D 常速度运动目标预测-更新实时沙盒（支持遮挡丢帧与协方差椭圆膨胀）+ 上机 7 真实 205 帧人体骨架实时去抖"
      engine="L1+L3"
      steps={STEPS}
      currentStep={step}
      onStepChange={handleStepChange}
      flowchartSlot={
        <AlgorithmFlowchartPanel
          spec={KALMAN_FLOWCHART}
          currentStep={step}
          onStepChange={handleStepChange}
          liveMetrics={{ pred: `Q=${Q.toPrecision(3)}`, gain: `R=${R.toPrecision(3)}` }}
        />
      }
      speed={speed}
      onSpeedChange={setSpeed}
      enableMacroTour
      onReset={() => {
        setQLog(0);
        setRLog(1.6);
        setDropoutOn(true);
        setConfThresh(0.15);
        setPlaying(false);
      }}
      stageSlot={
        <CanvasViewport
          width={isJointMode ? JOINT_CANVAS_W : SANDBOX_W}
          height={isJointMode ? JOINT_CANVAS_H : SANDBOX_H}
          darkSlot={darkSlot}
          onDarkSlotChange={setDarkSlot}
          captionLeft={
            isJointMode
              ? '红色虚线 = 原始抖动骨架，绿色实线 = 实时卡尔曼滤波骨架，琥珀环 = 低置信丢帧外推点'
              : '灰虚线 = 真值，红点 = 带噪观测，蓝点 = 先验预测，绿点 = 后验估计，青色椭圆 = 2σ 协方差'
          }
          captionRight={
            isJointMode
              ? `第 ${safeFrame} 帧 / ${totalFrames} · 选中关节 ${asset?.jointNames[jointIdx] ?? ''}`
              : `第 ${safeFrame} 帧 / ${TRACK_LENGTH} · Q=${Q.toExponential(1)} R=${R.toExponential(1)}`
          }
        >
          {isJointMode ? (
            <canvas
              ref={jointRef}
              className="block max-h-[340px] w-auto max-w-full rounded-lg shadow-md"
            />
          ) : (
            <canvas
              ref={sandboxRef}
              className="block max-h-[340px] w-auto max-w-full rounded-lg shadow-md"
            />
          )}
        </CanvasViewport>
      }
      controlsSlot={
        <>
          <div className="spectral-panel space-y-3 p-3.5 text-xs">
            <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
              噪声参数与遮挡设置
            </div>

            <div>
              <div className="mb-1 flex justify-between">
                <span>过程噪声 Q（对数滑块）</span>
                <span className="mono font-bold" style={{ color: 'var(--accent-primary)' }}>
                  {Q.toExponential(2)}
                </span>
              </div>
              <input
                type="range"
                min={-2}
                max={2}
                step={0.1}
                value={qLog}
                onChange={(e) => setQLog(Number(e.target.value))}
                aria-label="过程噪声 Q"
              />
            </div>

            <div>
              <div className="mb-1 flex justify-between">
                <span>观测噪声 R（对数滑块）</span>
                <span className="mono font-bold" style={{ color: 'var(--sem-outlier)' }}>
                  {R.toExponential(2)}
                </span>
              </div>
              <input
                type="range"
                min={-1}
                max={3}
                step={0.1}
                value={rLog}
                onChange={(e) => setRLog(Number(e.target.value))}
                aria-label="观测噪声 R"
              />
            </div>

            {!isJointMode ? (
              <label className="flex cursor-pointer items-center gap-2">
                <input
                  type="checkbox"
                  checked={dropoutOn}
                  onChange={(e) => setDropoutOn(e.target.checked)}
                />
                <span>开启中间遮挡 {DROPOUT_END - DROPOUT_START + 1} 帧（第 {DROPOUT_START}~{DROPOUT_END} 帧）</span>
              </label>
            ) : (
              <>
                <div className="flex items-center justify-between gap-2">
                  <span>选中关节</span>
                  <select
                    value={jointIdx}
                    onChange={(e) => setJointIdx(Number(e.target.value))}
                    className="mono rounded border px-1.5 py-0.5 text-[11px]"
                    style={{ borderColor: 'var(--border-subtle)', background: '#fff' }}
                    aria-label="选中关节"
                  >
                    {(asset?.jointNames ?? []).map((name, i) => (
                      <option key={name} value={i}>
                        {i} · {name}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <div className="mb-1 flex justify-between">
                    <span>置信度丢帧阈值</span>
                    <span className="mono font-bold" style={{ color: 'var(--accent-secondary)' }}>
                      {confThresh.toFixed(2)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.05}
                    max={0.6}
                    step={0.01}
                    value={confThresh}
                    onChange={(e) => setConfThresh(Number(e.target.value))}
                    aria-label="置信度丢帧阈值"
                  />
                </div>
              </>
            )}
          </div>

          <ScenarioPresetBar
            presets={[
              {
                id: 'trust-measure',
                label: '信任观测（R 极小）',
                badge: 'R=0.3',
                observation:
                  'R 调到极小：卡尔曼增益接近 1，绿色估计紧贴红色观测点，噪声几乎没有被抹平',
                onApply: () => {
                  setStep(1);
                  setQLog(0.5);
                  setRLog(-0.5);
                },
              },
              {
                id: 'strong-smooth',
                label: '强力平滑（R 较大）',
                badge: 'R=400',
                observation:
                  'R 调到 400：增益很小，噪声被大幅抹平，但急转弯处绿色轨迹明显滞后于真值',
                onApply: () => {
                  setStep(1);
                  setQLog(-0.5);
                  setRLog(2.6);
                },
              },
              {
                id: 'dropout-drill',
                label: '真实遮挡丢帧演练',
                badge: '12 帧遮挡',
                observation:
                  '已切到遮挡步骤并开启中间 12 帧遮挡：红色观测点消失期间青色协方差椭圆持续放大，观测重现后迅速收缩',
                onApply: () => {
                  setStep(2);
                  setDropoutOn(true);
                  setQLog(0);
                  setRLog(1.6);
                  setFrameIdx(DROPOUT_START + 4);
                  setPlaying(false);
                },
              },
              {
                id: 'real-joints',
                label: '实战：205 帧关节去抖（右手腕）',
                badge: 'Step 4',
                observation:
                  '已切到真实关节点去抖步骤并选中右手腕：红色虚线为原始抖动骨架，绿色实线为实时卡尔曼滤波骨架，右侧给出抖动 RMS 降幅',
                onApply: () => {
                  setStep(3);
                  setJointIdx(10);
                  setConfThresh(0.15);
                  setFrameIdx(100);
                  setPlaying(false);
                },
              },
            ]}
          />

          {totalFrames > 1 && (
            <div className="spectral-panel p-3 text-xs">
              <SubStepScrubber
                title={isJointMode ? '真实关节序列逐帧回放' : '沙盒轨迹逐帧回放'}
                unitLabel="帧"
                current={safeFrame}
                total={totalFrames}
                onChange={(i) => setFrameIdx(i)}
                isPlaying={playing}
                onTogglePlay={() => setPlaying((p) => !p)}
                onReset={() => {
                  setPlaying(false);
                  setFrameIdx(0);
                }}
                autoPlayIntervalMs={Math.max(240, Math.round(900 / speed))}
                stepSummary={
                  isJointMode
                    ? `第 ${safeFrame} 帧 · 观测 ${selectedFilter?.measuredCount ?? 0} 帧 / 丢帧 ${selectedFilter?.dropoutCount ?? 0} 帧`
                    : `第 ${safeFrame} 帧 · ${currentRecord?.hasMeasurement ? '有观测' : '丢帧纯预测'}`
                }
                markers={
                  !isJointMode && dropoutOn
                    ? [
                        { index: DROPOUT_START, label: '遮挡开始', tone: 'warning' as const },
                        { index: DROPOUT_END, label: '遮挡结束', tone: 'success' as const },
                      ]
                    : []
                }
              />
            </div>
          )}
        </>
      }
      analysisSlot={
        isJointMode ? (
          <>
            <div className="spectral-panel space-y-2 p-3.5 text-xs">
              <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                去抖指标（{asset?.jointNames[jointIdx] ?? ''}）
              </div>
              <div className="grid grid-cols-3 gap-1.5 text-center">
                <div className="rounded border px-1 py-1" style={{ borderColor: 'var(--border-subtle)' }}>
                  <div className="text-[9px]" style={{ color: 'var(--text-muted)' }}>
                    原始抖动 RMS
                  </div>
                  <div className="mono font-bold">{selectedFilter?.rawJitterRms.toFixed(2) ?? '—'}</div>
                </div>
                <div className="rounded border px-1 py-1" style={{ borderColor: 'var(--border-subtle)' }}>
                  <div className="text-[9px]" style={{ color: 'var(--text-muted)' }}>
                    滤波抖动 RMS
                  </div>
                  <div className="mono font-bold">{selectedFilter?.filteredJitterRms.toFixed(2) ?? '—'}</div>
                </div>
                <div className="rounded border px-1 py-1" style={{ borderColor: 'var(--border-subtle)' }}>
                  <div className="text-[9px]" style={{ color: 'var(--text-muted)' }}>
                    降幅
                  </div>
                  <div className="mono font-bold" style={{ color: 'var(--sem-inlier)' }}>
                    {selectedFilter ? `${selectedFilter.reductionPct.toFixed(1)}%` : '—'}
                  </div>
                </div>
              </div>
              <div className="mono rounded bg-white/70 p-2 leading-relaxed">
                与官方参考滤波值偏差 RMS = {selectedFilter?.refErrorRms.toFixed(2) ?? '—'} px
                <br />
                有观测 {selectedFilter?.measuredCount ?? 0} 帧 · 丢观测 {selectedFilter?.dropoutCount ?? 0} 帧
              </div>
            </div>

            <div className="spectral-panel space-y-1 p-3 text-xs">
              <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                原始 vs 滤波轨迹（X）
              </div>
              <MetricChart option={xChartOption} height={150} />
              <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
                原始 vs 滤波轨迹（Y）
              </div>
              <MetricChart option={yChartOption} height={150} />
            </div>
          </>
        ) : (
          <div className="spectral-panel space-y-2 p-3.5 text-xs">
            <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
              沙盒滤波指标
            </div>
            <div className="grid grid-cols-3 gap-1.5 text-center">
              <div className="rounded border px-1 py-1" style={{ borderColor: 'var(--border-subtle)' }}>
                <div className="text-[9px]" style={{ color: 'var(--text-muted)' }}>
                  观测 RMSE
                </div>
                <div className="mono font-bold">{rmse.rawRmse.toFixed(2)}</div>
              </div>
              <div className="rounded border px-1 py-1" style={{ borderColor: 'var(--border-subtle)' }}>
                <div className="text-[9px]" style={{ color: 'var(--text-muted)' }}>
                  滤波 RMSE
                </div>
                <div className="mono font-bold" style={{ color: 'var(--sem-inlier)' }}>
                  {rmse.filteredRmse.toFixed(2)}
                </div>
              </div>
              <div className="rounded border px-1 py-1" style={{ borderColor: 'var(--border-subtle)' }}>
                <div className="text-[9px]" style={{ color: 'var(--text-muted)' }}>
                  当前 2σ 椭圆
                </div>
                <div className="mono font-bold">
                  {currentRecord ? `${currentRecord.covRadiusX.toFixed(1)}×${currentRecord.covRadiusY.toFixed(1)}` : '—'}
                </div>
              </div>
            </div>
            <div className="mono rounded bg-white/70 p-2 leading-relaxed">
              第 {safeFrame} 帧：{currentRecord?.hasMeasurement ? '有观测 → 执行 Update' : '丢观测 → 仅 Predict'}
              <br />
              速度 (vx, vy) = ({currentRecord?.vx.toFixed(2) ?? '—'}, {currentRecord?.vy.toFixed(2) ?? '—'})
              <br />
              位置增益 K = ({currentRecord?.kalmanGainPos[0].toFixed(3) ?? '—'}, {currentRecord?.kalmanGainPos[1].toFixed(3) ?? '—'})
            </div>
          </div>
        )
      }
      formulaSlot={
        <FormulaCodeCard
          title={activeStep.formulaTitle ?? activeStep.title}
          description={activeStep.summary}
          formula={activeStep.formulaLatex ?? ''}
          pseudoCode={activeStep.pseudoCode}
          highlightLines={activeStep.highlightLines}
          liveSubstitution={liveSubstitution}
        />
      }
      insightSlot={
        <div className="spectral-panel space-y-2.5 p-3.5 text-xs leading-relaxed">
          <div className="font-bold" style={{ color: 'var(--text-primary)' }}>
            卡尔曼滤波要点
          </div>
          <div style={{ color: 'var(--text-secondary)' }}>
            预测步只依赖运动模型（常速度），不确定性随过程噪声 Q 增长；更新步用卡尔曼增益在「模型预测」与
            「带噪观测」之间加权，R 越大越信模型、R 越小越信观测。
          </div>
          <div style={{ color: 'var(--text-secondary)' }}>
            遮挡丢帧时没有观测，只能纯预测：协方差椭圆单调膨胀；目标重现后新息把状态迅速拉回，椭圆随即收缩。
          </div>
          <div style={{ color: 'var(--text-secondary)' }}>
            真实关节点序列里，低置信帧会被当作丢观测处理（琥珀环），这也是姿态估计后处理去抖的常见做法。
          </div>
          <div
            className="mono rounded-md px-2 py-1.5 text-[11px]"
            style={{ background: 'var(--bg-surface-alt)', color: 'var(--text-muted)' }}
          >
            {asset?.note ?? '加载卡尔曼资产中…'}
          </div>
        </div>
      }
      stageFooterSlot={
        <ProcessFlowStrip
          title="卡尔曼分镜胶片带：Predict → Update → 遮挡丢帧 → 真实关节去抖"
          compact
          nodes={flowNodes}
          currentStep={step}
          onStepSelect={(idx) => {
            setStep(idx);
            setPlaying(false);
            setFrameIdx(idx === 3 ? 100 : 30);
          }}
        />
      }
    />
  );
};

export default KalmanTrackingLab;
