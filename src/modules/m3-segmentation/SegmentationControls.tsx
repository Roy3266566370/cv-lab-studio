import { useMemo } from 'react';
import type { measureSlicDisplacement } from './slicInspection';

interface CannyControlsProps {
  sigma: number;
  lowThresh: number;
  highThresh: number;
  showTriColor: boolean;
  setSigma(value: number): void;
  setLowThresh(value: number): void;
  setHighThresh(value: number): void;
  setShowTriColor(value: boolean): void;
}

export function CannyControls({
  sigma, lowThresh, highThresh, showTriColor, setSigma, setLowThresh, setHighThresh, setShowTriColor,
}: CannyControlsProps) {
  return (
    <div className="spectral-panel space-y-3 p-3.5 text-xs">
      <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
        Canny 高斯尺度与双阈值参数
      </div>

      <div>
        <div className="mb-1 flex justify-between">
          <span>高斯平滑标准差 σ</span>
          <span className="mono font-bold" style={{ color: 'var(--accent-primary)' }}>
            {sigma.toFixed(1)}
          </span>
        </div>
        <input
          type="range"
          min={0.5}
          max={3.5}
          step={0.1}
          value={sigma}
          onChange={(e) => setSigma(Number(e.target.value))}
        />
      </div>

      <div>
        <div className="mb-1 flex justify-between">
          <span>低阈值 T_low（弱边缘下界）</span>
          <span className="mono font-bold" style={{ color: 'var(--sem-anchor)' }}>
            {lowThresh}
          </span>
        </div>
        <input
          type="range"
          min={8}
          max={120}
          value={lowThresh}
          onChange={(e) => {
            const v = Number(e.target.value);
            setLowThresh(v);
            if (v >= highThresh) setHighThresh(v + 10);
          }}
        />
      </div>

      <div>
        <div className="mb-1 flex justify-between">
          <span>高阈值 T_high（强边缘种子下界）</span>
          <span className="mono font-bold" style={{ color: 'var(--sem-inlier)' }}>
            {highThresh}
          </span>
        </div>
        <input
          type="range"
          min={20}
          max={180}
          value={highThresh}
          onChange={(e) => {
            const v = Number(e.target.value);
            setHighThresh(Math.max(v, lowThresh + 4));
          }}
        />
      </div>

      <label className="flex cursor-pointer items-center gap-2 pt-1">
        <input
          type="checkbox"
          checked={showTriColor}
          onChange={(e) => setShowTriColor(e.target.checked)}
        />
        <span>开启「强 / 弱保留 / 孤立抑制」三色解剖着色</span>
      </label>
    </div>
  );
}

interface SlicControlsProps {
  slicK: number;
  seedCount: number;
  compactness: number;
  slicIter: number;
  safeStep: number;
  showCenters: boolean;
  slicDisplacement: ReturnType<typeof measureSlicDisplacement> | null;
  slicError?: string;
  setSlicK(value: number): void;
  setCompactness(value: number): void;
  setSlicIter(value: number): void;
  setShowCenters(value: boolean): void;
}

export function SlicControls({
  slicK, seedCount, compactness, slicIter, safeStep, showCenters, slicDisplacement, slicError,
  setSlicK, setCompactness, setSlicIter, setShowCenters,
}: SlicControlsProps) {
  const displacementBands = useMemo(() => {
    const bands = [
      { label: '≤1 px', max: 1, color: 'var(--sem-inlier)', count: 0 },
      { label: '1–3 px', max: 3, color: 'var(--accent-secondary)', count: 0 },
      { label: '3–6 px', max: 6, color: 'var(--accent-primary)', count: 0 },
      { label: '>6 px', max: Infinity, color: 'var(--sem-anchor)', count: 0 },
    ];
    for (const { distance } of slicDisplacement?.vectors ?? []) {
      const band = bands.find(({ max }) => distance <= max);
      if (band) band.count++;
    }
    return bands;
  }, [slicDisplacement]);
  return (
    <div className="spectral-panel space-y-3 p-3.5 text-xs">
      <div className="font-bold" style={{ color: 'var(--text-secondary)' }}>
        SLIC 超像素参数控制
      </div>

      <div>
        <div className="mb-1 flex justify-between">
          <span>目标超像素数 K</span>
          <span className="mono font-bold" style={{ color: 'var(--accent-primary)' }}>
            K = {slicK} (实际 {seedCount})
          </span>
        </div>
        <input
          type="range"
          min={16}
          max={220}
          step={8}
          value={slicK}
          onChange={(e) => setSlicK(Number(e.target.value))}
        />
      </div>

      <div>
        <div className="mb-1 flex justify-between">
          <span>紧密度权重 M（空间规整 vs 贴边）</span>
          <span className="mono font-bold" style={{ color: 'var(--accent-secondary)' }}>
            M = {compactness}
          </span>
        </div>
        <input
          type="range"
          min={5}
          max={60}
          step={1}
          value={compactness}
          onChange={(e) => setCompactness(Number(e.target.value))}
        />
      </div>

      <div>
        <div className="mb-1 flex justify-between">
          <span>聚类迭代轮数 Iteration</span>
          <span className="mono font-bold">第 {slicIter} 轮</span>
        </div>
        <input
          type="range"
          min={1}
          max={10}
          step={1}
          value={slicIter}
          onChange={(e) => setSlicIter(Number(e.target.value))}
        />
      </div>

      {safeStep === 2 && (
        <div className="space-y-2 rounded-lg border p-2.5" style={{ borderColor: 'var(--border-subtle)' }}>
          <div className="font-bold" style={{ color: 'var(--text-primary)' }}>质心位移分布</div>
          {slicDisplacement && slicDisplacement.vectors.length > 0 ? (
            <>
              <div className="mono flex flex-wrap justify-between gap-x-2">
                <span>{slicDisplacement.vectors.length} 个种子</span>
                <span>平均位移 Δ̄ = {slicDisplacement.average.toFixed(2)} px</span>
              </div>
              <div className="mono">
                最大位移 #{slicDisplacement.farthest + 1} · {slicDisplacement.vectors[slicDisplacement.farthest].distance.toFixed(2)} px
              </div>
              <div className="flex h-2 overflow-hidden rounded-full" aria-label="位移分布">
                {displacementBands.map(({ label, color, count }) => (
                  <div key={label} title={`${label} · ${count} 个`}
                    style={{ background: color, width: `${count * 100 / slicDisplacement.vectors.length}%` }} />
                ))}
              </div>
              <div className="mono grid grid-cols-2 gap-1 sm:grid-cols-4">
                {displacementBands.map(({ label, color, count }) => (
                  <span key={label}><span className="mr-1 inline-block h-2 w-2 rounded-sm" style={{ background: color }} />{label} · {count}</span>
                ))}
              </div>
            </>
          ) : <div style={{ color: 'var(--text-muted)' }}>{slicError ? '计算失败' : `正在计算第 ${slicIter} 轮的质心…`}</div>}
        </div>
      )}
      {safeStep === 3 && (
        <label className="flex cursor-pointer items-center gap-2 pt-1">
          <input type="checkbox" checked={showCenters} onChange={(e) => setShowCenters(e.target.checked)} />
          <span>叠加绘制超像素种子中心点</span>
        </label>
      )}
    </div>
  );
}
