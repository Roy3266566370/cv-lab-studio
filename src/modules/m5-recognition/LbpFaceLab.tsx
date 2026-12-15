import { useEffect, useMemo, useRef, useState } from 'react';
import { MetricChart } from '../../components/charts/MetricChart';
import { MatrixHeatmap } from '../../components/charts/MatrixHeatmap';
import { useLabJson, useLabResource } from '../../components/workbench/useLabResource';
import { createSyntheticCalibrationImageData, loadImageAsImageData } from '../../core/assetLoader';
import {
  computeLbpDistanceMatrix, computeLbpMap, equalizeGrayscaleHistogram, extractBlockLbpDescriptor,
  grayHistogram, inspectLbpPixel, lbpDistances, type LbpMetric,
} from '../../core/algorithms/lbpFace';
import { LBP_FACE_FLOWCHART as chart } from './flowcharts';
import { amber, button, card, cyan, FaceLesson, green, indigo, lessonSteps, Range, red, Stats } from './FaceLesson';

const size = 100;
const labels = ['底库', '待测', '合影 1', '合影 2', '合影 3'];
const metricNames = { chi2: '卡方距离 χ²', euclidean: '欧氏距离', intersection: '直方图交集' };
export const distanceFormulas = {
  chi2: 'χ²(P,Q) = Σ_i (P_i − Q_i)² / (P_i + Q_i + ε)',
  euclidean: 'D(P,Q) = √(Σ_i (P_i − Q_i)²)',
  intersection: 'D(P,Q) = 1 − Σ_i min(P_i,Q_i) / B',
};
export const dimensionFormula = (grid: number, bins: number) =>
  `Dim = m · n · ${bins} = ${grid} × ${grid} × ${bins} = ${grid * grid * bins}`;
export const LBP_STEPS = lessonSteps(chart, [
  ['norm-gray', 'gray', '灰度与光照', '比较同一张脸在亮度偏移和直方图均衡化前后的灰度分布。',
    'g = 0.299 R + 0.587 G + 0.114 B, \\newline g′ = 255 (CDF(g) − CDF_{min}) / (N − CDF_{min})'],
  ['lbp-encode', 'encode', '邻域编码', '在任一图上移动探针，从左上角顺时针读取八位编码。',
    'LBP_{8,1}(x_c,y_c) = Σ_{p=0}^7 s(g_p − g_c) · 2^p, \\newline b_p = s(g_p − g_c), s(u) = 1 (u ≥ 0) else 0, \\newline U = |b_7 − b_0| + Σ_{p=1}^7 |b_p − b_{p-1}| ≤ 2'],
  ['block-hist', 'blocks', '直方图拼接', '选择面部区域，观察局部纹理分布和特征维度。', dimensionFormula(8, 59)],
  ['chi2-match', 'match', '距离与判决', '选择矩阵单元格验证样本对，检索时排除查询图自身。', distanceFormulas.chi2],
]);

type Gray = Uint8ClampedArray;
type Face = { label: string; gray: Gray; synthetic: boolean };
type Manifest = { faces: { label: string; alignedCropUrl: string }[] };

function grayscale(image: ImageData) {
  const { data } = image;
  const gray = new Uint8ClampedArray(size * size);
  for (let i = 0; i < gray.length; i++) {
    gray[i] = 0.299 * data[4 * i] + 0.587 * data[4 * i + 1] + 0.114 * data[4 * i + 2];
  }
  return gray;
}

function calibration(i: number): Face {
  const gray = grayscale(createSyntheticCalibrationImageData(size, size));
  return { gray: gray.map((_, j) => gray[(j + i * 7) % gray.length]), label: '合成校准图 ' + (i + 1), synthetic: true };
}

function useFaces() {
  const [manifest, setManifest] = useState<Manifest>();
  const [faces, setFaces] = useState<Face[]>(() => labels.map((_, i) => calibration(i)));
  const jsonNotice = useLabJson<Manifest>('data/m5-face/face_recognition.json', setManifest);
  const imageNotice = useLabResource('对齐人脸', manifest ? () => Promise.all(labels.map(async (_, i) => {
    try {
      const { alignedCropUrl, label } = manifest.faces[i];
      const image = await loadImageAsImageData(alignedCropUrl, size);
      if (image.width !== size || image.height !== size) return calibration(i);
      return { gray: grayscale(image), label, synthetic: false };
    } catch {
      return calibration(i);
    }
  })) : null, setFaces, [manifest]);
  return { faces, notice: <>{jsonNotice}{imageNotice}</> };
}

type Coord = { x: number; y: number };
function GrayCanvas({ pixels, label, point, move, grid, block }: {
  pixels: Gray | Uint8Array; label: string; point?: Coord; move?: (p: Coord) => void; grid?: number; block?: number;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const ctx = ref.current?.getContext('2d');
    if (!ctx) return;
    const image = ctx.createImageData(size, size);
    pixels.forEach((v, i) => {
      image.data[4 * i] = image.data[4 * i + 1] = image.data[4 * i + 2] = v;
      image.data[4 * i + 3] = 255;
    });
    ctx.putImageData(image, 0, 0);
    if (point) {
      ctx.strokeStyle = cyan;
      ctx.strokeRect(point.x - 1, point.y - 1, 3, 3);
      ctx.fillStyle = red;
      ctx.fillRect(point.x, point.y, 1, 1);
    }
    if (grid) {
      const edge = (i: number) => Math.ceil(i * size / grid);
      ctx.lineWidth = 0.45;
      for (let i = 0; i < grid ** 2; i++) {
        const x = i % grid;
        const y = Math.floor(i / grid);
        const rect = [edge(x), edge(y), edge(x + 1) - edge(x), edge(y + 1) - edge(y)] as const;
        ctx.strokeStyle = 'rgba(255,255,255,0.8)';
        ctx.strokeRect(...rect);
        if (i === block) {
          ctx.fillStyle = 'rgba(244,63,94,.45)';
          ctx.fillRect(...rect);
          ctx.strokeStyle = '#FCD34D';
          ctx.strokeRect(...rect);
        }
      }
    }
  }, [pixels, point, grid, block]);
  const locate = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const pos = (v: number) => Math.min(size - 1, Math.max(0, Math.floor(v * size)));
    move?.({ x: pos((e.clientX - rect.left) / rect.width), y: pos((e.clientY - rect.top) / rect.height) });
  };
  return <canvas ref={ref} width={size} height={size} aria-label={label}
    onMouseMove={point ? locate : undefined} onClick={move ? locate : undefined}
    className="mx-auto aspect-square w-full max-w-[246px] rounded-lg"
    style={{ imageRendering: 'pixelated', cursor: move ? 'crosshair' : undefined }} />;
}

function Histogram({ data, before }: { data: number[]; before?: number[] }) {
  return <MetricChart height={190} option={{
    animation: false, tooltip: { trigger: 'axis', valueFormatter: (n: number) => before ? n : (100 * n).toFixed(2) + '%' },
    legend: { show: !!before, top: 0 }, grid: { left: 4, right: 8, top: before ? 34 : 10, bottom: 3, containLabel: true },
    xAxis: { type: 'category', data: data.map((_, i) => String(i)) },
    yAxis: { type: 'value', axisLabel: { formatter: (v: number) => before ? v : Math.round(100 * v) + '%' } },
    series: [
      { name: before ? '处理后' : '桶频率', type: 'bar', data, color: red, barMaxWidth: 12 },
      ...(before ? [{ name: '原始灰度', type: 'line', data: before, color: indigo, showSymbol: false }] : []),
    ],
  }} />;
}

function PixelProbe({ probe }: { probe: ReturnType<typeof inspectLbpPixel> }) {
  return <div className="flex flex-wrap items-center justify-center gap-5">
    {['邻域灰度', '比较结果'].map((title, k) => <div key={title}>
      <h4 className="mb-1 text-center font-bold">{title}</h4>
      <div className="grid grid-cols-3 gap-1">
        {probe.matrix.flat().map((v, i) => {
          const color = i === 4 ? indigo : v >= probe.center ? green : red;
          return <span key={i} className="mono grid size-9 place-items-center rounded-md border font-bold"
            style={{ color, borderColor: color + '50', background: color + '12' }}>
            {k ? i === 4 ? 'C' : Number(v >= probe.center) : v}
          </span>;
        })}
      </div>
    </div>)}
    <div className="space-y-1">
      <b className="mono text-base">{probe.binary}₂ = {probe.code}</b>
      <p>首尾闭环 · 跳变 {probe.transitions} 次</p>
      <p style={{ color: probe.isUniform ? green : amber }}>{probe.isUniform ? '均衡模式' : '非均衡模式'} · 桶号 {probe.uniformBin}</p>
    </div>
  </div>;
}

function describe(gray: Gray, equalize: boolean, grid: number, uniform: boolean, weights?: number[]) {
  const pixels = equalize ? equalizeGrayscaleHistogram(gray) : gray;
  const map = computeLbpMap(pixels, size, size);
  const descriptor = extractBlockLbpDescriptor(uniform ? map.uniformBins : map.codes, size, size, grid, grid, uniform, weights);
  return { pixels, ...map, descriptor };
}

export default function LbpFaceLab() {
  const { faces, notice } = useFaces();
  const [step, setStep] = useState(0);
  const [query, setQuery] = useState(1);
  const [other, setOther] = useState(0);
  const [equalize, setEqualize] = useState(true);
  const [delta, setDelta] = useState(0);
  const [point, setPoint] = useState({ x: 36, y: 40 });
  const [grid, setGrid] = useState(8);
  const [uniform, setUniform] = useState(true);
  const [weighted, setWeighted] = useState(false);
  const [metric, setMetric] = useState<LbpMetric>('chi2');
  const [tau, setTau] = useState<number | null>(null);
  const reset = () => {
    setQuery(1); setOther(0); setEqualize(true); setDelta(0); setPoint({ x: 36, y: 40 });
    setGrid(8); setUniform(true); setWeighted(false); setMetric('chi2'); setTau(null);
  };

  const weights = useMemo(() => {
    if (!weighted) return;
    const values = Array.from({ length: grid ** 2 }, (_, i) => {
      const x = Math.abs((i % grid + 0.5) / grid - 0.5);
      const y = (Math.floor(i / grid) + 0.5) / grid;
      return (y > 0.28 && y < 0.47 && x < 0.32) || (y >= 0.47 && y < 0.66 && x < 0.15) ? 2 : 1;
    });
    const sum = values.reduce<number>((a, b) => a + b, 0);
    return values.map(w => w * grid ** 2 / sum);
  }, [weighted, grid]);
  const baseline = useMemo(() => faces.map(f => describe(f.gray, equalize, grid, uniform, weights)),
    [faces, equalize, grid, uniform, weights]);
  const face = faces[query];
  const current = useMemo(() => delta === 0 ? baseline[query]
    : describe(face.gray.map(v => v + delta), equalize, grid, uniform, weights),
    [baseline, query, face, delta, equalize, grid, uniform, weights]);
  const matrix = useMemo(() => computeLbpDistanceMatrix(
    baseline.map((f, i) => i === query ? current.descriptor : f.descriptor), metric),
    [baseline, query, current, metric]);
  const bins = uniform ? 59 : 256;
  const block = Math.floor(point.y * grid / size) * grid + Math.floor(point.x * grid / size);
  const probe = inspectLbpPixel(current.pixels, size, size, point.x, point.y);
  const ratio = (100 * current.uniformRatio).toFixed(2) + '%';
  const distance = matrix[query][other];
  const nearest = matrix[query].reduce((best, d, j, row) => j !== query && d < row[best] ? j : best, query ? 0 : 1);
  const maximum = Math.max(0.1, ...matrix.flat());
  const threshold = tau ?? +(maximum * 0.7).toFixed(3);
  const thresholdMax = Math.max(threshold, Math.ceil(maximum * 110) / 100);
  const decision = (d: number) => <span style={{ color: d < threshold ? green : red }}>{d < threshold ? '通过' : '拒识'}</span>;
  const metrics = {
    input: '100×100', gray: equalize ? '已均衡' : '原灰度', encode: probe.binary, uniform: ratio,
    blocks: `${current.descriptor.length} 维`, match: distance.toFixed(3),
  };
  const realCount = faces.filter(f => !f.synthetic).length;
  const portraits = <div className="grid grid-cols-5 gap-2">
    {faces.map((f, i) => <button key={i} type="button" onClick={() => setQuery(i)} aria-label={`选择${labels[i]}`}
      aria-pressed={query === i} title={f.label}
      className="cursor-pointer rounded-lg border border-slate-200 bg-white p-1 aria-pressed:border-rose-500 aria-pressed:bg-rose-50">
      <GrayCanvas label={f.label} pixels={f.gray} />
      <span className="mt-1 block font-semibold">{f.synthetic ? '校准 ' + (i + 1) : labels[i]}</span>
    </button>)}
  </div>;
  const light = <>
    <label className="flex items-center gap-2 font-semibold">
      <input type="checkbox" checked={equalize} onChange={e => setEqualize(e.target.checked)} />直方图均衡化
    </label>
    <Range label="模拟亮度偏移 Δ" value={delta} min={-100} max={100} change={setDelta} />
    <p>亮度偏移只施加于当前查询图，超出 0–255 的灰度会截断。均衡化应用于全部样本。</p>
  </>;

  let stage, controls, live, formula;
  if (step === 0) {
    stage = <>
      <div className="grid grid-cols-2 gap-3 text-center">
        <figure><GrayCanvas label="原始对齐灰度" pixels={face.gray} /><figcaption>五点对齐 · 原灰度</figcaption></figure>
        <figure><GrayCanvas label="光照处理后" pixels={current.pixels} /><figcaption>Δ = {delta} · {metrics.gray}</figcaption></figure>
      </div>
      <div className={card}>
        <h3 className="font-bold">灰度分布 · 横轴为灰度，纵轴为像素数</h3>
        <Histogram before={Array.from(grayHistogram(face.gray))} data={Array.from(grayHistogram(current.pixels))} />
      </div>
      <p>前一节用 RetinaFace 检测人脸，按眼睛、鼻尖和嘴角对齐。这里读取对齐图，缩放到 100×100 后实时提取纹理。</p>
    </>;
    controls = light;
    const i = point.y * size + point.x;
    live = { label: `像素 (${point.x}, ${point.y})`, expression: `原灰度 ${face.gray[i]}，偏移 ${delta}，截断后 ${Math.max(0, Math.min(255, face.gray[i] + delta))}`,
      result: `输出灰度 ${current.pixels[i]} · 均衡模式占比 ${ratio}` };
  } else if (step === 1) {
    stage = <>
      <div className="grid grid-cols-2 gap-3 text-center">
        <figure><GrayCanvas label="灰度像素探针" pixels={current.pixels} point={point} move={setPoint} /><figcaption>输入灰度</figcaption></figure>
        <figure><GrayCanvas label="LBP 纹理探针" pixels={current.codes} point={point} move={setPoint} /><figcaption>LBP 纹理 · 0–255</figcaption></figure>
      </div>
      <div className={card}><PixelProbe probe={probe} /></div>
      <Stats items={[[ '全图均衡模式占比', ratio ], ['跳变 ≤ 2', '58 种 · 桶 0–57'], ['跳变 > 2', '198 种 · 桶 58']]} />
    </>;
    controls = <>
      <p>从左上角的第 7 位顺时针读到左侧的第 0 位。绿色表示邻居 ≥ 中心，红色表示邻居 &lt; 中心。边缘复制最近的像素。</p>
      <div className="grid grid-cols-2 gap-3">
        <Range label="像素 x" min={0} max={99} value={point.x} change={x => setPoint({ ...point, x })} />
        <Range label="像素 y" min={0} max={99} value={point.y} change={y => setPoint({ ...point, y })} />
      </div>
      {light}
    </>;
    live = { label: `中心 (${point.x}, ${point.y}) · 灰度 ${probe.center}`, expression: probe.bits.map((b, i) => b * 2 ** (7 - i)).join(' + '),
      result: `编码 ${probe.code}，U = ${probe.transitions}，桶号 ${probe.uniformBin}`, verdict: probe.isUniform ? '均衡模式' : '合并到第 59 桶' };
  } else if (step === 2) {
    const start = block * bins;
    const hist = Array.from(current.descriptor.slice(start, start + bins));
    stage = <>
      <GrayCanvas label="点击选择人脸子块" pixels={current.pixels} move={setPoint} grid={grid} block={block} />
      <Stats items={[[ '当前块（从 1 起）', `第 ${Math.floor(block / grid) + 1} 行 · 第 ${block % grid + 1} 列` ],
        ['特征维度', metrics.blocks], ['桶数', String(bins)]]} />
      <div className={card}>
        <h3 className="font-bold">第 {block + 1} 块 · {bins} 桶{weighted ? '加权' : ''}直方图</h3>
        <Histogram data={hist} />
      </div>
    </>;
    controls = <>
      <div className="flex flex-wrap gap-2">{[4, 6, 8].map(n => <button key={n} className={button}
        aria-pressed={grid === n} onClick={() => { setGrid(n); setTau(null); }}>{n}×{n}</button>)}</div>
      <div className="flex flex-wrap gap-2">{['均衡 59 桶', '完整 256 桶'].map((name, i) =>
        <button key={name} className={button} aria-pressed={uniform === (i === 0)}
          onClick={() => { setUniform(i === 0); setTau(null); }}>{name}</button>)}</div>
      <label className="flex items-center gap-2"><input type="checkbox" checked={weighted}
        onChange={e => { setWeighted(e.target.checked); setTau(null); }} />眼鼻区域双倍权重（总权重不变）</label>
      <Range label="选择分块" value={block + 1} min={1} max={grid ** 2} change={n => setPoint({
        x: Math.floor(((n - 1) % grid + 0.5) * size / grid), y: Math.floor((Math.floor((n - 1) / grid) + 0.5) * size / grid),
      })} />
      <p>逐块归一化并按行拼接。当前网格从完整编码切换到均衡模式，维度从 {grid ** 2 * 256} 降至 {grid ** 2 * 59}。</p>
    </>;
    formula = dimensionFormula(grid, bins);
    live = { label: '按行拼接 · 下标从 0 起', expression: `${grid} × ${grid} × ${bins} = ${current.descriptor.length}`,
      result: `本块占向量第 ${start}–${start + bins - 1} 项` };
  } else {
    const best = matrix[query][nearest];
    const original = lbpDistances[metric](baseline[query].descriptor, baseline[other].descriptor);
    const shift = lbpDistances[metric](baseline[query].descriptor, current.descriptor);
    stage = <>
      <section className={card}>
        <h3 className="mb-2 font-bold">{metricNames[metric]} · 5×5 距离矩阵</h3>
        <MatrixHeatmap labels={labels} mode="distance" threshold={threshold} matrix={matrix} valueDigits={3}
          selectedCell={[query, other]} highlightDiagonal={false} onSelectCell={(r, c) => { setQuery(r); setOther(c); }} />
        <p className="mt-2">行是查询图，列是验证图。<b style={{ color: green }}>绿色通过</b>，<b style={{ color: red }}>红色拒识</b>。颜色只反映阈值判决。</p>
      </section>
      <div className="grid gap-2 sm:grid-cols-2">
        <div className={card}><b>1:1 验证 · {labels[query]} ↔ {labels[other]}</b>
          <p>距离 {distance.toFixed(3)} · {decision(distance)}</p></div>
        <div className={card}><b>1:N 检索 · 最近邻 {labels[nearest]}</b>
          <p>距离 {best.toFixed(3)} · {decision(best)}</p></div>
      </div>
      <Stats items={[[ '扰动前配对距离', original.toFixed(3) ], ['扰动后配对距离', distance.toFixed(3)],
        ['查询图自身变化', shift.toFixed(3)]]} />
      <p>检索只在其余四张图中排序。阈值用于课堂演示，纹理相似的不同人也可能通过。改变查询行时，亮度扰动随查询图移动。</p>
    </>;
    controls = <>
      <div className="flex flex-wrap gap-2">{(Object.keys(metricNames) as LbpMetric[]).map(m =>
        <button className={button} key={m} aria-pressed={m === metric} onClick={() => { setMetric(m); setTau(null); }}>{metricNames[m]}</button>)}</div>
      <Range label="拒识阈值 τ" min={0} max={thresholdMax} step={0.001} value={threshold} change={setTau} />
      <p>{grid}×{grid} 网格 · {bins} 桶 · {metrics.blocks}。初始阈值取当前最大距离的 70%，拖动后固定。</p>
      {light}
    </>;
    formula = distanceFormulas[metric];
    live = { label: metricNames[metric], expression: `D = ${distance.toFixed(4)}，τ = ${threshold}`,
      result: distance < threshold ? 'D < τ，接受匹配' : 'D ≥ τ，拒识', verdict: `对应最近邻距离 ${best.toFixed(4)}` };
  }
  return <FaceLesson chart={chart} steps={LBP_STEPS} title="LBP 局部二值模式人脸识别"
    step={step} select={setStep} reset={reset} metrics={metrics} notice={notice}
    stage={stage} controls={<>{portraits}
      <p className={realCount === 5 ? 'text-slate-600' : 'text-amber-700'}>{face.label} · 真实对齐脸 {realCount}/5
        {realCount < 5 && '，未载入的样本使用合成校准图，结果仅供演示。'}</p>{controls}</>}
    live={live} formula={formula} code={step === 3 && metric !== 'chi2' ? [
      metric === 'euclidean' ? 'd = sqrt(((P - Q)**2).sum())' : 'd = 1 - minimum(P, Q).sum() / blocks',
      ...LBP_STEPS[3].node.code.python.slice(1),
    ] : undefined} />;
}
