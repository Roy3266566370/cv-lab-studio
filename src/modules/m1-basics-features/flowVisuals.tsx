import {
  IsoBarChart, IsoConvFrustum, IsoMatrixGrid, IsoSheet, IsoWarpGrid, isoVisual,
} from '../../components/workbench/isoPrimitives';
import { buildRgbGammaNodeVisuals } from './rgbGammaVisuals';

const indigo = '#4F46E5';
const cyan = '#0891B2';
const slate = '#64748B';
const green = '#059669';
const amber = '#D97706';
const red = '#E11D48';
const rgb = buildRgbGammaNodeVisuals({ channelMode: 'rgb', gamma: 0.65 });

function Note({ x, y, children, color = slate }: { x: number; y: number; children: string; color?: string }) {
  return <text x={x} y={y} fill={color} textAnchor="middle" fontFamily="var(--font-mono)" fontSize="9" fontWeight="700">{children}</text>;
}

function Arrow({ x, y, left = false }: { x: number; y: number; left?: boolean }) {
  return (
    <path
      d="M -8 0 H 8 M 4 -4 L 8 0 L 4 4"
      transform={`translate(${x} ${y}) ${left ? 'scale(-1 1)' : ''}`}
      fill="none" stroke={indigo} strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round"
    />
  );
}

function AffineMatrix({ x, inverse = false }: { x: number; inverse?: boolean }) {
  return (
    <g transform={`translate(${x} 0)`}>
      <IsoSheet x={0} y={24} w={66} h={36} fill={indigo} stroke={indigo} grid={false} />
      <path d="M 13 30 H 8 V 55 H 13 M 53 23 H 58 V 48 H 53 M 42 27 V 50" fill="none" stroke={indigo} strokeWidth="1.2" />
      <Note x={18} y={38} color={indigo}>{inverse ? 'b₁₁' : 'a₁₁'}</Note>
      <Note x={34} y={36} color={indigo}>{inverse ? 'b₁₂' : 'a₁₂'}</Note>
      <Note x={50} y={34} color={indigo}>{inverse ? 'uₓ' : 'tₓ'}</Note>
      <Note x={18} y={50} color={indigo}>{inverse ? 'b₂₁' : 'a₂₁'}</Note>
      <Note x={34} y={48} color={indigo}>{inverse ? 'b₂₂' : 'a₂₂'}</Note>
      <Note x={50} y={46} color={indigo}>{inverse ? 'uᵧ' : 'tᵧ'}</Note>
      <Note x={33} y={72}>{inverse ? 'M⁻¹' : 'M · 2×3'}</Note>
    </g>
  );
}

function ScanSurface({ movingWindow = false }: { movingWindow?: boolean }) {
  return (
    <>
      <ellipse cx="108" cy="70" rx="49" ry="4" fill="#94A3B8" fillOpacity="0.16" />
      <IsoSheet x={45} y={22} w={126} h={46} fill={slate} stroke={slate} />
      {movingWindow ? (
        <g fill={cyan} stroke={cyan} strokeWidth="1.5" strokeDasharray="4 2">
          <polygon points="56,33 88,30.5 88,53.5 56,56" fillOpacity="0.12" />
          <polygon points="104,29 136,26.5 136,49.5 104,52" fillOpacity="0.25" />
          <Arrow x={96} y={42} />
          <Note x={151} y={63} color={cyan}>3×3</Note>
        </g>
      ) : (
        <g stroke={indigo} strokeWidth="1.6" fill="none" strokeLinecap="round" strokeLinejoin="round">
          <path d="M 54 28 L 160 20 V 33 L 54 42 V 55 L 160 46" />
          <path d="m 155 43 5 3 -4 4" />
          <circle cx="54" cy="28" r="2.7" fill={indigo} />
        </g>
      )}
    </>
  );
}

const scan = isoVisual(<ScanSurface />, '按行扫描目标网格');
const edgeOutline = 'M 69 57 L 90 37 L 104 46 L 128 25 L 147 47';
const boundary = isoVisual(
  <>
    <IsoSheet x={54} y={22} w={98} h={43} fill={cyan} stroke={cyan} />
    <path d="M 70 31 L 135 25 V 48 L 70 55 Z" fill="none" stroke={green} strokeWidth="1.3" strokeDasharray="3 2" />
    <circle cx="105" cy="38" r="4" fill={green} stroke="white" strokeWidth="1.2" />
    <circle cx="170" cy="52" r="4" fill={red} stroke="white" strokeWidth="1.2" />
    <Note x={108} y={75}>0 ≤ sx &lt; W−1 ∧ 0 ≤ sy &lt; H−1</Note>
  </>,
  '检查采样点的四邻域是否完整',
);

export const affineTransformVisuals = {
  in: isoVisual(
    <>
      <ellipse cx="108" cy="69" rx="46" ry="4" fill="#94A3B8" fillOpacity="0.16" />
      <IsoSheet x={57} y={21} w={102} h={45} fill={cyan} stroke={cyan} label="H × W" />
    </>,
    '原图坐标网格',
  ),
  build: isoVisual(
    <>
      <AffineMatrix x={17} />
      <g fill={cyan} fillOpacity="0.18" stroke={cyan} strokeWidth="1.4" strokeLinejoin="round">
        <path d="M 107 30 L 122 22 L 130 38 L 115 46 Z" />
        <path d="M 142 26 H 162 V 44 H 142 Z M 147 30 H 157 V 40 H 147 Z" fillRule="evenodd" />
        <path d="M 174 44 L 182 26 H 200 L 192 44 Z" />
      </g>
      <Note x={118} y={59}>旋转</Note>
      <Note x={152} y={59}>缩放</Note>
      <Note x={187} y={59}>错切</Note>
    </>,
    '把线性部分和平移合为一个 2×3 矩阵',
  ),
  inv: isoVisual(
    <>
      <AffineMatrix x={21} />
      <AffineMatrix x={129} inverse />
      <Arrow x={108} y={33} />
      <Arrow x={108} y={44} left />
    </>,
    '求逆线性部分并反算平移',
  ),
  back: isoVisual(
    <>
      <IsoSheet x={21} y={25} w={57} h={42} fill={cyan} stroke={cyan} />
      <IsoSheet x={138} y={25} w={57} h={42} fill={indigo} stroke={indigo} />
      <path d="M 164 39 Q 111 15 49 43" fill="none" stroke={indigo} strokeWidth="1.5" strokeDasharray="4 2" />
      <path d="m 58 34 -9 9 12 -2" fill="none" stroke={indigo} strokeWidth="1.5" />
      <circle cx="49" cy="43" r="3.8" fill={amber} stroke="white" />
      <circle cx="164" cy="39" r="4" fill={indigo} stroke="white" />
      <Note x={50} y={77}>(sx, sy)</Note>
      <Note x={108} y={46} color={indigo}>M⁻¹</Note>
      <Note x={164} y={77}>(x′, y′)</Note>
    </>,
    '由目标像素反查原图的小数坐标',
  ),
  dec: boundary,
  bil: isoVisual(
    <>
      <IsoSheet x={62} y={22} w={93} h={47} fill={cyan} stroke={cyan} grid={false} />
      <path d="M 78 28 L 137 21 V 53 L 78 60 Z" fill="white" fillOpacity="0.55" stroke={cyan} strokeWidth="1.2" />
      <path d="M 78 28 L 107 43 L 137 21 M 78 60 L 107 43 L 137 53" fill="none" stroke={indigo} strokeWidth="1.35" />
      {[[78, 28], [137, 21], [78, 60], [137, 53]].map(([x, y]) => (
        <circle key={`${x}-${y}`} cx={x} cy={y} r="3.7" fill={cyan} stroke="white" />
      ))}
      <circle cx="107" cy="43" r="4.5" fill={amber} stroke="white" strokeWidth="1.2" />
      <Note x={45} y={52} color={cyan}>2×2</Note>
      <Note x={177} y={44} color={amber}>Σ wᵢIᵢ</Note>
    </>,
    '四个邻点按各自的双线性权重贡献颜色',
  ),
  zero: isoVisual(
    <>
      <IsoSheet x={58} y={21} w={100} h={45} fill={slate} stroke={slate} />
      <path d="M 58 55 L 145 46 V 12.3 L 158 11 V 56 L 58 66 Z" fill="#334155" fillOpacity="0.66" />
      <Note x={139} y={55} color="white">0</Note>
    </>,
    '超出原图时写入背景值',
  ),
  blend: isoVisual(
    <>
      <ellipse cx="108" cy="68" rx="49" ry="4" fill="#94A3B8" fillOpacity="0.16" />
      <IsoSheet x={87} y={18} w={69} h={42} fill={indigo} stroke={indigo} label="1−α" />
      <IsoSheet x={52} y={29} w={69} h={42} fill={cyan} stroke={cyan} label="α" />
      <path d="M 87 24 L 121 19 V 61 L 87 65 Z" fill={indigo} fillOpacity="0.12" />
    </>,
    '在共同画布上按 α 与 1−α 加权',
  ),
  out: isoVisual(
    <>
      <ellipse cx="108" cy="69" rx="52" ry="4" fill="#94A3B8" fillOpacity="0.16" />
      <IsoSheet x={57} y={23} w={102} h={43} fill={green} stroke={green} />
      <path d="M 63 54 L 84 38 L 102 47 L 129 24 L 153 41 V 55 L 63 63 Z" fill={green} fillOpacity="0.23" stroke={green} strokeWidth="1.2" />
      <circle cx="79" cy="33" r="4" fill={amber} fillOpacity="0.65" />
    </>,
    '已变换或融合的输出图像',
  ),
};

export const affineVisuals = {
  ...affineTransformVisuals,
  in: rgb.in,
  tensor: rgb.tensor,
  gamma: rgb.lut,
  loop: scan,
};

const gray = isoVisual(
  <>
    <ellipse cx="109" cy="69" rx="43" ry="4" fill="#94A3B8" fillOpacity="0.16" />
    <IsoSheet x={62} y={22} w={92} h={44} fill={slate} stroke={slate} label="Y · H×W" />
  </>,
  '压缩为单通道亮度',
);

function GaussianScaleSpace() {
  return (
    <>
      <ellipse cx="106" cy="70" rx="64" ry="4" fill="#94A3B8" fillOpacity="0.16" />
      {[3, 2, 1, 0].map((level) => {
        const x = 24 + level * 34;
        const y = 25 - level * 2;
        return (
          <g key={level}>
            <IsoSheet x={x} y={y} w={63} h={38} fill={cyan} stroke={cyan} grid={false} />
            <circle cx={x + 27} cy={y + 15} r={3.5 + level * 2.3} fill={indigo} fillOpacity={0.72 - level * 0.16} />
            <Note x={x + 17} y={75 - level * 2}>{`σ${level + 1}`}</Note>
          </g>
        );
      })}
    </>
  );
}

const scaleDifference = isoVisual(
  <>
    <g transform="translate(0 2)">
      <IsoSheet x={17} y={23} w={43} h={38} fill={cyan} stroke={cyan} label="G(kσ)" grid={false} />
      <IsoSheet x={69} y={23} w={43} h={38} fill={cyan} stroke={cyan} label="G(σ)" grid={false} />
      <Note x={65} y={44} color={indigo}>−</Note>
      <Arrow x={122} y={40} />
      {[2, 1, 0].map((layer) => (
        <IsoSheet key={layer} x={136 + layer * 11} y={25 - layer * 2} w={39} h={34} fill={indigo} stroke={indigo} grid={layer === 0} />
      ))}
    </g>
    <Note x={165} y={73} color={indigo}>3 DoG</Note>
  </>,
  '相邻尺度高斯图相减得到 DoG',
);

const orientation = isoVisual(
  <>
    <ellipse cx="100" cy="65" rx="49" ry="5" fill="#94A3B8" fillOpacity="0.16" />
    <g transform="translate(99 38) scale(1 .76)">
      <circle r="32" fill={cyan} fillOpacity="0.14" stroke={cyan} strokeWidth="1.7" />
      <circle r="23" fill="none" stroke={cyan} strokeOpacity="0.4" />
      {Array.from({ length: 36 }, (_, bin) => (
        <path key={bin} d={bin % 3 === 0 ? 'M 27 0 H 32' : 'M 29.5 0 H 32'} transform={`rotate(${bin * 10})`} stroke={cyan} strokeWidth="1" />
      ))}
      <path d="M 0 0 H 29" stroke={slate} strokeWidth="1.2" strokeDasharray="3 2" />
      <path d="M 0 0 L 22 -21 M 14 -19 L 22 -21 L 20 -13" stroke={indigo} strokeWidth="2.5" fill="none" strokeLinecap="round" />
    </g>
    <Note x={121} y={35} color={indigo}>θ</Note>
    <Note x={164} y={56}>36 bins</Note>
  </>,
  '主方向为梯度方向直方图的峰值',
);

const descriptor = isoVisual(
  <>
    <IsoSheet x={28} y={24} w={61} h={43} fill={cyan} stroke={cyan} grid={false} />
    <path d="M 43 21.5 V 64.5 M 58 19 V 62 M 74 16.5 V 59.5 M 28 35 L 89 25 M 28 46 L 89 36 M 28 57 L 89 47" stroke={cyan} strokeOpacity="0.55" fill="none" />
    {Array.from({ length: 16 }, (_, index) => {
      const col = index % 4;
      const row = Math.floor(index / 4);
      return (
        <path key={index} d="M -3 0 H 3 M 1 -1.7 L 3 0 L 1 1.7" transform={`translate(${35 + col * 15} ${28 + row * 11 - col * 2.5}) rotate(${-55 + (index * 11) % 75})`} stroke={indigo} strokeWidth="0.9" fill="none" />
      );
    })}
    <Arrow x={106} y={41} />
    {[15, 25, 12, 18, 32, 18, 11, 21, 10, 27, 14, 24].map((height, i) => (
      <rect key={i} x={123 + i * 5} y={54 - height} width="3.8" height={height} fill={i < 6 ? indigo : cyan} fillOpacity="0.72" />
    ))}
    <Note x={58} y={77}>4×4</Note>
    <Note x={150} y={69} color={indigo}>128D</Note>
  </>,
  '4×4 个空间格，每格 8 个方向量，共 128 维',
);

export const siftFeatureVisuals = {
  in: rgb.in,
  gray,
  gauss: isoVisual(<GaussianScaleSpace />, '模糊尺度逐级增加'),
  dog: scaleDifference,
  extrema: isoVisual(
    <>
      {[2, 1, 0].map((layer) => (
        <g key={layer} transform={`translate(${32 + layer * 47} ${22 - layer * 3})`}>
          <IsoSheet x={0} y={0} w={57} h={43} fill={indigo} stroke={indigo} />
          {[0, 1, 2].flatMap((r) => [0, 1, 2].map((c) => {
            const center = layer === 1 && r === 1 && c === 1;
            return <circle key={`${r}-${c}`} cx={10 + 18 * c} cy={8 + 14 * r - 3 * c} r={center ? 4.5 : 2.3} fill={center ? amber : indigo} fillOpacity={center ? 1 : 0.62} stroke="white" strokeWidth={center ? 1.4 : 0.6} />;
          }))}
        </g>
      ))}
      <Note x={108} y={75}>3×3×3 · 26 邻点</Note>
    </>,
    '把中心点与同层和相邻两层共 26 个邻点比较',
  ),
  ori: orientation,
  desc: descriptor,
};

type MatchMode = 'nearest' | 'sample' | 'vote' | 'drop';

function FeatureMatches({ mode }: { mode: MatchMode }) {
  const samplePairs = [
    [43, 23, 158, 20], [61, 35, 180, 30], [48, 48, 164, 45], [67, 59, 181, 53],
  ];
  const nearestPairs = [[70, 40, 148, 26], [70, 40, 180, 53]];
  const ambiguousPairs = [[70, 40, 151, 27], [70, 40, 151, 53]];
  const votePairs = [samplePairs[0], [61, 35, 150, 51], ...samplePairs.slice(2)];
  const pairs = mode === 'nearest' ? nearestPairs : mode === 'drop' ? ambiguousPairs : mode === 'vote' ? votePairs : samplePairs;
  return (
    <>
      <IsoSheet x={24} y={23} w={55} h={43} fill={cyan} stroke={cyan} />
      <IsoSheet x={137} y={23} w={55} h={43} fill={indigo} stroke={indigo} />
      {pairs.map(([x1, y1, x2, y2], index) => {
        const rejected = mode === 'drop' || (mode === 'vote' && index === 1);
        const color = rejected ? red : mode === 'sample' ? amber : mode === 'vote' ? green : indigo;
        return (
          <g key={`${x1}-${y2}`}>
            <line x1={x1} y1={y1} x2={x2} y2={y2} stroke={color} strokeWidth="1.5" strokeDasharray={rejected ? '4 3' : undefined} />
            <circle cx={x1} cy={y1} r="3.2" fill={color} stroke="white" />
            <circle cx={x2} cy={y2} r="3.2" fill={color} stroke="white" />
          </g>
        );
      })}
      {mode === 'nearest' && <><Note x={112} y={26} color={indigo}>d₁</Note><Note x={112} y={61} color={indigo}>d₂</Note></>}
      {mode === 'drop' && <path d="M 101 33 l 14 14 m 0 -14 -14 14" fill="none" stroke={red} strokeWidth="2.2" strokeLinecap="round" />}
    </>
  );
}

const matchRatio = isoVisual(
  <>
    <path d="M 34 45 H 180" stroke="#CBD5E1" strokeWidth="7" strokeLinecap="round" />
    <path d="M 34 45 H 134" stroke={green} strokeWidth="5" strokeLinecap="round" />
    <path d="M 134 45 H 180" stroke={red} strokeWidth="5" strokeLinecap="round" />
    <path d="M 134 26 V 60" stroke={slate} strokeWidth="1.4" strokeDasharray="3 2" />
    <circle cx="91" cy="45" r="5" fill="white" stroke={green} strokeWidth="2" />
    <Note x={91} y={24} color={green}>d₁/d₂ &lt; τ</Note>
    <Note x={34} y={64}>0</Note>
    <Note x={134} y={70}>τ</Note>
    <Note x={180} y={64}>1</Note>
  </>,
  '最近邻显著优于次近邻时保留匹配',
);

export const siftStitchVisuals = {
  in: {
    caption: '读取具有重叠区域的左右两张图像',
    renderSvg: (idPrefix: string) => (
      <>
        <g transform="translate(4 4) scale(.66 .8)">{siftFeatureVisuals.in?.renderSvg(`${idPrefix}-left`)}</g>
        <g transform="translate(108 4) scale(.66 .8)">{siftFeatureVisuals.in?.renderSvg(`${idPrefix}-right`)}</g>
        <Note x={65} y={75}>I₁</Note>
        <Note x={169} y={75}>I₂</Note>
      </>
    ),
  },
  dog: siftFeatureVisuals.dog,
  ori: siftFeatureVisuals.ori,
  desc: siftFeatureVisuals.desc,
  knn: isoVisual(<FeatureMatches mode="nearest" />, '每个描述子取两个最近邻'),
  ratio: matchRatio,
  drop: isoVisual(<FeatureMatches mode="drop" />, '两条连线距离相近，剔除歧义匹配'),
  sample: isoVisual(<FeatureMatches mode="sample" />, '每轮随机选取四组对应点'),
  'solve-h': isoVisual(
    <>
      <g transform="translate(0 2) scale(.62 .9)"><IsoMatrixGrid size={8} label="A · 8×8" /></g>
      <Arrow x={116} y={39} />
      <g transform="translate(110 2) scale(.61 .9)"><IsoMatrixGrid size={3} color={amber} label="H · 3×3" /></g>
    </>,
    '由 A·h=b 求解 8 个自由度，固定 H₃₃=1',
  ),
  vote: isoVisual(<FeatureMatches mode="vote" />, '绿色内点给本轮单应矩阵投票'),
  best: isoVisual(<IsoBarChart color={green} label="|inliers| > |best|" values={[0.55, 0.83]} />, '当前票数超过历史最优时更新 H*'),
  iter: isoVisual(
    <>
      <ellipse cx="108" cy="69" rx="33" ry="4" fill="#94A3B8" fillOpacity="0.16" />
      <path d="M 141 33 C 136 10 80 9 75 33 C 70 56 126 66 138 44 M 132 45 L 140 42 L 142 51" fill="none" stroke={amber} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
      <Note x={108} y={41} color={amber}>iter ≥ N</Note>
    </>,
    '未达迭代上限时返回随机抽样',
  ),
  warp: isoVisual(<IsoWarpGrid perspective samples label="H*" />, '将右图透视对齐到左图画布'),
  blend: isoVisual(
    <>
      <IsoSheet x={83} y={21} w={92} h={43} fill={indigo} stroke={indigo} />
      <IsoSheet x={41} y={26} w={92} h={43} fill={cyan} stroke={cyan} />
      {[0.14, 0.21, 0.29, 0.37, 0.45].map((opacity, index) => {
        const x = 85 + 9 * index;
        const y = 23 - index;
        return <path key={opacity} d={`M ${x} ${y} l 9 -1 v 40 l -9 1 Z`} fill={indigo} fillOpacity={opacity} />;
      })}
      <Note x={108} y={75}>w₁ → 1−w₁</Note>
    </>,
    '重叠区沿距离权重逐渐过渡',
  ),
  out: isoVisual(
    <>
      <ellipse cx="108" cy="70" rx="80" ry="4" fill="#94A3B8" fillOpacity="0.16" />
      <IsoSheet x={23} y={26} w={170} h={41} fill={cyan} stroke={cyan} grid={false} />
      <path d="M 23 56 L 54 34 L 78 45 L 113 29 L 139 35 L 165 23 L 193 38 V 57 L 23 67 Z" fill={green} fillOpacity="0.24" stroke={green} strokeWidth="1.3" />
      <circle cx="86" cy="29" r="4.5" fill={amber} fillOpacity="0.7" />
    </>,
    '裁去黑边后的连续宽幅全景',
  ),
};

export const convolutionVisuals = {
  in: rgb.in,
  gray,
  k: isoVisual(
    <>
      <IsoSheet x={74} y={19} w={68} h={52} fill={indigo} stroke={indigo} />
      {[1, 2, 1, 2, 4, 2, 1, 2, 1].map((weight, index) => {
        const col = index % 3;
        const row = Math.floor(index / 3);
        return <Note key={index} x={86 + 22 * col} y={30 + 17 * row - 3.3 * col} color={indigo}>{String(weight)}</Note>;
      })}
      <Note x={158} y={48}>3×3</Note>
    </>,
    '以 3×3 高斯核为例，中心权重最大',
  ),
  slide: isoVisual(<ScanSurface movingWindow />, '以当前像素为中心取 3×3 邻域'),
  mac: isoVisual(<IsoConvFrustum label="Σ K·I" />, '邻域像素与核权重逐项乘加'),
  norm: isoVisual(
    <>
      <IsoBarChart mode="bars" values={[0.85, 0.53, 0.33, 0.2]} label="acc ÷ Z" />
      <path d="M 169 18 V 57 M 164 22 L 169 18 L 174 22 M 164 53 L 169 57 L 174 53" stroke={cyan} strokeWidth="1.4" fill="none" />
    </>,
    '按归一化因子 Z 缩放响应',
  ),
  more: scan,
  grad: isoVisual(
    <>
      <IsoSheet x={37} y={24} w={58} h={42} fill={cyan} stroke={cyan} grid={false} />
      <IsoSheet x={118} y={24} w={58} h={42} fill={indigo} stroke={indigo} grid={false} />
      <path d="M 56 22 V 62 M 64 21 V 61 M 72 19 V 59" stroke={cyan} strokeWidth="2" strokeOpacity="0.58" />
      <path d="M 121 38 L 174 29 M 121 46 L 174 37 M 121 54 L 174 45" stroke={indigo} strokeWidth="2" strokeOpacity="0.53" />
      <Note x={65} y={76} color={cyan}>Gₓ</Note>
      <Note x={147} y={76} color={indigo}>Gᵧ</Note>
    </>,
    '分别测量横向和纵向的亮度变化',
  ),
  mag: isoVisual(
    <>
      <IsoSheet x={60} y={22} w={96} h={44} fill={indigo} stroke={indigo} />
      <path d={edgeOutline} fill="none" stroke={indigo} strokeOpacity="0.23" strokeWidth="8" strokeLinejoin="round" />
      <path d={edgeOutline} fill="none" stroke={indigo} strokeWidth="2.1" strokeLinejoin="round" />
      <Note x={176} y={41} color={indigo}>‖G‖₂</Note>
    </>,
    '把两个方向分量合成为梯度幅值',
  ),
  th: isoVisual(
    <>
      <g transform="translate(8 3) scale(.86 .86)"><IsoBarChart values={[0.20, 0.46, 0.67, 0.91]} color={green} /></g>
      <path d="M 48 34 H 171" stroke={amber} strokeWidth="1.55" strokeDasharray="4 2" />
      <Note x={190} y={37} color={amber}>T</Note>
      <Note x={106} y={74}>0.45 · G ≥ T</Note>
    </>,
    '达到阈值的响应进入边缘图',
  ),
  edge: isoVisual(
    <>
      <IsoSheet x={60} y={22} w={96} h={44} fill={green} stroke={green} />
      <path d={edgeOutline} fill="none" stroke={green} strokeWidth="4" strokeLinejoin="round" />
      <path d={edgeOutline} fill="none" stroke="white" strokeWidth="2" strokeLinejoin="round" />
    </>,
    '保留高响应边缘',
  ),
  bg: isoVisual(<IsoSheet x={60} y={22} w={96} h={44} fill={slate} stroke={slate} label="0" />, '未达阈值的背景响应置零'),
};
