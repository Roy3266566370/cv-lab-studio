import type { ReactNode } from 'react';
import {
  IsoBarChart, IsoBoxStage, IsoCluster, IsoCube, IsoMatrixGrid, IsoSheet, IsoStack, isoVisual,
} from '../../components/workbench/isoPrimitives';

const blue = '#2563EB';
const gray = '#64748B';
const teal = '#0891B2';
const green = '#059669';
const violet = '#7C3AED';
const amber = '#D97706';
const red = '#DC2626';

function DiagramLabel({ x = 108, y = 76, children }: { x?: number; y?: number; children: string }) {
  return <text x={x} y={y} textAnchor="middle" fontSize="9" fontFamily="var(--font-mono)" fill="#475569">{children}</text>;
}

function DetectionPlane({ color = blue, label, children }: { color?: string; label: string; children: ReactNode }) {
  return (
    <g>
      <ellipse cx="108" cy="66" rx="70" ry="5" fill="#94A3B8" opacity=".16" />
      <IsoSheet x={50} y={18} w={116} h={50} fill={color} stroke={color} grid={false} />
      <g transform="matrix(1 -.0862 0 1 50 18)">{children}</g>
      <DiagramLabel>{label}</DiagramLabel>
    </g>
  );
}

function People({ grayscale = false }: { grayscale?: boolean }) {
  return (
    <g>
      {[18, 45, 71, 97].map((x, index) => {
        const y = 15 + (index % 2) * 6;
        const color = grayscale ? gray : [gray, teal, violet, amber][index];
        return (
          <g key={x} stroke={color} strokeWidth="1.2" fill={color} fillOpacity=".24">
            <ellipse cx={x} cy={y} rx="6.2" ry="7" />
            <path d={`M${x - 11} ${y + 19}q1-9 11-9t11 9Z`} />
          </g>
        );
      })}
    </g>
  );
}

function Road() {
  return (
    <g>
      <path d="M0 24 39 16 63 25 90 16 116 18V50H0Z" fill={teal} fillOpacity=".14" />
      <path d="M16 50 49 19H74L107 50Z" fill={gray} fillOpacity=".24" />
      <path d="M64 19V50M43 33H83" fill="none" stroke="#FFFFFF" strokeWidth="1.4" strokeDasharray="5 4" />
      <path d="M32 42l4-9h15l5 9ZM73 29l3-7h11l3 7Z" fill={amber} fillOpacity=".23" stroke={amber} strokeWidth="1.4" strokeLinejoin="round" />
    </g>
  );
}

function Shapes() {
  return (
    <g strokeWidth="1.4" fillOpacity=".24">
      <circle cx="27" cy="29" r="10" fill={teal} stroke={teal} />
      <path d="M58 13 70 35H46Z" fill={violet} stroke={violet} />
      <rect x="80" y="16" width="20" height="18" fill={amber} stroke={amber} />
    </g>
  );
}

function HaarTemplates() {
  return (
    <g>
      <IsoSheet x={33} y={25} w={62} h={32} fill={gray} stroke={gray} grid={false} />
      <IsoSheet x={120} y={25} w={62} h={32} fill={gray} stroke={gray} grid={false} />
      <g transform="matrix(1 -.1613 0 1 33 25)" stroke={gray} strokeWidth=".75">
        <rect x="0" y="0" width="62" height="16" fill="#F8FAFF" />
        <rect x="0" y="16" width="62" height="16" fill="#475569" />
      </g>
      <g transform="matrix(1 -.1613 0 1 120 25)" stroke={gray} strokeWidth=".75">
        <rect x="0" y="0" width="62" height="32" fill="#F8FAFF" />
        <rect x="21" y="0" width="20" height="32" fill="#475569" />
      </g>
      <DiagramLabel x={64} y={69}>+ −</DiagramLabel>
      <DiagramLabel x={151} y={69}>+ − +</DiagramLabel>
    </g>
  );
}

function Cascade({ stage }: { stage: 0 | 1 | 2 }) {
  const stages = [
    { x: 40, y: 19, h: 46, count: '2' },
    { x: 89, y: 25, h: 34, count: '10' },
    { x: 138, y: 31, h: 22, count: '25' },
  ];
  return (
    <g>
      <path d="M40 19 177 21V43L40 65Z" fill={gray} fillOpacity=".09" stroke={gray} strokeWidth="1" strokeDasharray="3 2" />
      {stages.map(({ x, y, h, count }, index) => (
        <IsoSheet key={count} x={x} y={y} w={39} h={h} fill={index === stage ? teal : gray} stroke={index === stage ? teal : gray} fillOpacity={index === stage ? .27 : .12} label={count} grid={false} />
      ))}
      <path d="M57 59V67m-3-3 3 3 3-3M106 53V67m-3-3 3 3 3-3M156 48V67m-3-3 3 3 3-3" fill="none" stroke={red} strokeWidth="1" strokeDasharray="2 1" />
      <DiagramLabel>{`score${stage + 1} ≥ τ${stage + 1}`}</DiagramLabel>
    </g>
  );
}

function RejectedBox({ label, thin = false }: { label: string; thin?: boolean }) {
  return (
    <DetectionPlane color={gray} label={label}>
      <rect x={thin ? 56 : 28} y="11" width={thin ? 3 : 61} height="30" rx="1" fill={red} fillOpacity=".12" stroke={red} strokeWidth="1.4" strokeDasharray="3 2" />
      <path d="M85 17 103 35m0-18L85 35" fill="none" stroke={red} strokeWidth="2" strokeLinecap="round" />
    </DetectionPlane>
  );
}

function GridLines({ size, width = 116, height = 50, color = gray }: {
  size: number; width?: number; height?: number; color?: string;
}) {
  const lines = Array.from({ length: size - 1 }, (_, index) => {
    const fraction = (index + 1) / size;
    return `M${width * fraction} 0V${height}M0 ${height * fraction}H${width}`;
  });
  return <path d={lines.join(' ')} fill="none" stroke={color} strokeWidth={size > 20 ? '.35' : '.65'} strokeOpacity={size > 20 ? '.32' : '.37'} />;
}

function HogCells({ mode }: { mode: 'gradient' | 'vote' | 'block' }) {
  if (mode === 'vote') {
    return (
      <g>
        <IsoSheet x={25} y={20} w={56} h={42} fill={teal} stroke={teal} grid={false} />
        <g transform="matrix(1 -.1786 0 1 25 20)">
          <GridLines size={8} width={56} height={42} color={teal} />
          <path d="M12 31 23 20m-4 0h4v4M34 24 45 13m-4 0h4v4M23 35 41 31m-4-2 4 2-3 4" fill="none" stroke={teal} strokeWidth="1.5" />
        </g>
        <g transform="translate(44 0) scale(.78)">
          <IsoBarChart color={violet} mode="rose" label="9 bins" />
        </g>
        <DiagramLabel x={52} y={73}>8 × 8</DiagramLabel>
      </g>
    );
  }
  return (
    <DetectionPlane color={teal} label={mode === 'gradient' ? '(Gₓ, Gᵧ)' : '2 × 2 × 9 = 36D'}>
      {mode === 'gradient' ? (
        <g>
          <GridLines size={6} color={teal} />
          <path d="M58 27H85m-5-4 5 4-5 4" fill="none" stroke={blue} strokeWidth="2.1" />
          <path d="M58 27V7m-4 5 4-5 4 5" fill="none" stroke={violet} strokeWidth="2.1" />
          <path d="M58 27 78 11m-6 1 6-1-2 6" fill="none" stroke={green} strokeWidth="1.7" />
          <circle cx="58" cy="27" r="2" fill={teal} />
        </g>
      ) : (
        <g fillOpacity=".2" strokeWidth=".8">
          <path d="M0 0H58V25H0Z" fill={teal} stroke={teal} />
          <path d="M58 0H116V25H58Z" fill={violet} stroke={violet} />
          <path d="M0 25H58V50H0Z" fill={blue} stroke={blue} />
          <path d="M58 25H116V50H58Z" fill={amber} stroke={amber} />
          <path d="M18 20 38 7m-7 2 7-2-3 6M76 20 96 7m-7 2 7-2-3 6M18 44 38 31m-7 2 7-2-3 6M76 44 96 31m-7 2 7-2-3 6" fill="none" stroke={teal} strokeWidth="1.4" />
        </g>
      )}
    </DetectionPlane>
  );
}

function ScoreGate({ label, rejected = false }: { label: string; rejected?: boolean }) {
  const scores = [30, 55, 80, 44];
  return (
    <g>
      <IsoSheet x={45} y={19} w={126} h={49} fill={gray} stroke={gray} fillOpacity={.12} grid={false} />
      {scores.map((score, i) => (
        <rect key={score} x="56" y={24 + i * 9} width={rejected ? score / 2 : score} height="5" rx="1" fill={!rejected && score >= 50 ? green : gray} opacity=".73" />
      ))}
      <path d="M106 18V61" stroke={amber} strokeWidth="1.6" strokeDasharray="3 2" />
      <DiagramLabel>{label}</DiagramLabel>
    </g>
  );
}

function HeatCut({ suppressed = false }: { suppressed?: boolean }) {
  return (
    <g>
      <IsoSheet x={49} y={40} w={118} h={28} fill={teal} stroke={teal} fillOpacity={.15} />
      <path d="M50 57Q63 56 70 45Q78 34 85 56Q96 55 112 25Q122 7 136 38Q142 52 167 46" fill={teal} fillOpacity={suppressed ? '.07' : '.16'} stroke={teal} strokeWidth="1.5" />
      <path d="M48 39 171 28" fill="none" stroke={amber} strokeWidth="1.7" strokeDasharray="4 2" />
      {suppressed && <path d="M68 43 81 55m0-12L68 55" fill="none" stroke={red} strokeWidth="1.7" />}
      <DiagramLabel>{suppressed ? 'heat < T' : 'heat ≥ T'}</DiagramLabel>
    </g>
  );
}

function DetectionGrid({ size, color, label, boxSize }: { size: number; color: string; label: string; boxSize?: number }) {
  return (
    <DetectionPlane color={color} label={label}>
      <GridLines size={size} color={color} />
      <rect x={58 - 116 / size} y={25 - 50 / size} width={116 / size} height={50 / size} fill={color} opacity=".37" />
      {boxSize && <rect x={58 - boxSize / 2} y={25 - boxSize / 3} width={boxSize} height={boxSize * 2 / 3} fill={color} fillOpacity=".11" stroke={color} strokeWidth="1.35" strokeDasharray="3 2" />}
    </DetectionPlane>
  );
}

function DecodeBoxes({ mode }: { mode: 'yolov1' | 'yolov3' | 'rpn' }) {
  const color = mode === 'yolov1' ? blue : violet;
  const label = { yolov1: '(g + Δ) / 7 × 448', yolov3: '(tₓ, tᵧ, t𝓌, tₕ)', rpn: 'P(fg), Δbox' }[mode];
  return (
    <DetectionPlane color={color} label={label}>
      <GridLines size={7} color={color} />
      <path d="M58 25 70 19m-5 0h5l-3 4" fill="none" stroke={color} strokeWidth="1.7" />
      <rect x="36" y="12" width="44" height="27" fill="none" stroke={gray} strokeDasharray="3 2" />
      <rect x="45" y="5" width="50" height="28" fill={color} fillOpacity=".12" stroke={color} strokeWidth="1.4" />
      <circle cx="70" cy="19" r="2" fill={color} />
    </DetectionPlane>
  );
}

function RoiAlignment() {
  return (
    <g>
      <IsoSheet x={25} y={25} w={59} h={38} fill={teal} stroke={teal} grid={false} />
      <g transform="matrix(1 -.1695 0 1 25 25)">
        <GridLines size={5} width={59} height={38} color={teal} />
        <rect x="9.5" y="6" width="37" height="23" fill={amber} fillOpacity=".16" stroke={amber} strokeWidth="1.3" />
        <g fill={amber}>
          <circle cx="19" cy="12" r="1.6" /><circle cx="36" cy="12" r="1.6" />
          <circle cx="19" cy="22" r="1.6" /><circle cx="36" cy="22" r="1.6" />
        </g>
      </g>
      <path d="M89 39H117m-5-4 5 4-5 4" fill="none" stroke={teal} strokeWidth="1.5" />
      <IsoSheet x={125} y={26} w={60} h={36} fill={violet} stroke={violet} grid={false} />
      <IsoSheet x={130} y={22} w={60} h={36} fill={violet} stroke={violet} grid={false} />
      <g transform="matrix(1 -.1667 0 1 130 22)"><GridLines size={7} width={60} height={36} color={violet} /></g>
      <DiagramLabel x={54} y={73}>RoI</DiagramLabel>
      <DiagramLabel x={158} y={73}>7 × 7</DiagramLabel>
    </g>
  );
}

function InstanceMask({ output = false }: { output?: boolean }) {
  return (
    <DetectionPlane color={violet} label={output ? 'Box + Mask' : '28 × 28'}>
      {!output && <GridLines size={28} color={violet} />}
      <path d="M48 6H64V13H70V20H79V29H70V41H58V35H52V44H40V31H33V21H42V13H48Z" fill={violet} fillOpacity=".28" stroke={violet} strokeWidth="1.5" />
      {output && <rect x="30" y="4" width="53" height="42" fill="none" stroke={green} strokeWidth="1.7" />}
    </DetectionPlane>
  );
}

function CellVector() {
  return (
    <g>
      {[violet, teal, amber].map((color, group) => (
        <g key={color}>
          {Array.from({ length: 5 }, (_, index) => (
            <IsoSheet key={index} x={32 + group * 52 + index * 9} y={36 - group * 3} w={9} h={20} dy={2} fill={color} stroke={color} fillOpacity={.21} strokeWidth={.9} grid={false} />
          ))}
          <DiagramLabel x={54 + group * 52} y={70}>{['C(5)', 'B₁(5)', 'B₂(5)'][group]}</DiagramLabel>
        </g>
      ))}
    </g>
  );
}

function PredictionTensor() {
  return (
    <g>
      <ellipse cx="108" cy="66" rx="56" ry="4" fill="#94A3B8" opacity=".16" />
      <path d="M66 23 98 12H150L118 23Z" fill={blue} fillOpacity=".16" stroke={blue} strokeWidth="1.4" />
      <path d="M118 23 150 12V52L118 63Z" fill={blue} fillOpacity=".27" stroke={blue} strokeWidth="1.4" />
      <rect x="66" y="23" width="52" height="40" fill={blue} fillOpacity=".21" stroke={blue} strokeWidth="1.4" />
      <g transform="translate(66 23)"><GridLines size={7} width={52} height={40} color={blue} /></g>
      <path d="M126 60V20M134 57V18M142 55V15" fill="none" stroke={blue} strokeWidth=".8" opacity=".36" />
      <rect x={66 + 52 * 4 / 7} y={23 + 40 * 2 / 7} width={52 / 7} height={40 / 7} fill={violet} opacity=".58" />
      <DiagramLabel>7 × 7 × 15</DiagramLabel>
    </g>
  );
}

function PyramidWindows() {
  return (
    <g>
      {[
        { x: 113, y: 17, w: 45, h: 27, scale: .65, color: violet },
        { x: 85, y: 24, w: 56, h: 34, scale: .8, color: teal },
        { x: 50, y: 31, w: 68, h: 40, scale: 1, color: amber },
      ].map(({ x, y, w, h, scale, color }) => (
        <g key={x}>
          <IsoSheet x={x} y={y} w={w} h={h} fill={color} stroke={color} />
          <g transform={`translate(${x + w * .36} ${y + h * .31}) scale(${scale}) skewY(-8)`}>
            <rect width="21" height="13" fill={color} fillOpacity=".18" stroke={color} strokeWidth="1.4" strokeDasharray="3 2" />
          </g>
        </g>
      ))}
      <DiagramLabel x={149}>x, y, s</DiagramLabel>
    </g>
  );
}

function LossBars() {
  return (
    <g>
      <IsoSheet x={42} y={22} w={133} h={44} fill={gray} stroke={gray} fillOpacity={.1} grid={false} />
      {[
        { name: 'box', color: blue, height: 29 },
        { name: 'obj', color: green, height: 16 },
        { name: 'noobj', color: amber, height: 22 },
        { name: 'class', color: violet, height: 11 },
      ].map(({ name, color, height }, i) => (
        <g key={name}>
          <IsoSheet x={54 + i * 32} y={56 - height - 2 * i} w={19} h={height} dy={3} fill={color} stroke={color} grid={false} />
          <DiagramLabel x={63 + i * 32} y={74}>{name}</DiagramLabel>
        </g>
      ))}
    </g>
  );
}

export const VJ_VISUALS = {
  in: isoVisual(<DetectionPlane label="H × W × 3"><People /></DetectionPlane>),
  gray: isoVisual(<DetectionPlane color={gray} label="H × W"><People grayscale /></DetectionPlane>),
  ii: isoVisual(<IsoMatrixGrid color={blue} mode="integral" label="D − B − C + A" />),
  win: isoVisual(<IsoBoxStage color={amber} mode="windows" label="x, y, s" />),
  haar: isoVisual(<HaarTemplates />),
  ab: isoVisual(<IsoBarChart color={violet} label="α₁, α₂, …, αₜ" values={[.8, .49, .6, .28, .37, .22]} />),
  s1: isoVisual(<Cascade stage={0} />),
  s2: isoVisual(<Cascade stage={1} />),
  s3: isoVisual(<Cascade stage={2} />),
  face: isoVisual(
    <DetectionPlane color={green} label="Face">
      <People grayscale />
      <path d="M9 6H27V25H9ZM62 6H80V25H62Z" fill="none" stroke={green} strokeWidth="1.7" />
    </DetectionPlane>,
  ),
  rej: isoVisual(<RejectedBox label="score < τ" />),
};

const hogFeatureVisuals = {
  in: isoVisual(<DetectionPlane label="H × W × 3"><Road /></DetectionPlane>),
  gray: isoVisual(<g><IsoSheet x={54} y={21} w={108} h={45} fill={gray} stroke={gray} /><DiagramLabel>H × W × 1</DiagramLabel></g>),
  grad: isoVisual(<HogCells mode="gradient" />),
  cell: isoVisual(<HogCells mode="vote" />),
  block: isoVisual(<HogCells mode="block" />),
};

export const HOG_DESCRIPTOR_VISUALS = {
  ...hogFeatureVisuals,
  'norm-check': isoVisual(
    <g>
      <IsoSheet x={45} y={25} w={126} h={34} fill={teal} stroke={teal} grid={false} />
      <path d="M56 46 160 38" fill="none" stroke={gray} strokeWidth="1.2" />
      <path d="M56 46 133 40" fill="none" stroke={teal} strokeWidth="4" />
      <path d="M84 31V53" stroke={amber} strokeWidth="1.6" strokeDasharray="3 2" />
      <DiagramLabel x={84} y={69}>ε</DiagramLabel>
      <DiagramLabel x={135} y={69}>‖v‖₂</DiagramLabel>
    </g>,
  ),
  norm: isoVisual(<IsoBarChart color={teal} mode="vector" label="36D · ‖v̂‖₂ = 1" values={Array.from({ length: 36 }, (_, i) => [.42, .61, .8, .61, .38, .25, .19, .23, .29][i % 9])} />),
  flat: isoVisual(<g><IsoSheet x={51} y={24} w={114} h={35} fill={gray} stroke={gray} label="[0, 0, …, 0]" /><DiagramLabel>36D</DiagramLabel></g>),
};

export const HOG_VISUALS = {
  ...hogFeatureVisuals,
  win: isoVisual(<PyramidWindows />),
  svm: isoVisual(<IsoCluster color={blue} mode="margin" label="wᵀx + b" />),
  hit: isoVisual(<IsoBoxStage color={amber} mode="windows" label="+1 / window" />),
  heat: isoVisual(<IsoBoxStage color={amber} mode="heat" label="Σ hits" />),
  th: isoVisual(<HeatCut />),
  out: isoVisual(<IsoBoxStage color={green} mode="result" label="Connected regions" />),
  neg: isoVisual(<RejectedBox label="wᵀx + b < 0" />),
  fp: isoVisual(<HeatCut suppressed />),
};

const ranks = isoVisual(<IsoBarChart color={teal} label="s₁ ≥ s₂ ≥ s₃" values={[.95, .78, .62, .44, .27]} />);
const nms = isoVisual(<IsoBoxStage color={green} mode="nms" label="IoU > τ" />);
const confident = isoVisual(<ScoreGate label="Score ≥ τ" />);
const lowScore = isoVisual(<ScoreGate label="Score < τ" rejected />);

export const YOLO2_VISUALS = {
  scale: isoVisual(<IsoStack layers={5} pyramid color={amber} />),
  darknet: isoVisual(<>
    {[32, 68, 104, 140, 176].map((x, i) =>
      <IsoSheet key={x} x={x - 12} y={16 + i * 4} w={26} h={52 - i * 8}
        fill={i % 2 ? teal : amber} stroke={i % 2 ? teal : amber} />)}
  </>),
  reorg: isoVisual(<>
    <IsoSheet x={32} y={20} w={50} h={48} fill={teal} stroke={teal} grid={false} />
    <path d="M32 44l50 -10M57 15v48M91 39h23l-6 -5m6 5l-6 5" stroke={teal} fill="none" strokeWidth={2} />
    {[amber, green, blue, violet].map((color, i) =>
      <IsoSheet key={color} x={126 + i * 12} y={25 + i * 4} w={29} h={30} fill={color} stroke={color} />)}
  </>),
  cluster: isoVisual(<>
    <IsoSheet x={44} y={17} w={128} h={52} fill={amber} stroke={amber} />
    {[[14, 12], [28, 21], [21, 43], [63, 26], [84, 49]].map(([w, h], i) =>
      <rect key={w} x={108 - w / 2} y={38 - h / 2} width={w} height={h}
        stroke={[green, blue, violet, teal, amber][i]} strokeWidth={1.6} fill="none" />)}
  </>),
  tensor: isoVisual(<IsoCube depth={44} color={amber} />),
  decode: isoVisual(<>
    <IsoSheet x={42} y={21} w={132} h={48} fill={teal} stroke={teal} />
    <rect x={78} y={19} width={60} height={40} fill={green} fillOpacity=".12" stroke={green} strokeWidth={2} />
    <rect x={127} y={12} width={60} height={40} fill="none" stroke="#E11D48" strokeDasharray="4 2" strokeWidth={2} />
    <circle cx={108} cy={39} r={4} fill={green} /><circle cx={157} cy={32} r={4} fill="#E11D48" />
  </>),
  nms: isoVisual(<IsoBoxStage mode="nms" color={amber} />),
  voc: isoVisual(<IsoBarChart color={amber} values={[3.4, 5.8, 9.5, 9.2, 9.6, 14.4, 15.4, 16.8, 18.6]} />),
};

export const YOLO3_VISUALS = {
  in: isoVisual(<DetectionPlane label="H × W × 3"><Road /></DetectionPlane>),
  lb: isoVisual(
    <DetectionPlane color={gray} label="416 × 416">
      <path d="M0 0H116V8H0ZM0 42H116V50H0Z" fill={gray} opacity=".33" />
      <g transform="translate(0 8) scale(1 .68)"><Road /></g>
    </DetectionPlane>,
  ),
  bb: isoVisual(<IsoCube color={violet} label="Darknet-53" depth={35} height={38} />),
  s13: isoVisual(<DetectionGrid size={13} color={violet} label="13 × 13 · stride 32" boxSize={44} />),
  s26: isoVisual(<DetectionGrid size={26} color={blue} label="26 × 26 · stride 16" boxSize={28} />),
  s52: isoVisual(<DetectionGrid size={52} color={teal} label="52 × 52 · stride 8" boxSize={14} />),
  dec: isoVisual(<DecodeBoxes mode="yolov3" />),
  conf: confident,
  low: lowScore,
  sort: ranks,
  nms,
  sup: isoVisual(<IsoBoxStage color={red} mode="nms" label="Suppressed" />),
  out: isoVisual(<IsoBoxStage color={green} mode="result" label="Detections" />),
};

const rcnnVisuals = {
  in: isoVisual(<DetectionPlane label="H × W × 3"><Road /></DetectionPlane>),
  bb: isoVisual(<IsoCube color={violet} depth={35} label="C2–C5" />),
  fpn: isoVisual(<IsoStack color={teal} pyramid layers={5} label="P2–P6" />),
  anc: isoVisual(
    <DetectionPlane color={blue} label="3 scales × 3 ratios">
      {[16, 25, 34].map((height, scale) => (
        <g key={height} fill="none" stroke={[teal, blue, violet][scale]} strokeWidth="1.1">
          {[.78, 1, 1.48].map(ratio => (
            <rect key={ratio} x={58 - height * ratio / 2} y={25 - height / 2} width={height * ratio} height={height} strokeDasharray={ratio === 1 ? undefined : '3 2'} />
          ))}
        </g>
      ))}
      <circle cx="58" cy="25" r="2.2" fill={amber} />
    </DetectionPlane>,
  ),
  rpn: isoVisual(<DecodeBoxes mode="rpn" />),
  prop: isoVisual(<IsoBoxStage color={amber} mode="windows" label="Top-K" />),
  roi: isoVisual(<RoiAlignment />),
  cls: isoVisual(<IsoBarChart color={blue} label="P(class | RoI)" values={[.94, .61, .43, .25, .14]} />),
  box: isoVisual(
    <DetectionPlane color={teal} label="Δx, Δy, Δw, Δh">
      <rect x="25" y="12" width="49" height="31" fill="none" stroke={gray} strokeDasharray="3 2" />
      <rect x="41" y="7" width="49" height="28" fill={green} fillOpacity=".14" stroke={green} strokeWidth="1.5" />
      <path d="M49 28 66 21m-6-1 6 1-4 4" fill="none" stroke={green} strokeWidth="1.6" />
    </DetectionPlane>,
  ),
};

export const RCNN_VISUALS = {
  ...rcnnVisuals,
  mask: isoVisual(<InstanceMask />),
  out: isoVisual(<InstanceMask output />),
};

export const FASTER_RCNN_VISUALS = {
  ...rcnnVisuals,
  out: isoVisual(<IsoBoxStage color={green} mode="result" label="Class + Box" />),
};

export const YOLO1_VISUALS = {
  in: isoVisual(<DetectionPlane label="448 × 448"><Shapes /></DetectionPlane>),
  net: isoVisual(<IsoCube color={violet} depth={33} height={40} label="CNN" />),
  t: isoVisual(<PredictionTensor />),
  cell: isoVisual(<DetectionGrid size={7} color={blue} label="1 × 1 × 15" />),
  split: isoVisual(<CellVector />),
  dec: isoVisual(<DecodeBoxes mode="yolov1" />),
  deg: isoVisual(<RejectedBox label="min(w, h) ≤ .01" thin />),
  conf: confident,
  nms,
  out: isoVisual(
    <DetectionPlane color={green} label="Pred. / Ground truth">
      <Shapes />
      <path d="M13 17H40V42H13ZM43 9H73V38H43ZM77 12H103V38H77Z" fill="none" stroke="#FFFFFF" strokeWidth="1.6" />
      <path d="M15 18H39V40H15ZM46 10H72V37H46ZM78 13H101V36H78Z" fill="none" stroke={green} strokeWidth="1.6" />
    </DetectionPlane>,
  ),
  bad: isoVisual(<RejectedBox label="N_total − N_valid" thin />),
  low: lowScore,
  loss: isoVisual(<LossBars />),
};
