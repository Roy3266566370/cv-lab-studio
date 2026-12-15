import {
  IsoBarChart, IsoCluster, IsoConvFrustum, IsoCube, IsoSheet, IsoStack, isoVisual,
} from '../../components/workbench/isoPrimitives';

const blue = '#2563EB';
const gray = '#64748B';
const green = '#059669';
const amber = '#D97706';
const red = '#DC2626';
const violet = '#7C3AED';
const teal = '#0891B2';

function DiagramLabel({ x = 108, y = 76, children }: { x?: number; y?: number; children: string }) {
  return <text x={x} y={y} textAnchor="middle" fontSize="9" fontFamily="var(--font-mono)" fill="#475569">{children}</text>;
}

function Scene({ mode }: { mode: 'smooth' | 'superpixels' | 'rider' | '32s' | '16s' | '8s' }) {
  const masks = mode === '32s' || mode === '16s' || mode === '8s';
  const foreground = {
    '32s': 'M48 9H72V22H79V45H34V32H48Z',
    '16s': 'M49 8H64V14H69V23H78V34H86V44H64V38H50V45H29V33H41V24H47Z',
    '8s': 'M51 7 61 7 65 12 64 18 59 22 66 24 72 26 75 32 83 30 88 37 87 44 80 47 73 44 70 38 63 39 57 34 51 36 47 44 38 47 30 44 29 36 34 31 42 31 47 24 49 18 47 13Z',
  };
  return (
    <g>
      <ellipse cx="108" cy="66" rx="71" ry="5" fill="#94A3B8" opacity="0.16" />
      <IsoSheet x={50} y={19} w={116} h={50} fill={blue} stroke={blue} grid={false} />
      <g transform="matrix(1 -.0862 0 1 50 19)">
        <path d="M1 27 18 13 31 23 46 18 76 31 98 19 115 24V49H1Z" fill="#0D9488" fillOpacity=".24" />
        <path d="M53 28H76L115 46V49H19Z" fill="#F59E0B" fillOpacity=".28" />
        {mode === 'rider' && (
          <g stroke={violet} strokeWidth="2" strokeLinejoin="round" strokeLinecap="round">
            <circle cx="37" cy="39" r="8" fill="#F8FAFF" />
            <circle cx="79" cy="39" r="8" fill="#F8FAFF" />
            <path d="M37 39 48 27 53 39H37M53 39 67 28 79 39M50 27H67L69 24" fill="none" />
            <path d="M53 10 61 13 57 22 66 26 69 25M57 22 48 29 53 36" fill="none" strokeWidth="4" />
            <circle cx="56" cy="9" r="4.3" fill="#A78BFA" strokeWidth="1.3" />
          </g>
        )}
        {masks && (
          <path d={foreground[mode]} stroke={violet} strokeWidth="1.3" fill={violet} fillOpacity=".27" />
        )}
        {mode === 'smooth' && (
          <path d="M0 26 18 13 31 23 46 18 76 31 98 19 116 25M19 50 53 28H76L116 46" fill="none" stroke={teal} strokeOpacity=".65" strokeWidth="1.3" />
        )}
        {mode === 'superpixels' && (
          <path d="M0 13 19 12 24 4 42 0M19 12 18 21 30 27 30 40 23 50M0 30 18 21M24 4 19 0M30 27 45 18 43 9 55 0M43 9 57 14 68 8 68 0M45 18 54 27 49 38 30 40M57 14 54 27 74 30 83 20 68 8M49 38 56 50M74 30 70 43 79 50M70 43 49 38M83 20 99 18 103 5 116 0M99 18 105 31 116 32M105 31 91 40 91 50M91 40 74 30M91 40 106 46 116 42" fill="none" stroke="#0F766E" strokeWidth="1.1" />
        )}
      </g>
      <DiagramLabel>{masks ? mode : mode === 'rider' ? 'H × W × 3' : 'H × W'}</DiagramLabel>
    </g>
  );
}

function DriftPaths({ mode }: { mode: 'seed' | 'vector' | 'move' | 'converge' | 'peak' | 'all' | 'merge' }) {
  const center = mode === 'peak' || mode === 'all' || mode === 'merge';
  const trajectory = mode === 'move' || mode === 'converge' || center;
  const points = [[69, 45], [73, 34], [79, 51], [87, 41], [92, 33], [99, 48], [101, 38], [111, 37],
    [118, 45], [122, 30], [131, 35], [134, 24], [140, 42], [143, 29], [149, 35], [151, 23]];
  return (
    <g>
      <IsoSheet x={51} y={20} w={116} h={44} fill={teal} stroke={teal} />
      {points.map(([x, y]) => <circle key={x} cx={x} cy={y} r="2.4" fill={x < 110 ? teal : violet} opacity={center ? '.53' : '.36'} />)}
      {mode === 'seed' && <circle cx="69" cy="45" r="5.2" fill="#FFFFFF" stroke={teal} strokeWidth="2" />}
      {(mode === 'vector' || trajectory) && (
        <g fill="none" stroke={teal} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
          <path d="M69 49 92 39m-7-1 7 1-4 6" />
          {trajectory && <path d="M92 39 104 40 110 37m-5-1 5 1-2 4" opacity=".7" />}
          {mode === 'converge' && <circle cx="110" cy="37" r="8" strokeDasharray="2 3" />}
        </g>
      )}
      {mode === 'all' && <path d="M75 31 92 36 110 37M91 54 106 45 110 37M155 48 144 41 134 32M151 20 143 28 134 32" fill="none" stroke={violet} strokeWidth="1.4" strokeDasharray="3 2" />}
      {mode === 'merge' && <ellipse cx="122" cy="34" rx="22" ry="13" fill={violet} fillOpacity=".19" stroke={violet} strokeDasharray="3 2" />}
      {center && <path d="M110 31 112 35 117 37 112 39 110 44 108 39 103 37 108 35Z" fill="#FFFFFF" stroke={teal} strokeWidth="1.5" />}
      <DiagramLabel>{({ seed: 'x₀ = pᵢ', vector: 'm(x)', move: 'x ← x + m', converge: '‖m‖ < ε', peak: 'p*', all: 'x₀, x₁, …, xₙ', merge: 'd ≤ 0.42h' })[mode]}</DiagramLabel>
    </g>
  );
}

const edgePixels = [[1, 4], [2, 3], [3, 3], [4, 2], [5, 2], [6, 2], [7, 1], [8, 1], [9, 2]];

function EdgeSheet({ mode, x = 56, w = 104 }: {
  mode: 'grad' | 'ridge' | 'thin' | 'strong' | 'weak' | 'none' | 'bfs' | 'isolated';
  x?: number;
  w?: number;
}) {
  const pixels = mode === 'none' ? [[1, 1], [4, 4], [9, 4]] : mode === 'isolated' ? [[1, 1], [5, 0], [9, 4]] :
    mode === 'strong' ? edgePixels.slice(0, 4) : mode === 'weak' ? edgePixels.slice(4) : edgePixels;
  const color = mode === 'strong' || mode === 'bfs' ? green : mode === 'weak' ? amber : mode === 'isolated' ? red : gray;
  return (
    <g>
      <IsoSheet x={x} y={22} w={w} h={43} fill={gray} fillOpacity={.14} stroke={gray} grid={false} />
      <g transform={`matrix(${w / 110} ${-10 / 110} 0 1 ${x} 22)`}>
        <path d="M11 0V43M22 0V43M33 0V43M44 0V43M55 0V43M66 0V43M77 0V43M88 0V43M99 0V43M0 8.6H110M0 17.2H110M0 25.8H110M0 34.4H110" fill="none" stroke={gray} opacity=".24" strokeWidth=".7" />
        {pixels.map(([col, row], index) => (
          <g key={col}>
            {mode === 'ridge' && <rect x={(col - 1) * 11} y={Math.max(row - 1, 0) * 8.6} width="11" height={8.6 * Math.min(3, 6 - row)} fill={violet} opacity=".24" />}
            {mode === 'grad' ? (
              <path d="M-4 0H4M1-3 4 0 1 3" transform={`translate(${(col - .5) * 11} ${(row + .5) * 8.6}) rotate(${45 * (col % 4)})`} fill="none" stroke={[blue, violet, green, amber][col % 4]} strokeWidth="1.6" />
            ) : (
              <rect x={(col - 1) * 11} y={row * 8.6} width="11" height="8.6" fill={color} opacity={mode === 'none' ? '.25' : mode === 'bfs' && index > 3 ? '.48' : '.74'} />
            )}
          </g>
        ))}
        {mode === 'bfs' && <path d="M39 22H50 61 72L83 13H94m-4-4 4 4-4 4" fill="none" stroke="#FFFFFF" strokeWidth="1.5" />}
        {mode === 'isolated' && <path d="M18 5 34 20m0-15L18 20M88 26l18 15m0-15L88 41" fill="none" stroke={gray} opacity=".7" strokeWidth="1.5" />}
      </g>
    </g>
  );
}

function DoubleThreshold() {
  return (
    <g>
      <IsoSheet x={36} y={29} w={144} h={31} fill={gray} fillOpacity={.1} stroke={gray} grid={false} />
      <path d="M46 47 80 45" fill="none" stroke={red} strokeWidth="6" />
      <path d="M80 45 128 41" fill="none" stroke={amber} strokeWidth="6" />
      <path d="M128 41 170 38" fill="none" stroke={green} strokeWidth="6" />
      <path d="M80 35V54M128 31V50" fill="none" stroke="#475569" strokeWidth="1.4" />
      <DiagramLabel x={80} y={67}>Tₗₒw</DiagramLabel>
      <DiagramLabel x={128} y={67}>Tₕᵢgₕ</DiagramLabel>
    </g>
  );
}

function SeedGrid({ mode }: { mode: 'spacing' | 'seed' | 'adjust' | 'window' | 'assign' | 'update' }) {
  const adjusted = mode === 'adjust' || mode === 'update';
  return (
    <g>
      <IsoSheet x={53} y={21} w={110} h={45} fill={teal} stroke={teal} grid={false} />
      <g transform="matrix(1 -.0909 0 1 53 21)">
        {mode === 'assign' && (
          <g fillOpacity=".22">
            <path d="M0 0H30L39 16 31 30H0Z" fill={teal} />
            <path d="M30 0H79L71 18 48 28 31 30 39 16Z" fill={violet} />
            <path d="M79 0H110V45H66L71 18Z" fill={amber} />
            <path d="M0 30H31L48 28 71 18 66 45H0Z" fill={green} />
          </g>
        )}
        <path d="M22 0V45M44 0V45M66 0V45M88 0V45M0 9H110M0 18H110M0 27H110M0 36H110" fill="none" stroke={teal} strokeWidth=".65" opacity=".35" />
        {mode === 'window' && <rect x="23" y="7.5" width="64" height="30" fill={amber} fillOpacity=".16" stroke={amber} strokeWidth="1.2" strokeDasharray="3 2" />}
        {mode === 'adjust' && (
          <g stroke={amber} strokeWidth="1.1">
            <rect x="43" y="10.5" width="24" height="24" fill={amber} fillOpacity=".16" />
            <path d="M51 10.5V34.5M59 10.5V34.5M43 18.5H67M43 26.5H67" fill="none" opacity=".56" />
          </g>
        )}
        {mode === 'spacing' ?
          <path d="M55 11V26M87 11V26M55 18H87m-27-3-5 3 5 3m22-6 5 3-5 3" fill="none" stroke={teal} strokeWidth="1.4" /> :
          <g fill={teal} stroke="#FFFFFF" strokeWidth=".9">
            {[7.5, 22.5, 37.5].map(y => [23, 55, 87].map(x => (
              <circle key={`${x}-${y}`} cx={x} cy={y} r="2.6" opacity={adjusted && x === 55 && y === 22.5 ? '.45' : 1} />
            )))}
          </g>}
        {adjusted && <path d="M55 22.5 63 14.5m-5 1 5-1-1 5" fill="none" stroke={violet} strokeWidth="1.5" />}
      </g>
      <DiagramLabel>{({ spacing: 'S = √(N/K)', seed: 'S × S', adjust: '3 × 3', window: '2S × 2S', assign: 'arg min D', update: 'μ ← mean' })[mode]}</DiagramLabel>
    </g>
  );
}

function SkipFusion({ layer, scale }: { layer: 'Pool3' | 'Pool4'; scale: string }) {
  return (
    <g>
      <IsoSheet x={30} y={28} w={38} h={29} fill={blue} stroke={blue} />
      <IsoSheet x={149} y={25} w={38} h={35} fill={violet} stroke={violet} />
      <path d="M69 37H94m-5-4 5 4-5 4M121 37H148m-5-4 5 4-5 4" fill="none" stroke={blue} strokeWidth="1.5" />
      <path d="M53 23Q79 0 108 23m-5-1 5 1-2-5" fill="none" stroke={teal} strokeWidth="1.5" strokeDasharray="3 2" />
      <circle cx="108" cy="37" r="12" fill={violet} fillOpacity=".16" stroke={violet} strokeWidth="1.4" />
      <path d="M102 37H114M108 31V43" stroke={violet} strokeWidth="1.6" />
      <DiagramLabel x={68} y={70}>{layer}</DiagramLabel>
      <DiagramLabel x={165} y={70}>{scale}</DiagramLabel>
    </g>
  );
}

const rgb = isoVisual(<IsoStack label="H × W × 3" />);
const grayImage = isoVisual(<g><IsoSheet x={59} y={21} w={98} h={47} fill={gray} stroke={gray} /><DiagramLabel>H × W × 1</DiagramLabel></g>);

export const MEANSHIFT_VISUALS = {
  in: isoVisual(<IsoCluster color={teal} mode="clusters" label="(x, y)" />),
  seed: isoVisual(<DriftPaths mode="seed" />),
  nb: isoVisual(<IsoCluster color={teal} mode="search" label="h" />),
  w: isoVisual(<IsoBarChart color={violet} mode="curve" label="exp(−d²/2σ²)" values={[.03, .14, .48, 1, .48, .14, .03]} />),
  mean: isoVisual(<DriftPaths mode="vector" />),
  move: isoVisual(<DriftPaths mode="move" />),
  conv: isoVisual(<DriftPaths mode="converge" />),
  mode: isoVisual(<DriftPaths mode="peak" />),
  all: isoVisual(<DriftPaths mode="all" />),
  merge: isoVisual(<DriftPaths mode="merge" />),
  out: isoVisual(<Scene mode="smooth" />),
};

export const CANNY_VISUALS = {
  in: rgb,
  gray: grayImage,
  gauss: isoVisual(
    <g>
      <IsoSheet x={112} y={22} w={64} h={41} fill={gray} stroke={gray} />
      <path d="M124 46Q142 22 163 39" fill="none" stroke={gray} strokeWidth="7" strokeOpacity=".2" />
      <path d="M28 56C46 56 45 23 61 23S76 56 94 56Z" fill={violet} fillOpacity=".2" stroke={violet} strokeWidth="1.4" />
      <DiagramLabel x={61} y={72}>gσ</DiagramLabel>
      <DiagramLabel x={144} y={72}>Iσ</DiagramLabel>
    </g>,
  ),
  grad: isoVisual(<g><EdgeSheet mode="grad" /><DiagramLabel>‖∇I‖ · θ</DiagramLabel></g>),
  nms: isoVisual(
    <g>
      <EdgeSheet mode="ridge" x={23} w={77} />
      <path d="M104 41H116m-4-4 4 4-4 4" fill="none" stroke={violet} strokeWidth="1.5" />
      <EdgeSheet mode="thin" x={120} w={74} />
      <DiagramLabel x={155}>1 px</DiagramLabel>
    </g>,
  ),
  cls: isoVisual(<DoubleThreshold />),
  strong: isoVisual(<g><EdgeSheet mode="strong" /><DiagramLabel>N ≥ Tₕᵢgₕ</DiagramLabel></g>),
  weak: isoVisual(<g><EdgeSheet mode="weak" /><DiagramLabel>Tₗₒw ≤ N &lt; Tₕᵢgₕ</DiagramLabel></g>),
  none: isoVisual(<g><EdgeSheet mode="none" /><DiagramLabel>N &lt; Tₗₒw</DiagramLabel></g>),
  bfs: isoVisual(<g><EdgeSheet mode="bfs" /><DiagramLabel>8-connected</DiagramLabel></g>),
  iso: isoVisual(<g><EdgeSheet mode="isolated" /><DiagramLabel>孤立弱边缘</DiagramLabel></g>),
  out: isoVisual(<g><EdgeSheet mode="thin" /><DiagramLabel>0 / 1</DiagramLabel></g>),
};

export const SLIC_VISUALS = {
  in: rgb,
  s: isoVisual(<SeedGrid mode="spacing" />),
  seed: isoVisual(<SeedGrid mode="seed" />),
  adj: isoVisual(<SeedGrid mode="adjust" />),
  win: isoVisual(<SeedGrid mode="window" />),
  dist: isoVisual(
    <g>
      <IsoSheet x={37} y={27} w={63} h={31} fill={violet} stroke={violet} label="d²_color" />
      <IsoSheet x={116} y={27} w={69} h={31} fill={teal} stroke={teal} label="(M/S)² d²_xy" />
      <path d="M104 39H112M108 35V43" stroke={gray} strokeWidth="1.4" />
      <DiagramLabel>[R, G, B, x, y]</DiagramLabel>
    </g>,
  ),
  asg: isoVisual(<SeedGrid mode="assign" />),
  upd: isoVisual(<SeedGrid mode="update" />),
  iter: isoVisual(<IsoBarChart color={teal} mode="curve" label="Δμ(t)" values={[1, .72, .43, .28, .19, .15, .13]} />),
  out: isoVisual(<Scene mode="superpixels" />),
};

export const FCN_VISUALS = {
  in: isoVisual(<Scene mode="rider" />),
  bb: isoVisual(<IsoCube color={blue} label="VGG" height={46} depth={24} />),
  p3: isoVisual(<IsoCube color={teal} label="1/8" height={40} depth={26} />),
  p4: isoVisual(<IsoCube color={blue} label="1/16" height={34} depth={30} />),
  p5: isoVisual(<IsoCube color={violet} label="1/32" height={27} depth={34} />),
  up32: isoVisual(<IsoConvFrustum color={violet} label="×32" reverse />),
  o32: isoVisual(<Scene mode="32s" />),
  up2a: isoVisual(<IsoConvFrustum color={blue} label="1/32 → 1/16" reverse />),
  f4: isoVisual(<SkipFusion layer="Pool4" scale="1/16" />),
  o16: isoVisual(<Scene mode="16s" />),
  up2b: isoVisual(<IsoConvFrustum color={teal} label="1/16 → 1/8" reverse />),
  f3: isoVisual(<SkipFusion layer="Pool3" scale="1/8" />),
  up8: isoVisual(<IsoConvFrustum color={green} label="1/8 → 1" reverse />),
  o8: isoVisual(<Scene mode="8s" />),
};

function SamplingSheet({ dense }: { dense: boolean }) {
  return <g>
    <IsoSheet x={54} y={16} w={108} h={49} fill={violet} stroke={violet} grid={false} />
    <g transform="matrix(1 -.09 0 1 54 16)">
      {Array.from({ length: 49 }, (_, i) => {
        const x = i % 7;
        const y = Math.floor(i / 7);
        const hit = dense || (x % 2 === 1 && y % 2 === 1);
        return <rect key={i} x={x * 15 + 3} y={y * 7 + 1} width="12" height="5" rx="1"
          fill={hit ? dense ? teal : violet : '#E11D48'} opacity={hit ? 0.9 : 0.16} />;
      })}
    </g>
    <DiagramLabel>{dense ? 'Multi-Grid · 1, 2, 4' : '3 × 3 · r = 2'}</DiagramLabel>
  </g>;
}

export const UNET_VISUALS = {
  input: isoVisual(<Scene mode="rider" />),
  encode: isoVisual(<IsoStack pyramid layers={4} color={teal} label="64 → 512" />),
  bridge: isoVisual(<IsoCube color={violet} height={28} depth={48} label="1024" />),
  up: isoVisual(<IsoConvFrustum reverse color={violet} label="2 × 2" />),
  concat: isoVisual(<g>
    {[0, 1, 2, 3].map(i => <IsoSheet key={i} x={44 + 21 * i} y={20 - 2 * i} w={64} h={42}
      fill={i < 2 ? teal : violet} stroke={i < 2 ? teal : violet} />)}
    <DiagramLabel>C + C → 2C</DiagramLabel>
  </g>),
  mask: isoVisual(<Scene mode="8s" />),
};

export const DEEPLAB_VISUALS = {
  stride: isoVisual(<IsoCube color={teal} height={44} label="OS = 8 / 16" />),
  atrous: isoVisual(<SamplingSheet dense={false} />),
  multi: isoVisual(<SamplingSheet dense />),
  aspp: isoVisual(<g>
    {[6, 12, 18].map((rate, i) => <IsoSheet key={rate} x={21 + i * 56} y={28 - 5 * i}
      w={44} h={29 + i * 5} fill={[teal, blue, violet][i]} stroke={violet} label={'r=' + rate} />)}
    <DiagramLabel>ASPP</DiagramLabel>
  </g>),
  gap: isoVisual(<IsoConvFrustum color={amber} label="GAP → 1 × 1" />),
  output: isoVisual(<Scene mode="8s" />),
};
