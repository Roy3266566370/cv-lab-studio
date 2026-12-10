import React from 'react';
import type { FlowNodeVisual } from './AlgorithmFlowchartPanel';

/**
 * 2.5D 竖直倾斜薄片（经典 CV 论文 / CS231n 张量视角）
 * 给定左下附近锚点 (x, y)、宽 w、高 h、右上倾斜量 (dx, dy)，生成四个顶点与内部辅助网格
 */
export function isoSheetPoints(x: number, y: number, w: number, h: number, dy = 11): string {
  return [
    `${x},${y}`,
    `${x + w},${y - dy}`,
    `${x + w},${y + h - dy}`,
    `${x},${y + h}`,
  ].join(' ');
}

interface IsoSheetProps {
  x: number;
  y: number;
  w: number;
  h: number;
  dy?: number;
  fill: string;
  fillOpacity?: number;
  stroke: string;
  strokeWidth?: number;
  grid?: boolean;
  label?: string;
  labelColor?: string;
}

export const IsoSheet: React.FC<IsoSheetProps> = ({
  x,
  y,
  w,
  h,
  dy = 10,
  fill,
  fillOpacity = 0.22,
  stroke,
  strokeWidth = 1.4,
  grid = true,
  label,
  labelColor,
}) => {
  const pts = isoSheetPoints(x, y, w, h, dy);
  return (
    <g>
      <polygon
        points={pts}
        fill={fill}
        fillOpacity={fillOpacity}
        stroke={stroke}
        strokeWidth={strokeWidth}
        strokeLinejoin="round"
      />
      {grid && (
        <g stroke={stroke} strokeOpacity={0.28} strokeWidth={0.75}>
          {[0.33, 0.66].map((t) => (
            <line
              key={`v-${t}`}
              x1={x + w * t}
              y1={y - dy * t}
              x2={x + w * t}
              y2={y + h - dy * t}
            />
          ))}
          {[0.33, 0.66].map((t) => (
            <line
              key={`h-${t}`}
              x1={x}
              y1={y + h * t}
              x2={x + w}
              y2={y + h * t - dy}
            />
          ))}
        </g>
      )}
      {label && (
        <text
          x={x + w * 0.5}
          y={y + h * 0.54 - dy * 0.5}
          textAnchor="middle"
          fontSize="10.5"
          fontWeight="800"
          fill={labelColor ?? stroke}
          fontFamily="var(--font-mono)"
        >
          {label}
        </text>
      )}
    </g>
  );
};

const INDIGO = '#6366F1';
const CYAN = '#0891B2';
const GREEN = '#059669';
const RED = '#E11D48';
const AMBER = '#D97706';
const INK = '#475569';
const PALETTE = [CYAN, INDIGO, AMBER, GREEN, RED];

interface DiagramProps {
  color?: string;
  label?: string;
}

export function isoVisual(element: React.ReactElement, caption?: string): FlowNodeVisual {
  return { renderSvg: () => element, caption };
}

function Ground({ x = 108, y = 67, rx = 49 }: { x?: number; y?: number; rx?: number }) {
  return <ellipse cx={x} cy={y} rx={rx} ry={4} fill="#94A3B8" opacity={0.16} />;
}

function Label({ label, x = 108, y = 76, color = INK }: DiagramProps & { x?: number; y?: number }) {
  return label ? (
    <text x={x} y={y} fill={color} textAnchor="middle" fontSize={9.6} fontWeight={700} fontFamily="var(--font-mono)">
      {label}
    </text>
  ) : null;
}

function Arrow({ from, to, color = INK, dashed = false }: {
  from: [number, number];
  to: [number, number];
  color?: string;
  dashed?: boolean;
}) {
  const [x, y] = from;
  const [tx, ty] = to;
  const length = Math.hypot(tx - x, ty - y);
  const dx = (tx - x) / length;
  const dy = (ty - y) / length;
  return (
    <g stroke={color} strokeWidth={1.4} strokeLinecap="round" strokeLinejoin="round" fill="none">
      <line x1={x} y1={y} x2={tx} y2={ty} strokeDasharray={dashed ? '3 3' : undefined} />
      <polyline points={`${tx - dx * 5 - dy * 3},${ty - dy * 5 + dx * 3} ${tx},${ty} ${tx - dx * 5 + dy * 3},${ty - dy * 5 - dx * 3}`} />
    </g>
  );
}

export function IsoStack({ color, label, layers = 3, pyramid = false }: DiagramProps & {
  layers?: number;
  pyramid?: boolean;
}) {
  const count = Math.max(1, Math.min(6, Math.round(layers)));
  return (
    <g>
      <Ground rx={57} />
      {Array.from({ length: count }, (_, i) => {
        const depth = count - i - 1;
        const ink = color ?? PALETTE[depth % PALETTE.length];
        const inset = pyramid ? depth * 4 : 0;
        return <IsoSheet key={i} x={72 + depth * 9 + inset} y={24 - depth * 2 + inset / 2}
          w={57 - inset} h={38 - inset / 2} fill={ink} stroke={ink} dy={9} />;
      })}
      <Label label={label} />
    </g>
  );
}

export function IsoCube({ color = INDIGO, label, depth = 26, height = 40 }: DiagramProps & {
  depth?: number;
  height?: number;
}) {
  const thick = Math.max(10, Math.min(48, depth));
  const h = Math.max(20, Math.min(45, height));
  const left = 80 - thick / 2;
  const right = left + 52;
  const top = 62 - h;
  const rise = 7 + thick / 9;
  return (
    <g stroke={color} strokeWidth={1.5} strokeLinejoin="round">
      <ellipse cx={107} cy={65} rx={54} ry={4} fill="#94A3B8" opacity={0.16} stroke="none" />
      <polygon points={`${left},${top} ${left + thick},${top - rise} ${right + thick},${top - rise} ${right},${top}`} fill={color} fillOpacity={0.16} />
      <polygon points={`${right},${top} ${right + thick},${top - rise} ${right + thick},${62 - rise} ${right},62`} fill={color} fillOpacity={0.28} />
      <rect x={left} y={top} width={52} height={h} fill={color} fillOpacity={0.2} />
      {[1, 2, 3].map((index) => {
        const x = left + index * 13;
        const y = top + index * h / 4;
        return <path key={index} d={`M ${x} 62 V ${top} L ${x + thick} ${top - rise} M ${left} ${y} H ${right} L ${right + thick} ${y - rise}`} opacity={0.33} strokeWidth={0.75} fill="none" />;
      })}
      <g stroke="none"><Label label={label} /></g>
    </g>
  );
}

export function IsoConvFrustum({ color = INDIGO, label, reverse = false }: DiagramProps & { reverse?: boolean }) {
  return (
    <g>
      <Ground x={50} rx={30} />
      <Ground x={165} rx={32} />
      <IsoSheet x={20} y={18} w={55} h={46} fill={color} stroke={color} />
      <IsoSheet x={139} y={22} w={54} h={40} fill={CYAN} stroke={CYAN} />
      {reverse ? (
        <g fill="none" stroke={color} strokeWidth={1.15} strokeDasharray="3 3">
          <path d="M 51 38 L 149 27 M 51 38 L 178 22 M 51 38 L 149 53 M 51 38 L 178 48" />
        </g>
      ) : (
        <g fill="none" stroke={color} strokeWidth={1.15} strokeDasharray="3 3">
          <path d="M 34 30 L 165 38 M 63 25 L 165 38 M 34 53 L 165 38 M 63 48 L 165 38" />
        </g>
      )}
      {reverse ? <circle cx={51} cy={38} r={4.2} fill={color} /> : <circle cx={165} cy={38} r={4.2} fill={CYAN} />}
      <IsoSheet x={reverse ? 149 : 34} y={reverse ? 27 : 30} w={29} h={23} dy={5} fill={AMBER} stroke={AMBER} />
      <Arrow from={[94, 55]} to={[123, 55]} color={color} />
      <Label label={label ?? (reverse ? '1 → k×k' : 'k×k → 1')} />
    </g>
  );
}

export function IsoWarpGrid({ color = INDIGO, label, perspective = false, samples = false }: DiagramProps & {
  perspective?: boolean;
  samples?: boolean;
}) {
  const topLeft = perspective ? 152 : 151;
  const topRight = perspective ? 184 : 201;
  const bottomLeft = perspective ? 131 : 133;
  const bottomRight = perspective ? 190 : 183;
  const at = (u: number, v: number): [number, number] => [
    (topLeft + (topRight - topLeft) * u) * (1 - v) + (bottomLeft + (bottomRight - bottomLeft) * u) * v,
    (24 - 10 * u) * (1 - v) + (62 - 10 * u) * v,
  ];
  return (
    <g>
      <Ground x={49} rx={31} /><Ground x={164} rx={38} />
      <IsoSheet x={22} y={23} w={56} h={38} fill={CYAN} stroke={CYAN} />
      <Arrow from={samples ? [122, 43] : [94, 43]} to={samples ? [94, 43] : [122, 43]} color={color} />
      <polygon points={[at(0, 0), at(1, 0), at(1, 1), at(0, 1)].map((p) => p.join(',')).join(' ')}
        fill={color} fillOpacity={0.19} stroke={color} strokeWidth={1.5} strokeLinejoin="round" />
      {[0.25, 0.5, 0.75].map((position) => (
        <path key={position} d={`M ${at(position, 0).join(' ')} L ${at(position, 1).join(' ')} M ${at(0, position).join(' ')} L ${at(1, position).join(' ')}`}
          fill="none" stroke={color} opacity={0.42} strokeWidth={0.85} />
      ))}
      {samples && <g fill={AMBER}><circle cx={47} cy={37} r={3} /><circle cx={at(0.5, 0.5)[0]} cy={at(0.5, 0.5)[1]} r={3} /></g>}
      <Label label={label ?? (perspective ? 'H₃×₃' : 'M₂×₃')} />
    </g>
  );
}

type BoxMode = 'windows' | 'anchors' | 'nms' | 'heat' | 'result' | 'pose';
export function IsoBoxStage({ color = CYAN, label, mode = 'windows' }: DiagramProps & { mode?: BoxMode }) {
  return (
    <g>
      <Ground rx={64} />
      <IsoSheet x={45} y={20} w={126} h={43} fill={color} stroke={color} />
      {mode === 'anchors' && (
        <g fill="none" strokeWidth={1.3}>
          {[[33, 18], [24, 30], [43, 22], [19, 36]].map(([w, h], i) => (
            <rect key={w} x={108 - w / 2} y={36 - h / 2} width={w} height={h} rx={2} stroke={PALETTE[i]} />
          ))}
          <circle cx={108} cy={36} r={2.3} fill={INDIGO} />
        </g>
      )}
      {mode === 'windows' && (
        <g fill="none" strokeWidth={1.4}>
          <rect x={55} y={30} width={30} height={21} rx={2} stroke={CYAN} strokeDasharray="3 2" />
          <rect x={78} y={26} width={40} height={28} rx={2} stroke={AMBER} />
          <rect x={117} y={17} width={39} height={30} rx={2} stroke={INDIGO} strokeDasharray="3 2" />
        </g>
      )}
      {mode === 'heat' && (
        <g transform="rotate(-8 107 37)" strokeWidth={1.15}>
          <ellipse cx={107} cy={37} rx={45} ry={17} fill={CYAN} fillOpacity={0.2} stroke={CYAN} />
          <ellipse cx={110} cy={36} rx={31} ry={13} fill={INDIGO} fillOpacity={0.2} stroke={INDIGO} />
          <ellipse cx={113} cy={34} rx={18} ry={8} fill={AMBER} fillOpacity={0.25} stroke={AMBER} />
          <ellipse cx={116} cy={33} rx={6} ry={3} fill={RED} fillOpacity={0.68} />
        </g>
      )}
      {(mode === 'nms' || mode === 'result' || mode === 'pose') && (
        <g fill="none" strokeWidth={1.55}>
          <rect x={74} y={26} width={39} height={29} rx={2} stroke={GREEN} />
          {mode === 'nms'
            ? <g stroke={RED}><rect x={88} y={20} width={41} height={29} rx={2} strokeDasharray="3 2" /><path d="m 118 29 7 7 m 0 -7 -7 7" /></g>
            : mode === 'pose'
              ? <path d="M 93 31 a 2.5 2.5 0 1 0 .01 0 M 93 36 L 93 45 M 86 41 L 93 39 L 101 41 M 88 50 L 93 45 L 99 50" stroke={CYAN} />
              : <rect x={122} y={19} width={32} height={25} rx={2} stroke={GREEN} />}
        </g>
      )}
      <Label label={label} />
    </g>
  );
}

const CLUSTER_POINTS = [[-15, 4], [-9, -7], [-4, 8], [2, -4], [8, 7], [12, -3], [5, 1]] as const;
type ClusterMode = 'clusters' | 'search' | 'drift' | 'ellipse' | 'sphere' | 'margin';
export function IsoCluster({ color = INDIGO, label, mode = 'clusters' }: DiagramProps & { mode?: ClusterMode }) {
  const centers: [number, number, string][] = mode === 'ellipse' || mode === 'search'
    ? [[105, 37, color]]
    : [[64, 42, CYAN], [109, 25, color], [150, 46, AMBER]];
  return (
    <g>
      <Ground rx={70} />
      {mode === 'sphere' ? (
        <g stroke={color} strokeWidth={1.25} fill={color} fillOpacity={0.08}>
          <ellipse cx={108} cy={37} rx={65} ry={27} />
          <ellipse cx={108} cy={37} rx={65} ry={12} fill="none" strokeDasharray="3 3" />
          <ellipse cx={108} cy={37} rx={29} ry={27} fill="none" strokeOpacity={0.48} />
        </g>
      ) : mode === 'ellipse' ? (
        <ellipse cx={105} cy={37} rx={51} ry={20} transform="rotate(-12 105 37)" fill={color} fillOpacity={0.17} stroke={color} strokeWidth={1.5} />
      ) : (
        <IsoSheet x={36} y={23} w={144} h={40} fill={color} fillOpacity={0.08} stroke={color} />
      )}
      {centers.map(([cx, cy, ink]) => (
        <g key={cx}>
          {CLUSTER_POINTS.map(([x, y], index) => <circle key={x} cx={cx + x} cy={cy + y} r={index % 3 === 0 ? 2.5 : 1.8} fill={ink} fillOpacity={0.66} />)}
          <path d={`M ${cx - 4} ${cy} h 8 m -4 -4 v 8`} stroke={ink} strokeWidth={1.75} />
        </g>
      ))}
      {mode === 'search' && <circle cx={105} cy={37} r={23} fill="none" stroke={AMBER} strokeWidth={1.4} strokeDasharray="3 2" />}
      {mode === 'drift' && <Arrow from={[72, 55]} to={[103, 31]} color={RED} dashed />}
      {mode === 'margin' && <path d="M 81 15 139 60 M 90 13 150 59 M 72 20 129 64" fill="none" stroke={color} strokeWidth={1.2} strokeDasharray="4 3" />}
      <Label label={label} />
    </g>
  );
}

type BarMode = 'bars' | 'rose' | 'distribution' | 'curve' | 'vector';
export function IsoBarChart({ color = INDIGO, label, mode = 'bars', values = [4, 7, 3, 9, 6, 5] }: DiagramProps & {
  mode?: BarMode;
  values?: readonly number[];
}) {
  const max = Math.max(1, ...values);
  const pitch = 130 / Math.max(1, values.length);
  const peak = Math.max(...values);
  return (
    <g>
      {mode === 'rose' ? (
        <g transform="translate(109 59)">
          <path d="M -50 0 A 50 43 0 0 1 50 0 Z M -30 0 A 30 27 0 0 1 30 0" fill={color} fillOpacity={0.07} stroke={color} strokeOpacity={0.55} />
          {Array.from({ length: 9 }, (_, i) => {
            const angle = (i * 20 + 10) * Math.PI / 180;
            const length = 18 + 23 * (values[i % Math.max(1, values.length)] ?? 3) / max;
            return <line key={i} x1={0} y1={0} x2={Math.cos(angle) * length} y2={-Math.sin(angle) * length}
              stroke={i === 3 ? AMBER : color} strokeWidth={i === 3 ? 3 : 1.7} strokeLinecap="round" />;
          })}
        </g>
      ) : mode === 'distribution' ? (
        <g strokeWidth={1.5}>
          <path d="M 32 59 Q 46 59 54 49 Q 69 6 87 29 Q 105 57 127 59 Z" fill={GREEN} fillOpacity={0.2} stroke={GREEN} />
          <path d="M 88 59 Q 112 59 122 48 Q 147 12 160 37 Q 174 59 191 59 Z" fill={RED} fillOpacity={0.16} stroke={RED} />
          <path d="M 107 15 V 62" stroke={AMBER} strokeDasharray="3 2" />
          <Label label="τ" x={108} y={12} color={AMBER} />
        </g>
      ) : mode === 'vector' ? (
        <g>
          <Ground rx={69} y={56} />
          {values.map((value, i) => <rect key={i} x={43 + i * pitch} y={25} width={Math.max(2, pitch - 2)} height={21}
            rx={2} stroke={i % 2 ? CYAN : color} fill={i % 2 ? CYAN : color} fillOpacity={0.14 + value / max * 0.34} strokeWidth={1.1} />)}
        </g>
      ) : (
        <g>
          <path d="M 35 15 V 61 H 184 M 35 26 H 178 M 35 43 H 178" fill="none" stroke="#94A3B8" strokeOpacity={0.42} />
          {mode === 'curve'
            ? <polyline points={values.map((value, i) => `${42 + i * pitch},${59 - 42 * value / max}`).join(' ')}
                fill="none" stroke={color} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
            : values.map((value, i) => {
                const height = 3 + 38 * value / max;
                const ink = value === peak ? GREEN : color;
                return <rect key={i} x={42 + i * pitch} y={60 - height} width={Math.max(2, pitch - 4)} height={height}
                  fill={ink} stroke={ink} fillOpacity={value === peak ? 0.42 : 0.2} rx={2} strokeWidth={1.15} />;
              })}
        </g>
      )}
      <Label label={label} />
    </g>
  );
}

type MatrixMode = 'grid' | 'integral' | 'cost' | 'distance' | 'kernel';
export function IsoMatrixGrid({ color = INDIGO, label, mode = 'grid', size = 5 }: DiagramProps & {
  mode?: MatrixMode;
  size?: number;
}) {
  const n = Math.max(2, Math.min(9, Math.round(size)));
  const w = 92 / n;
  const h = 44 / n;
  return (
    <g>
      <Ground rx={60} />
      {Array.from({ length: n * n }, (_, index) => {
        const col = index % n;
        const row = Math.floor(index / n);
        const x = 61 + col * w;
        const y = 20 + row * h - 9 * col / n;
        const corners = (row === 0 || row === n - 1) && (col === 0 || col === n - 1);
        const keyCell = mode === 'integral' ? corners : mode === 'distance' ? row === col : mode === 'cost' ? (row * 3 + 1) % n === col : row === Math.floor(n / 2) && col === Math.floor(n / 2);
        const ink = keyCell ? (mode === 'cost' ? GREEN : mode === 'integral' ? PALETTE[(row === 0 ? 0 : 2) + (col === 0 ? 0 : 1)] : color) : color;
        const detail = mode === 'kernel' && n === 3 ? String([-1, 0, 1][col]) :
          mode === 'integral' && corners ? 'ABCD'[(row === 0 ? 0 : 2) + (col === 0 ? 0 : 1)] : '';
        return (
          <g key={index}>
            <polygon points={isoSheetPoints(x, y, w, h, 9 / n)} fill={ink}
              fillOpacity={keyCell ? 0.42 : mode === 'distance' ? 0.09 + Math.abs(row - col) / n * 0.2 : 0.1}
              stroke={ink} strokeWidth={0.9} strokeOpacity={keyCell ? 1 : 0.56} />
            {detail && <Label label={detail} x={x + w / 2} y={y + h / 2 + 2} color={INK} />}
          </g>
        );
      })}
      <Label label={label} />
    </g>
  );
}

const BODY_POINTS = [[108, 12], [104, 10], [112, 10], [101, 12], [115, 12], [101, 24], [115, 24], [91, 34],
  [125, 32], [81, 30], [136, 28], [104, 39], [112, 39], [96, 51], [123, 49], [92, 63], [130, 59]] as const;
const EXTRA_POINTS = [[108, 24], [108, 38], [90, 64], [95, 65], [97, 62], [133, 60], [135, 61], [129, 62],
  [80, 28], [80, 32], [138, 26], [137, 31], [106, 8], [110, 8], [103, 11], [113, 11]] as const;
const BODY_LINKS = [[1, 0], [0, 2], [1, 3], [2, 4], [0, 5], [0, 6], [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
  [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16]] as const;
type MotionMode = 'pose' | 'flow' | 'trails' | 'wheel';
export function IsoPoseMotion({ color = CYAN, label, mode = 'pose', joints = 17 }: DiagramProps & {
  mode?: MotionMode;
  joints?: number;
}) {
  return (
    <g>
      <Ground rx={mode === 'pose' ? 39 : 64} />
      {mode === 'pose' ? (
        <g>
          {BODY_LINKS.map(([a, b]) => <path key={`${a}-${b}`} d={`M ${BODY_POINTS[a].join(' ')} L ${BODY_POINTS[b].join(' ')}`}
            stroke={color} strokeWidth={1.7} strokeLinecap="round" />)}
          {[...BODY_POINTS, ...EXTRA_POINTS].slice(0, joints).map(([x, y], index) => (
            <circle key={index} cx={x} cy={y} r={index < 5 || index > 16 ? 1.5 : 2.35}
              fill="#FFFFFF" stroke={index === 7 || index === 14 ? AMBER : color} strokeWidth={1.35} />
          ))}
        </g>
      ) : mode === 'wheel' ? (
        <g>
          {['#EF4444', '#F59E0B', '#22C55E', '#06B6D4', '#4F46E5', '#EC4899'].map((hue, i) => {
            const theta = i * Math.PI / 3;
            const p = (angle: number) => [108 + 26 * Math.cos(angle), 35 + 26 * Math.sin(angle)].join(' ');
            return <path key={hue} d={`M ${p(theta)} A 26 26 0 0 1 ${p(theta + Math.PI / 3)}`}
              fill="none" stroke={hue} strokeWidth={7} strokeOpacity={0.72} />;
          })}
          <Arrow from={[103, 40]} to={[125, 22]} color={INK} />
        </g>
      ) : (
        <g>
          <IsoSheet x={43} y={18} w={130} h={45} fill={color} stroke={color} />
          {mode === 'flow' ? [0, 1, 2].flatMap((row) => [0, 1, 2, 3].map((col) => {
            const x = 54 + col * 27;
            const y = 29 + row * 13 - col * 2;
            return <Arrow key={`${row}-${col}`} from={[x, y]} to={[x + 10 + row, y - 3 - col]} color={PALETTE[col]} />;
          })) : (
            <g fill="none" strokeWidth={2} strokeLinecap="round">
              <path d="M 50 54 Q 85 54 109 30 T 156 24" stroke={CYAN} />
              <path d="M 57 34 Q 90 49 117 43 T 159 36" stroke={INDIGO} />
              <path d="M 76 53 Q 105 55 122 51 T 158 47" stroke={AMBER} />
              {[24, 36, 47].map((y, index) => <rect key={y} x={152} y={y - 5} width={12} height={10} rx={1.5} stroke={[CYAN, INDIGO, AMBER][index]} />)}
            </g>
          )}
        </g>
      )}
      <Label label={label} />
    </g>
  );
}
