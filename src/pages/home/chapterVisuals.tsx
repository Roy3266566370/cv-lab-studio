import React from 'react';
import type { ChapterSpec } from '../../core/types';

const CHAPTER_VISUALS: Record<string, { caption: string; metric: string }> = {
  'ch2-basics': { caption: '3×3 KERNEL', metric: 'Σ K·I' },
  'ch3-classification': { caption: 'SOFTMAX', metric: 'p = 0.93' },
  'ch4-segmentation': { caption: 'PIXEL MASK', metric: 'mIoU 0.91' },
  'ch5-detection': { caption: 'IoU · NMS', metric: 'IoU 0.86' },
  'ch6-recognition': { caption: '128D EMBED', metric: 'd = 0.42' },
  'ch7-tracking': { caption: 'KALMAN · MOT', metric: 'x̂⁻ → x̂⁺' },
  'ch8-action': { caption: 'POSE · I3D', metric: '33 KPTS · 60FPS' },
};

export function getChapterVisual(chapter: Pick<ChapterSpec, 'id' | 'accent'>) {
  return { ...CHAPTER_VISUALS[chapter.id], accent: chapter.accent };
}

export const LAYER_COLORS: Record<string, string> = {
  L1: '#06B6D4',
  L2: '#6366F1',
  L3: '#10B981',
};

export function ChapterMicroSvg({ chapterId, accent }: { chapterId: string; accent: string }): React.ReactElement {
  const c = accent;
  const common = {
    className: 'ha-micro',
    viewBox: '0 0 400 74',
    preserveAspectRatio: 'xMidYMid meet' as const,
    fill: 'none',
    'aria-hidden': true,
  };

  if (chapterId === 'ch2-basics') {
    const cells: React.ReactElement[] = [];
    for (let r = 0; r < 3; r++) {
      for (let q = 0; q < 25; q++) {
        const o = (0.08 + ((q * 7 + r * 13) % 10) / 36).toFixed(2);
        cells.push(
          <rect key={`${r}-${q}`} x={14 + q * 15} y={24 + r * 13} width={13} height={11} rx={2} fill={c} opacity={o} />,
        );
      }
    }
    return (
      <svg {...common}>
        {cells}
        <rect className="ha-micro-kernel" x={30} y={24} width={45} height={37} rx={4} stroke={c} strokeWidth={2} />
      </svg>
    );
  }

  if (chapterId === 'ch3-classification') {
    const inN = [26, 36, 46, 56];
    const hidN = [22, 32, 42, 52, 62];
    const outN = [30, 42, 54];
    const lines: React.ReactElement[] = [];
    inN.forEach((y) =>
      hidN.forEach((h) => lines.push(<line key={`i${y}-${h}`} x1={40} y1={y} x2={130} y2={h} opacity={0.24} />)),
    );
    hidN.forEach((h) =>
      outN.forEach((o) => lines.push(<line key={`h${h}-${o}`} x1={130} y1={h} x2={220} y2={o} opacity={0.24} />)),
    );
    const dots = (arr: number[], x: number) =>
      arr.map((y) => <circle key={`d${x}-${y}`} cx={x} cy={y} r={3.4} fill={c} />);
    const bars = [24, 38, 52].map((y, i) => (
      <rect key={`b${y}`} x={262} y={y} width={[118, 66, 32][i]} height={10} rx={5} fill={c} opacity={[0.88, 0.52, 0.3][i]} />
    ));
    return (
      <svg {...common} stroke={c} strokeWidth={1}>
        {lines}
        <line className="ha-micro-flow" x1={40} y1={36} x2={130} y2={42} strokeWidth={1.8} />
        <line className="ha-micro-flow" x1={130} y1={42} x2={220} y2={42} strokeWidth={1.8} />
        {dots(inN, 40)}
        {dots(hidN, 130)}
        {dots(outN, 220)}
        {bars}
      </svg>
    );
  }

  if (chapterId === 'ch4-segmentation') {
    return (
      <svg {...common} stroke={c} strokeWidth={1.4}>
        <path d="M14 64 C 80 24, 170 20, 240 40 S 340 66, 386 34 L386 64 Z" fill={c} opacity={0.16} />
        <path d="M14 46 C 90 34, 190 42, 260 32 S 350 24, 386 28" strokeDasharray="3 3" opacity={0.7} />
        <path className="ha-micro-flow" d="M14 64 C 80 24, 170 20, 240 40 S 340 66, 386 34" strokeWidth={2} />
        <circle className="ha-micro-blink" cx={240} cy={40} r={3.8} fill={c} />
        <circle cx={320} cy={52} r={2.8} fill={c} opacity={0.7} />
      </svg>
    );
  }

  if (chapterId === 'ch5-detection') {
    return (
      <svg {...common} stroke={c} strokeWidth={1.6}>
        <rect x={20} y={26} width={110} height={38} rx={4} />
        <rect x={20} y={26} width={48} height={11} fill={c} stroke="none" />
        <rect x={160} y={32} width={100} height={30} rx={4} opacity={0.78} />
        <rect className="ha-micro-blink" x={160} y={32} width={40} height={11} fill={c} stroke="none" opacity={0.82} />
        <rect x={230} y={24} width={90} height={30} rx={4} stroke="#E11D48" strokeDasharray="4 3" opacity={0.8} />
      </svg>
    );
  }

  if (chapterId === 'ch6-recognition') {
    const emb: Array<[number, number]> = [
      [200, 30],
      [230, 42],
      [210, 54],
      [250, 58],
      [272, 34],
      [300, 46],
      [330, 30],
      [340, 58],
    ];
    return (
      <svg {...common} stroke={c} strokeWidth={1.5}>
        <ellipse cx={120} cy={45} rx={26} ry={21} opacity={0.5} />
        <path className="ha-micro-flow" d="M108 38 L132 38 L120 46 Z" strokeWidth={1.8} />
        <circle cx={108} cy={38} r={2.7} fill={c} />
        <circle cx={132} cy={38} r={2.7} fill={c} />
        <circle cx={120} cy={46} r={2.7} fill={c} />
        <circle cx={112} cy={56} r={2.7} fill={c} opacity={0.85} />
        <circle cx={128} cy={56} r={2.7} fill={c} opacity={0.85} />
        <g opacity={0.85}>
          <line x1={200} y1={30} x2={230} y2={42} strokeDasharray="2 3" />
          <line x1={230} y1={42} x2={210} y2={54} strokeDasharray="2 3" />
          <line x1={230} y1={42} x2={272} y2={34} strokeDasharray="2 3" />
          <line x1={272} y1={34} x2={300} y2={46} strokeDasharray="2 3" />
          {emb.map(([x, y], i) => (
            <circle key={`e${x}-${y}`} cx={x} cy={y} r={2.6} fill={c} opacity={i % 3 === 2 ? 0.5 : 1} />
          ))}
        </g>
      </svg>
    );
  }

  if (chapterId === 'ch7-tracking') {
    return (
      <svg {...common} stroke={c} strokeWidth={1.6}>
        <path d="M15 30 C115 56 174 52 239 33 S339 13 385 36" strokeDasharray="4 5" opacity={0.54} />
        <path d="M15 59 C99 34 176 70 242 57 S327 34 385 58" opacity={0.42} />
        <path className="ha-micro-flow" d="M15 59 C99 34 176 70 242 57 S327 34 385 58" strokeWidth={2.3} />
        <ellipse className="ha-micro-blink" cx="120" cy="45" rx="40" ry="18" strokeDasharray="3 3" />
        <g className="ha-micro-track">
          <rect x="96" y="30" width="48" height="27" rx="4" fill={c} fillOpacity="0.10" />
          <text x="108" y="47" fill={c} stroke="none" fontSize="9">ID#1</text>
        </g>
        <g className="ha-micro-track ha-micro-track--second">
          <rect x="277" y="39" width="48" height="27" rx="4" fill={c} fillOpacity="0.10" />
          <text x="289" y="56" fill={c} stroke="none" fontSize="9">ID#2</text>
        </g>
      </svg>
    );
  }

  const joints = [[295, 27], [293, 39], [275, 46], [309, 45], [256, 62], [328, 54], [247, 58], [348, 37],
    [288, 68], [303, 67], [276, 84], [318, 79], [265, 96], [326, 95]];
  return (
    <svg {...common} viewBox="0 0 600 112" stroke={c} strokeLinecap="round">
      <g opacity="0.28">
        {Array.from({ length: 32 }, (_, i) => {
          const x = 67 + (i % 8) * 64;
          const y = 29 + Math.floor(i / 8) * 21;
          return <path key={i} d={`M${x} ${y} l16 -5 m-7 -3 l7 3 -4 5`} />;
        })}
      </g>
      <path className="ha-micro-flow" d="M28 79 H83 l10 -9 9 18 11 -25 10 19 H199 M400 79 H460 l10 -9 9 18 11 -25 10 19 H571" strokeWidth="2" />
      <g className="ha-micro-float" strokeWidth="2.2">
        <path d="M295 27 L293 39 275 46 256 62 247 58 M293 39 L309 45 328 54 348 37 M275 46 L288 68 276 84 265 96 M309 45 L303 67 318 79 326 95 M288 68 L303 67" />
        <path d="M248 53 Q257 47 266 54 M315 40 Q328 36 339 44" strokeWidth="1" strokeDasharray="3 3" />
        {joints.map(([x, y]) => <circle key={x} cx={x} cy={y} r={x === 295 ? 4.5 : 2.5} fill="white" />)}
      </g>
    </svg>
  );
}

/** 引擎层小方块：L1 / L2 / L3 各用固定语义色 */
export function LayerDots({ summary }: { summary: string }): React.ReactElement {
  const found = summary.match(/L\d/g) ?? [];
  return (
    <span className="ha-layer-dots" aria-hidden="true">
      {found.map((l) => (
        <i key={l} style={{ ['--dot' as string]: LAYER_COLORS[l] ?? '#94A3B8' }} />
      ))}
    </span>
  );
}
