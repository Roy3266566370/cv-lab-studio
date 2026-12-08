import React from 'react';

/** 模块展示外观：主题色 + 微缩示意图角标 + 指标角标（纯展示层，不侵入 registry） */
export interface ModuleVisual {
  accent: string;
  caption: string;
  metric: string;
}

export const MODULE_VISUALS: Record<string, ModuleVisual> = {
  'm1-basics-features': { accent: '#06B6D4', caption: '3×3 KERNEL', metric: 'Σ K·I' },
  'm2-classification': { accent: '#6366F1', caption: 'SOFTMAX', metric: 'p = 0.93' },
  'm3-segmentation': { accent: '#A855F7', caption: 'PIXEL MASK', metric: 'mIoU 0.91' },
  'm4-detection': { accent: '#F59E0B', caption: 'IoU · NMS', metric: 'IoU 0.86' },
  'm5-recognition': { accent: '#F43F5E', caption: '128D EMBED', metric: 'd = 0.42' },
  'm6-video-tracking': { accent: '#10B981', caption: 'KALMAN · TRACK', metric: 'x̂⁻ → x̂⁺' },
};

const FALLBACK_VISUAL: ModuleVisual = {
  accent: '#6366F1',
  caption: 'PREVIEW',
  metric: '—',
};

export function getModuleVisual(moduleId: string): ModuleVisual {
  return MODULE_VISUALS[moduleId] ?? FALLBACK_VISUAL;
}

export const LAYER_COLORS: Record<string, string> = {
  L1: '#06B6D4',
  L2: '#6366F1',
  L3: '#10B981',
};

/** 模块卡片顶部微缩示意图（纯 SVG，无外部素材） */
export function ModuleMicroSvg({ moduleId, accent }: { moduleId: string; accent: string }): React.ReactElement {
  const c = accent;
  const common = {
    className: 'ha-micro',
    viewBox: '0 0 400 74',
    preserveAspectRatio: 'xMidYMid meet' as const,
    fill: 'none',
  };

  if (moduleId === 'm1-basics-features') {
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

  if (moduleId === 'm2-classification') {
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

  if (moduleId === 'm3-segmentation') {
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

  if (moduleId === 'm4-detection') {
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

  if (moduleId === 'm5-recognition') {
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

  return (
    <svg {...common} stroke={c} strokeWidth={1.8} strokeLinecap="round">
      <path d="M14 62 C 70 54, 130 64, 190 52 S 320 40, 386 28" strokeDasharray="3 3" opacity={0.55} />
      <g className="ha-micro-float">
        <path d="M190 24 L190 33 M180 36 L200 36 M190 33 L190 45 M180 36 L174 46 M174 46 L176 56 M200 36 L206 46 M206 46 L204 56 M190 45 L183 56 M183 56 L181 66 M190 45 L197 56 M197 56 L199 66" />
        <circle cx={190} cy={24} r={3.2} fill={c} />
        <circle cx={180} cy={36} r={2.3} fill={c} />
        <circle cx={200} cy={36} r={2.3} fill={c} />
      </g>
      <ellipse cx={190} cy={45} rx={38} ry={24} opacity={0.34} strokeDasharray="2 3" />
    </svg>
  );
}

/** 引擎层小方块：L1 / L2 / L3 各用固定语义色 */
export function LayerDots({ summary }: { summary: string }): React.ReactElement {
  const found = summary.match(/L\d/g) ?? [];
  return (
    <span className="ha-layer-dots">
      {found.map((l) => (
        <i key={l} style={{ ['--dot' as string]: LAYER_COLORS[l] ?? '#94A3B8' }} />
      ))}
    </span>
  );
}
