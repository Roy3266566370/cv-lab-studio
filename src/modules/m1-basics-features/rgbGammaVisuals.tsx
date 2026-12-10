import type { FlowNodeVisual } from '../../components/workbench/AlgorithmFlowchartPanel';
import { IsoSheet, isoSheetPoints } from '../../components/workbench/isoPrimitives';
import { clampByte, type ChannelMode } from '../../core/algorithms/imageOps';

export interface BuildRgbGammaIsoParams {
  channelMode: ChannelMode;
  gamma: number;
}

/** 构造论文 / 教科书级 2.5D 立体纯矢量示意图（不依赖真实照片，画面干净统一） */
export function buildRgbGammaNodeVisuals({
  channelMode,
  gamma,
}: BuildRgbGammaIsoParams): Partial<Record<string, FlowNodeVisual>> {
  const gSafe = Math.max(0.1, gamma);
  const midOut = clampByte(Math.round(255 * Math.pow(128 / 255, gSafe)));

  // 伽马曲线路径（清爽浅底坐标图）
  const gx0 = 26;
  const gx1 = 116;
  const gyB = 64;
  const gyT = 14;
  const curvePts: string[] = [];
  for (let i = 0; i <= 24; i++) {
    const t = i / 24;
    const v = Math.pow(t, gSafe);
    const px = gx0 + t * (gx1 - gx0);
    const py = gyB - v * (gyB - gyT);
    curvePts.push(`${i === 0 ? 'M' : 'L'} ${px.toFixed(1)} ${py.toFixed(1)}`);
  }
  const curvePath = curvePts.join(' ');
  const areaPath = `${curvePath} L ${gx1} ${gyB} L ${gx0} ${gyB} Z`;
  const midX = gx0 + (128 / 255) * (gx1 - gx0);
  const midY = gyB - (midOut / 255) * (gyB - gyT);

  // 输出立体平面的语义色（根据当前通道轻柔变化）
  const outTheme =
    channelMode === 'r'
      ? { top: '#FDA4AF', bot: '#EF4444', stroke: '#E11D48', tag: 'R 通道输出' }
      : channelMode === 'g'
        ? { top: '#6EE7B7', bot: '#10B981', stroke: '#059669', tag: 'G 通道输出' }
        : channelMode === 'b'
          ? { top: '#93C5FD', bot: '#3B82F6', stroke: '#2563EB', tag: 'B 通道输出' }
          : channelMode === 'gray'
            ? { top: '#E2E8F0', bot: '#64748B', stroke: '#475569', tag: 'Gray 输出' }
            : { top: '#67E8F9', bot: '#6366F1', stroke: '#059669', tag: 'RGB 输出' };

  return {
    // 1. 输入彩色图：带 3 层 RGB 侧边厚度的 2.5D 图像立体块 + 极简几何风景图标
    in: {
      renderSvg: (idPrefix) => (
        <>
          <defs>
            <linearGradient id={`${idPrefix}-sky`} x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stopColor="#ECFEFF" />
              <stop offset="100%" stopColor="#E0E7FF" />
            </linearGradient>
          </defs>
          {/* 底部投影 */}
          <ellipse cx="108" cy="70" rx="46" ry="5" fill="#94A3B8" fillOpacity="0.18" />
          {/* 后侧两层立体厚度边（体现 RGB 3 通道厚度） */}
          <IsoSheet x={72} y={22} w={54} h={42} dy={9} fill="#3B82F6" fillOpacity={0.18} stroke="#3B82F6" strokeWidth={1.1} grid={false} />
          <IsoSheet x={67} y={24} w={54} h={42} dy={9} fill="#10B981" fillOpacity={0.18} stroke="#10B981" strokeWidth={1.1} grid={false} />
          {/* 正面 2.5D 图像平面 */}
          <polygon
            points={isoSheetPoints(62, 26, 54, 42, 9)}
            fill={`url(#${idPrefix}-sky)`}
            stroke="#0891B2"
            strokeWidth="1.6"
            strokeLinejoin="round"
          />
          {/* 平面内极简矢量山峰与太阳（无真实照片，纯学术图标感） */}
          <circle cx="99" cy="33" r="4.8" fill="#F59E0B" fillOpacity="0.88" />
          <path
            d="M 65 64 L 78 46 L 88 56 L 97 44 L 113 56 L 113 57 L 65 65 Z"
            fill="#06B6D4"
            fillOpacity="0.55"
          />
          <path d="M 65 65 L 78 46 L 88 56 L 97 44 L 113 56" fill="none" stroke="#0E7490" strokeWidth="1.2" strokeLinejoin="round" />
          {/* 尺寸标注 H / W / 3 */}
          <g stroke="#64748B" strokeWidth="0.9" fill="#475569" fontFamily="var(--font-mono)" fontSize="9" fontWeight="700">
            <line x1="54" y1="26" x2="54" y2="68" strokeDasharray="2 2" />
            <text x="46" y="50" textAnchor="middle" stroke="none">H</text>
            <text x="90" y="75" textAnchor="middle" stroke="none">W</text>
            <text x="135" y="42" textAnchor="start" stroke="none" fill="#0891B2">RGB</text>
          </g>
        </>
      ),
    },

    // 2. 采样像素张量 H×W×3：三张错层立体的 R/G/B 透明薄片 + 网格采样单元 + 维度标尺
    tensor: {
      renderSvg: () => (
        <>
          <ellipse cx="106" cy="71" rx="54" ry="5" fill="#94A3B8" fillOpacity="0.16" />
          {/* 后 → 中 → 前：R / G / B 三张立体倾斜透明薄片 */}
          <IsoSheet x={54} y={24} w={46} h={42} dy={10} fill="#EF4444" fillOpacity={0.2} stroke="#EF4444" strokeWidth={1.35} />
          <IsoSheet x={76} y={24} w={46} h={42} dy={10} fill="#10B981" fillOpacity={0.2} stroke="#10B981" strokeWidth={1.35} />
          <IsoSheet x={98} y={24} w={46} h={42} dy={10} fill="#3B82F6" fillOpacity={0.2} stroke="#3B82F6" strokeWidth={1.5} />

          {/* 贯穿三张立体薄片的同一像素点 (x, y) 虚线采样轴 */}
          <line x1="76" y1="41" x2="120" y2="41" stroke="#4F46E5" strokeWidth="1.4" strokeDasharray="2.5 2" />
          <circle cx="76" cy="41" r="2.6" fill="#EF4444" stroke="#FFFFFF" strokeWidth="1" />
          <circle cx="98" cy="41" r="2.6" fill="#10B981" stroke="#FFFFFF" strokeWidth="1" />
          <circle cx="120" cy="41" r="3" fill="#4F46E5" stroke="#FFFFFF" strokeWidth="1.2" />

          {/* 顶部 R / G / B 标签 */}
          <g fontFamily="var(--font-mono)" fontSize="9.5" fontWeight="800" textAnchor="middle">
            <text x="64" y="13" fill="#DC2626">R</text>
            <text x="86" y="13" fill="#059669">G</text>
            <text x="108" y="13" fill="#2563EB">B</text>
          </g>
          {/* 立体维度标注 H / W / C=3 */}
          <g fontFamily="var(--font-mono)" fontSize="9" fontWeight="700" fill="#475569">
            <text x="44" y="49" textAnchor="middle">H</text>
            <line x1="54" y1="71" x2="100" y2="71" stroke="#94A3B8" strokeWidth="1" />
            <text x="77" y="78" textAnchor="middle" fill="#4F46E5">3 层</text>
            <text x="155" y="45" fill="#4F46E5">(x,y)</text>
            <text x="128" y="67" textAnchor="middle">W</text>
          </g>
        </>
      ),
    },

    // 3. 感知亮度 Y：左侧 3 层 RGB 立体片按 0.299 / 0.587 / 0.114 汇聚压缩成右侧 1 层单通道立体灰片
    luma: {
      renderSvg: () => (
        <>
          {/* 左侧三层彩色薄片 */}
          <IsoSheet x={22} y={24} w={30} h={36} dy={7} fill="#EF4444" fillOpacity={0.22} stroke="#EF4444" strokeWidth={1.25} grid={false} />
          <IsoSheet x={33} y={24} w={30} h={36} dy={7} fill="#10B981" fillOpacity={0.24} stroke="#10B981" strokeWidth={1.35} grid={false} />
          <IsoSheet x={44} y={24} w={30} h={36} dy={7} fill="#3B82F6" fillOpacity={0.22} stroke="#3B82F6" strokeWidth={1.25} grid={false} />

          {/* 中间加权汇聚线与公式 */}
          <g stroke="#6366F1" strokeWidth="1.2" fill="none" strokeDasharray="3 2">
            <path d="M 76 26 Q 102 32 126 39" />
            <path d="M 76 41 L 126 41" strokeDasharray="none" strokeWidth="1.6" />
            <path d="M 76 56 Q 102 50 126 43" />
          </g>
          <path d="M 122 37 L 128 41 L 122 45" fill="none" stroke="#4F46E5" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />

          {/* 权重小标 */}
          <g fontFamily="var(--font-mono)" fontSize="8" fontWeight="700" textAnchor="middle">
            <text x="100" y="21" fill="#DC2626">0.30R</text>
            <text x="100" y="37" fill="#059669">0.59G</text>
            <text x="100" y="65" fill="#2563EB">0.11B</text>
          </g>

          {/* 右侧单层立体灰度薄片 */}
          <ellipse cx="160" cy="68" rx="22" ry="3.5" fill="#94A3B8" fillOpacity="0.18" />
          <IsoSheet
            x={136}
            y={22}
            w={46}
            h={40}
            dy={9}
            fill="#64748B"
            fillOpacity={0.22}
            stroke="#334155"
            strokeWidth={1.6}
            label="Y"
            labelColor="#1E293B"
          />
          <text x="160" y="74" textAnchor="middle" fontSize="8.5" fontWeight="700" fill="#64748B" fontFamily="var(--font-mono)">
            H×W×1
          </text>
        </>
      ),
    },

    // 4. RGB / 灰度通道拆分：三张立体薄片横向炸开分离，当前激活通道柔和点亮
    channel: {
      renderSvg: () => {
        const isGray = channelMode === 'gray';
        const layers = [
          { key: 'r', label: 'R', x: 24, fill: '#EF4444', stroke: '#DC2626' },
          { key: 'g', label: 'G', x: 86, fill: '#10B981', stroke: '#059669' },
          { key: 'b', label: 'B', x: 148, fill: '#3B82F6', stroke: '#2563EB' },
        ] as const;
        return (
          <>
            {/* 底部连接基线表达“从同一张图拆出” */}
            <line x1="46" y1="68" x2="170" y2="68" stroke="#CBD5E1" strokeWidth="1" strokeDasharray="3 3" />
            {layers.map((layer) => {
              const active = channelMode === 'rgb' || channelMode === 'gamma' || channelMode === layer.key;
              const lift = active && !isGray ? -3 : 0;
              return (
                <g key={layer.key} opacity={isGray ? 0.42 : active ? 1 : 0.34} transform={`translate(0, ${lift})`}>
                  <IsoSheet
                    x={layer.x}
                    y={23}
                    w={42}
                    h={40}
                    dy={9}
                    fill={layer.fill}
                    fillOpacity={active && !isGray ? 0.24 : 0.12}
                    stroke={layer.stroke}
                    strokeWidth={active && !isGray ? 1.8 : 1.15}
                    label={layer.label}
                  />
                </g>
              );
            })}
            {isGray && (
              <g transform="translate(108, 41)">
                <rect x="-42" y="-11" width="84" height="22" rx="11" fill="#FFFFFF" stroke="#475569" strokeWidth="1.4" />
                <text x="0" y="3.5" textAnchor="middle" fontSize="9.5" fontWeight="800" fill="#1E293B" fontFamily="var(--font-mono)">
                  GRAY [Y,Y,Y]
                </text>
              </g>
            )}
          </>
        );
      },
    },

    // 5. 构建 256 项伽马 LUT：清爽浅底科学曲线坐标图 + 右侧 LUT[0..255] 查找表图标
    lut: {
      renderSvg: (idPrefix) => (
        <>
          <defs>
            <linearGradient id={`${idPrefix}-lut-fill`} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#4F46E5" stopOpacity="0.24" />
              <stop offset="100%" stopColor="#06B6D4" stopOpacity="0.02" />
            </linearGradient>
          </defs>
          {/* 左侧坐标轴与网格 */}
          <rect x={gx0} y={gyT} width={gx1 - gx0} height={gyB - gyT} rx="4" fill="#F8FAFF" stroke="#CBD5E1" strokeWidth="1" />
          <line x1={gx0} y1={gyB} x2={gx1} y2={gyT} stroke="#94A3B8" strokeWidth="1" strokeDasharray="3 3" />
          <path d={areaPath} fill={`url(#${idPrefix}-lut-fill)`} />
          <path d={curvePath} fill="none" stroke="#4F46E5" strokeWidth="2.2" strokeLinecap="round" />
          <line x1={midX} y1={gyB} x2={midX} y2={midY} stroke="#06B6D4" strokeWidth="1" strokeDasharray="2 2" />
          <line x1={gx0} y1={midY} x2={midX} y2={midY} stroke="#06B6D4" strokeWidth="1" strokeDasharray="2 2" />
          <circle cx={midX} cy={midY} r="3.4" fill="#FFFFFF" stroke="#4F46E5" strokeWidth="1.8" />
          {/* 坐标轴标注 */}
          <text x="13" y="42" textAnchor="middle" fontSize="8" fontWeight="700" fill="#64748B" fontFamily="var(--font-mono)">
            Out
          </text>
          <text x="71" y="75" textAnchor="middle" fontSize="8" fontWeight="700" fill="#64748B" fontFamily="var(--font-mono)">
            In (0–255)
          </text>

          {/* 箭头指向右侧 256 项 LUT 表 */}
          <path d="M 122 40 L 136 40" stroke="#6366F1" strokeWidth="1.4" strokeLinecap="round" />
          <path d="M 133 36.5 L 138 40 L 133 43.5" fill="none" stroke="#6366F1" strokeWidth="1.4" strokeLinecap="round" />

          {/* 右侧极简 LUT 查找表图示 */}
          <g transform="translate(144, 14)">
            <rect width="58" height="50" rx="6" fill="#FFFFFF" stroke="#6366F1" strokeWidth="1.25" />
            <rect width="58" height="14" rx="5" fill="#EEF2FF" />
            <text x="29" y="10" textAnchor="middle" fontSize="8.5" fontWeight="800" fill="#4338CA" fontFamily="var(--font-mono)">
              LUT[256]
            </text>
            <g fontFamily="var(--font-mono)" fontSize="8" fill="#475569">
              <text x="6" y="25">0 → 0</text>
              <text x="6" y="36" fill="#4F46E5" fontWeight="700">128 → {midOut}</text>
              <text x="6" y="47">255 → 255</text>
            </g>
          </g>
        </>
      ),
    },

    // 6. 输出映射图像：带柔和色调梯度的 2.5D 成品输出立体平面 + 绿色完成角标
    out: {
      renderSvg: (idPrefix) => (
        <>
          <defs>
            <linearGradient id={`${idPrefix}-out-face`} x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stopColor={outTheme.top} stopOpacity={gamma < 1 ? 0.52 : 0.36} />
              <stop offset="100%" stopColor={outTheme.bot} stopOpacity={gamma > 1 ? 0.56 : 0.32} />
            </linearGradient>
          </defs>
          <ellipse cx="104" cy="70" rx="44" ry="5" fill="#94A3B8" fillOpacity="0.18" />
          {/* 2.5D 立体成品输出图 */}
          <polygon
            points={isoSheetPoints(58, 24, 62, 43, 10)}
            fill={`url(#${idPrefix}-out-face)`}
            stroke={outTheme.stroke}
            strokeWidth="1.7"
            strokeLinejoin="round"
          />
          {/* 极简内部网格 + 亮度渐变波纹 */}
          <g stroke={outTheme.stroke} strokeOpacity="0.28" strokeWidth="0.75">
            <line x1="79" y1="20.6" x2="79" y2="63.6" />
            <line x1="99" y1="17.3" x2="99" y2="60.3" />
            <line x1="58" y1="38.5" x2="120" y2="28.5" />
            <line x1="58" y1="53" x2="120" y2="43" />
          </g>
          <path
            d="M 63 59 Q 84 44 115 41"
            fill="none"
            stroke="#FFFFFF"
            strokeWidth="2"
            strokeLinecap="round"
            strokeOpacity="0.88"
          />
          {/* 右侧干净输出规格说明 */}
          <g fontFamily="var(--font-mono)" fontWeight="700">
            <rect x="130" y="21" width="74" height="17" rx="8.5" fill="#ECFDF5" stroke="#10B981" strokeWidth="1" />
            <text x="167" y="32.5" textAnchor="middle" fontSize="8.5" fill="#047857">
              {outTheme.tag}
            </text>
            <text x="167" y="51" textAnchor="middle" fontSize="8.5" fill="#475569">
              γ = {gamma.toFixed(2)}
            </text>
            <text x="167" y="63" textAnchor="middle" fontSize="8" fill="#94A3B8">
              H × W × 3
            </text>
          </g>
        </>
      ),
    },
  };
}
