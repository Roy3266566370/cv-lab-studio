import {
  IsoBarChart, IsoCluster, IsoCube, IsoMatrixGrid, IsoPoseMotion, IsoSheet, IsoStack, isoVisual,
} from '../../components/workbench/isoPrimitives';

const blue = '#2563EB';
const cyan = '#087F97';
const green = '#059669';
const orange = '#C2600A';
const purple = '#6D4AC6';
const red = '#C43D5B';
const slate = '#64748B';

function Arrow({ x, y, length, angle = 0, color = purple }: { x: number; y: number; length: number; angle?: number; color?: string }) {
  return (
    <path d={`M0 0 H${length} m-4 -3 l4 3 -4 3`} transform={`translate(${x} ${y}) rotate(${angle})`}
      fill="none" stroke={color} strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
  );
}

function Frame({ mode = 'scene' }: { mode?: 'scene' | 'boxes' | 'crop' | 'camera' }) {
  const crop = mode === 'crop';
  const camera = mode === 'camera';
  const x = crop ? 74 : 43;
  const w = crop ? 67 : 126;
  return (
    <>
      <ellipse cx="108" cy="70" rx={crop ? 40 : 70} ry="4" fill="#94A3B8" opacity=".16" />
      {(camera ? [12, 6] : [6]).map((offset) => (
        <IsoSheet key={offset} x={x + offset} y={24 - offset / 3} w={w} h={42} fill={cyan} stroke={cyan} grid={false} />
      ))}
      <IsoSheet x={x} y={24} w={w} h={42} fill="#E7F8FC" fillOpacity={1} stroke={cyan} grid={false} />
      <path d={`M${x + 5} 59 l${w - 10} -9`} stroke={cyan} strokeOpacity=".3" strokeWidth=".9" />
      {(crop ? [107] : [66, 104, 145]).map((position, i) => {
        const color = [blue, purple, cyan][i];
        return (
          <g key={position} transform={`translate(${position} ${34 - i * 2})`}>
            <circle r="3.4" fill={color} fillOpacity=".22" stroke={color} strokeWidth="1.1" />
            <path d="M-6 15 L-3 6 H3 L7 13 M0 6 V16 L-5 24 M0 16 L5 24" fill="none" stroke={color}
              strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
            {mode === 'boxes' && <rect x="-10" y="-6" width="20" height="33" rx="2" fill="none" stroke={orange} strokeWidth="1.15" />}
          </g>
        );
      })}
      {camera && <g fill={red}><circle cx="187" cy="25" r="3" /><text x="187" y="39" textAnchor="middle" fontSize="8" fontWeight="800">LIVE</text></g>}
    </>
  );
}

const heatPeaks = [[71, 45], [90, 32], [112, 46], [130, 32], [145, 43]];

function Heatmap({ wholeFrame = false, peak = false }: { wholeFrame?: boolean; peak?: boolean }) {
  const x = wholeFrame || peak ? 46 : 63;
  const width = wholeFrame || peak ? 121 : 88;
  const dots = wholeFrame || peak ? heatPeaks : heatPeaks.slice(1, 4);
  return (
    <>
      {!peak && [14, 7].map((offset) => (
        <IsoSheet key={offset} x={x + offset} y={25 - offset / 3} w={width} h={40} fill={purple} stroke={purple} />
      ))}
      <IsoSheet x={x} y={25} w={width} h={40} fill="#F3EEFF" fillOpacity={1} stroke={purple} />
      {dots.map(([cx, cy]) => (
        <g key={cx}>
          {[8, 5, 2.2].map((radius, i) => <circle key={radius} cx={cx} cy={cy} r={radius} fill={orange} opacity={.18 + i * .12} />)}
          {peak && <path d={`M${cx - 4} ${cy} h8 M${cx} ${cy - 4} v8`} stroke={red} strokeWidth="1.6" strokeLinecap="round" />}
        </g>
      ))}
      {!peak && <text x="108" y="76" textAnchor="middle" fill={purple} fontSize="9" fontWeight="800">{wholeFrame ? '25 通道' : '17 通道'}</text>}
    </>
  );
}

function JointGate({ hidden = false }: { hidden?: boolean }) {
  return (
    <>
      <IsoSheet x={49} y={23} w={117} h={43} fill={blue} stroke={blue} grid={false} />
      <path d="M71 53 L94 32 L118 46 L144 30" fill="none" stroke={blue} strokeWidth="1.7" />
      <path d="M118 46 L144 30" fill="none" stroke="#FFF" strokeWidth="2.3" strokeDasharray="3 3" />
      {[[71, 53], [94, 32], [118, 46], [144, 30]].map(([x, y], i) => (
        <circle key={x} cx={x} cy={y} r="4" fill={i === 3 ? (hidden ? '#DDE5EF' : red) : green} stroke="#FFF" strokeWidth="1.1" />
      ))}
      <text x="108" y="75" textAnchor="middle" fill={hidden ? slate : orange} fontSize="9" fontWeight="800">
        {hidden ? 'p < τ' : 'p ≥ τ ?'}
      </text>
    </>
  );
}

const pafVectors = [[68, 47, -32], [84, 42, -30], [96, 34, 9], [112, 38, 22], [127, 43, -24], [90, 49, 52], [106, 51, 32]];

function VectorField({ mode = 'flow' }: { mode?: 'paf' | 'flow' | 'sample' | 'gradient' }) {
  return (
    <>
      <IsoSheet x={51} y={22} w={115} h={45} fill={cyan} stroke={cyan} />
      {mode === 'paf' && (
        <>
          <path d="M66 48 L103 31 L144 46 M103 31 L106 46 L96 62 M106 46 L126 57" fill="none" stroke={slate} strokeOpacity=".36" strokeWidth="2.4" />
          {pafVectors.map(([x, y, angle]) => <Arrow key={`${x}-${y}`} x={x} y={y} angle={angle} color={purple} length={12} />)}
        </>
      )}
      {(mode === 'flow' || mode === 'sample') && [0, 1, 2].map((row) => [0, 1, 2, 3].map((column) => {
        const x = 67 + column * 24;
        const y = 30 + row * 13 - column * 2;
        return mode === 'sample'
          ? <circle key={`${row}-${column}`} cx={x} cy={y} r="2.4" fill={purple} stroke="#FFF" strokeWidth=".85" />
          : <Arrow key={`${row}-${column}`} x={x} y={y} length={11 + row * 2} angle={-29 + column * 16} color={column > 1 ? orange : purple} />;
      }))}
      {mode === 'gradient' && (
        <>
          <rect x="85" y="25" width="34" height="27" rx="3" fill={blue} fillOpacity=".26" stroke={blue} />
          <Arrow x={112} y={40} length={33} color={blue} />
          <Arrow x={69} y={36} length={21} angle={90} color={orange} />
          <g fontSize="10" fontWeight="700"><text x="146" y="36" fill={blue}>Iₓ</text><text x="60" y="39" fill={orange}>Iᵧ</text><text x="102" y="42" fill={purple} textAnchor="middle">Iₜ</text></g>
        </>
      )}
    </>
  );
}

function PairedFrames({ gray = false }: { gray?: boolean }) {
  const color = gray ? slate : blue;
  return (
    <>
      <IsoSheet x={82} y={19} w={73} h={40} fill={color} stroke={color} />
      <IsoSheet x={58} y={28} w={73} h={40} fill={gray ? '#F1F5F9' : '#EFF6FF'} fillOpacity={1} stroke={color} />
      <path d="M64 58 L80 45 L92 52 L107 37 L126 51" fill="none" stroke={color} strokeWidth="1.5" />
      <path d="M120 34 L134 25 L150 35" fill="none" stroke={color} strokeWidth="1.5" />
      <g fill={color} fontSize="9" fontWeight="700"><text x="73" y="76">I(t)</text><text x="155" y="21">I(t+1)</text></g>
    </>
  );
}

const frame = isoVisual(<Frame />, '当前帧作为同一坐标系下的检测与跟踪输入。');
const camera = isoVisual(<Frame mode="camera" />, '连续读取摄像头、视频或图片帧。');

export const POSE_VISUALS = {
  in: frame,
  yolo: isoVisual(<Frame mode="boxes" />, '先定位每个人的边界框。'),
  crop: isoVisual(<Frame mode="crop" />, '把每个检测框裁成独立的单人输入。'),
  hm17: isoVisual(<Heatmap />, '每个 COCO 关节对应一张概率热图。'),
  hm25: isoVisual(<Heatmap wholeFrame />, '在整张图上预测 BODY_25 关键点热图。'),
  peak: isoVisual(<Heatmap peak />, '热图局部极大值给出离散关节候选。'),
  paf: isoVisual(<VectorField mode="paf" />, '局部方向向量沿肢体排列，用于连接归属同一人体的关节。'),
  gate: isoVisual(<JointGate />, '将关节置信度与绘制阈值比较。'),
  rej: isoVisual(<JointGate hidden />, '低置信的关节与相连肢体不参与绘制。'),
  keep: isoVisual(<IsoPoseMotion mode="pose" joints={17} color={green} label="p ≥ τ" />, '保留的关键点按骨架拓扑相连。'),
  out: isoVisual(
    <>
      <g transform="translate(-28 7) scale(.77)"><IsoPoseMotion mode="pose" joints={17} color={blue} /></g>
      <g transform="translate(76 7) scale(.77)"><IsoPoseMotion mode="pose" joints={25} color={orange} /></g>
      <g fontSize="9" fontWeight="800" textAnchor="middle">
        <text x="55" y="76" fill={blue}>COCO-17</text><text x="159" y="76" fill={orange}>BODY_25</text>
      </g>
    </>,
    'BODY_25 骨架包含双脚的脚跟和脚趾六点。',
  ),
};

export const LK_VISUALS = {
  in: isoVisual(<PairedFrames />, '错层薄片分别表示相邻的两个时刻。'),
  gray: isoVisual(<PairedFrames gray />, '转为单通道灰度后计算空间与时间差分。'),
  grad: isoVisual(<VectorField mode="gradient" />, '水平梯度 Iₓ、竖直梯度 Iᵧ 与相邻帧亮度差 Iₜ。'),
  grid: isoVisual(<VectorField mode="sample" />, '只在规则采样网格上估计局部位移。'),
  acc: isoVisual(<IsoMatrixGrid color={purple} mode="kernel" size={2} label="M · 2×2" />, '对窗口内的梯度乘积求和，形成局部结构张量。'),
  eig: isoVisual(<IsoCluster color={blue} mode="ellipse" label="λmin ≥ τ" />, '两个方向都具备足量梯度，局部位移可求。'),
  ap: isoVisual(
    <>
      <IsoSheet x={48} y={21} w={120} h={44} fill={red} stroke={red} />
      <ellipse cx="108" cy="40" rx="40" ry="3" transform="rotate(-15 108 40)" fill={red} fillOpacity=".22" stroke={red} strokeWidth="1.5" />
      <text x="108" y="76" textAnchor="middle" fontSize="10" fill={red} fontWeight="700">λmin ≈ 0</text>
    </>,
    '近乎线状的特征值椭圆意味着沿边缘的运动无法确定。',
  ),
  solve: isoVisual(<IsoPoseMotion mode="flow" color={blue} label="(u, v)" />, '对每个有效窗口解二元线性系统，得到流向量。'),
  clip: isoVisual(
    <>
      <IsoSheet x={49} y={24} w={122} h={42} fill={cyan} stroke={cyan} grid={false} />
      <circle cx="85" cy="45" r="18" fill="none" stroke={cyan} strokeWidth="1.15" strokeDasharray="3 2" />
      <path d="M85 45 L141 22" fill="none" stroke={slate} strokeWidth="1.4" strokeDasharray="3 3" />
      <Arrow x={85} y={45} length={18} angle={-22} color={green} />
      <text x="118" y="53" fontSize="9" fill={green} fontWeight="700">‖v‖ ≤ vmax</text>
    </>,
    '缩短过大的向量并保持其方向。',
  ),
  hsv: isoVisual(<IsoPoseMotion mode="wheel" label="θ → H" />, '方向映射到色相，速度大小控制着色强度。'),
  out: isoVisual(<VectorField />, '用矢量方向与长度查看图像上的局部运动。'),
};

export const I3D_VISUALS = {
  in: isoVisual(<IsoStack layers={6} color={blue} label="T×H×W" />, '沿时间轴堆叠帧得到视频时空体。'),
  samp: isoVisual(
    <>
      {[42, 107, 172].map((x, i) => (
        <g key={x} transform={`translate(${x - 48} 6) scale(.44 .84)`}><IsoStack layers={4} color={[cyan, blue, purple][i]} /></g>
      ))}
      <Arrow x={25} y={68} length={166} color={slate} />
      <text x="196" y="72" fontSize="9" fontWeight="700" fill={slate}>t</text>
    </>,
    '在视频前、中、后三个位置采 64 帧窗口。',
  ),
  inf: isoVisual(
    <>
      <IsoSheet x={34} y={28} w={46} h={35} fill={purple} stroke={purple} />
      <Arrow x={88} y={42} length={21} />
      <g transform="translate(72 0) scale(.73 1)"><IsoCube color={purple} depth={23} height={40} label="k×k×k" /></g>
      <text x="57" y="75" textAnchor="middle" fontSize="9" fill={purple} fontWeight="700">k×k</text>
    </>,
    '将二维卷积权重沿时间轴复制并缩放，组成三维卷积核。',
  ),
  rgb: isoVisual(<IsoCube color={blue} depth={25} label="RGB · T" />, '外观流接收连续 RGB 视频帧。'),
  flow: isoVisual(
    <>
      <g transform="translate(-28 0)"><IsoCube color={cyan} depth={25} label="Flow" /></g>
      <g transform="translate(98 7) scale(.52 .8)"><VectorField /></g>
    </>,
    '运动流接收估计的水平与竖直光流。',
  ),
  sm: isoVisual(<IsoBarChart color={purple} mode="bars" values={[.08, .11, .6, .15, .04]} label="Softmax" />, '将每个窗口的类别 logits 变成概率。'),
  avg: isoVisual(<IsoBarChart color={cyan} mode="bars" values={[.09, .12, .54, .17, .05]} label="p̄" />, '对窗口概率求平均，双流示意中也据此融合概率。'),
  ood: isoVisual(<IsoBarChart color={orange} mode="bars" values={[.17, .14, .22, .19, .15]} label="isOodCase ?" />, '读取样本域外标注，识别词表外误判案例。'),
  top5: isoVisual(<IsoBarChart color={green} mode="bars" values={[.54, .17, .12, .09, .05]} label="Top-5" />, '按平均概率输出前五类动作。'),
  warn: isoVisual(<IsoBarChart color={red} mode="bars" values={[.16, .14, .15, .15, .13]} label="OOD" />, '平坦概率分布表示当前动作分类置信度低。'),
};

function Uncertainty({ mode, observation = false }: { mode: 'predict' | 'missing' | 'update'; observation?: boolean }) {
  const { radius, color, x } = {
    predict: { radius: 23, color: blue, x: 118 },
    missing: { radius: 35, color: orange, x: 132 },
    update: { radius: 12, color: green, x: 108 },
  }[mode];
  return (
    <>
      <IsoSheet x={37} y={25} w={140} h={43} fill={color} stroke={color} />
      <path d="M49 58 Q83 50 144 31" fill="none" stroke={slate} strokeWidth="1.4" strokeDasharray="3 3" />
      <ellipse cx={x} cy="41" rx={radius} ry={radius * .41} transform={`rotate(-18 ${x} 41)`}
        fill={color} fillOpacity=".19" stroke={color} strokeWidth="1.5" />
      <circle cx="61" cy="55" r="3" fill={slate} stroke="#FFF" />
      <circle cx={x} cy="41" r="3.3" fill={color} stroke="#FFF" />
      {mode === 'update' && <circle cx="96" cy="32" r="2.9" fill={red} stroke="#FFF" />}
      {observation && <circle cx="153" cy="33" r="3.4" fill={red} stroke="#FFF" />}
      <text x="108" y="76" textAnchor="middle" fill={color} fontSize="9" fontWeight="700">
        {observation ? 'zₖ ?' : { predict: 'P⁻', missing: 'P⁻ ↑', update: 'P⁺ ↓' }[mode]}
      </text>
    </>
  );
}

function SmoothTrack() {
  return (
    <>
      <IsoSheet x={36} y={22} w={143} h={46} fill={green} stroke={green} />
      <path d="M47 60 L68 46 L87 51 L105 28 L125 42 L147 23 L165 32" fill="none" stroke={slate} strokeWidth="1.2" strokeDasharray="3 2" />
      <path d="M47 60 C79 48 96 44 116 39 S147 30 165 30" fill="none" stroke={green} strokeWidth="2.15" strokeLinecap="round" />
      {[[47, 60], [68, 46], [87, 51], [105, 28], [125, 42], [147, 23], [165, 32]].map(([x, y]) => (
        <circle key={x} cx={x} cy={y} r="2.1" fill={slate} stroke="#FFF" strokeWidth=".8" />
      ))}
    </>
  );
}

export const KALMAN_VISUALS = {
  init: isoVisual(
    <>
      <IsoSheet x={46} y={21} w={124} h={47} fill={blue} stroke={blue} />
      <circle cx="78" cy="48" r="4.4" fill={blue} stroke="#FFF" strokeWidth="1.2" />
      <Arrow x={82} y={47} length={52} angle={-18} color={blue} />
      <text x="123" y="30" fill={blue} fontSize="9" fontWeight="700">v₀</text>
      <text x="68" y="61" fill={blue} fontSize="9" fontWeight="700">p₀</text>
    </>,
    '初始状态由目标位置和速度组成。',
  ),
  pred: isoVisual(<Uncertainty mode="predict" />, '常速度模型向前推一步，过程噪声扩大预测协方差。'),
  has: isoVisual(<Uncertainty mode="predict" observation />, '当前帧有红色观测坐标时才执行校正。'),
  only: isoVisual(<Uncertainty mode="missing" />, '漏检时继续外推，连续缺少观测会扩大不确定性。'),
  innov: isoVisual(
    <>
      <IsoSheet x={46} y={21} w={124} h={47} fill={blue} stroke={blue} />
      <circle cx="79" cy="48" r="4" fill={blue} stroke="#FFF" strokeWidth="1.1" />
      <circle cx="132" cy="29" r="4" fill={red} stroke="#FFF" strokeWidth="1.1" />
      <Arrow x={84} y={46} length={47} angle={-20} color={orange} />
      <text x="104" y="30" fill={orange} fontSize="10" fontWeight="700">y</text>
    </>,
    '新息指向红色观测点，表示观测与预测的残差。',
  ),
  gain: isoVisual(
    <>
      <ellipse cx="108" cy="68" rx="65" ry="4" fill="#94A3B8" opacity=".16" />
      <path d="M100 61 L108 30 L116 61Z" fill="#EEE9FC" stroke={purple} strokeWidth="1.5" />
      <path d="M52 32 L165 22" stroke={purple} strokeWidth="2" strokeLinecap="round" />
      <path d="M65 31 L53 54 H77Z M152 23 L140 46 H164Z" fill="#EFF6FF" stroke={blue} strokeWidth="1.25" />
      <g fill={slate} fontSize="9" fontWeight="700" textAnchor="middle"><text x="65" y="67">模型</text><text x="152" y="59">观测</text></g>
      <text x="108" y="18" fill={purple} fontSize="10" fontWeight="800" textAnchor="middle">Kₖ</text>
    </>,
    '卡尔曼增益衡量预测和观测的相对可信度。',
  ),
  upd: isoVisual(<Uncertainty mode="update" />, '融合观测后状态向观测靠近，协方差椭圆收紧。'),
  out: isoVisual(<SmoothTrack />, '滤波估计平滑带噪观测点，同时保留整体运动趋势。'),
  next: isoVisual(
    <>
      <IsoSheet x={45} y={24} w={50} h={33} fill={blue} stroke={blue} label="k" grid={false} />
      <IsoSheet x={124} y={24} w={50} h={33} fill={green} stroke={green} label="k+1" grid={false} />
      <Arrow x={100} y={37} length={19} color={purple} />
      <path d="M150 58 Q108 77 66 59 M70 65 L66 59 L74 60" fill="none" stroke={purple} strokeWidth="1.3" strokeDasharray="3 2" />
    </>,
    '当前后验成为下一帧的先验输入。',
  ),
};

function TrackingBox({ state }: { state: 'predict' | 'new' | 'age' | 'confirm' | 'remove' | 'hold' }) {
  const { color, label, dashed } = {
    predict: { color: blue, label: 'b̂ₜ', dashed: true },
    new: { color: purple, label: 'hits = 1', dashed: true },
    age: { color: orange, label: 'missed + 1', dashed: true },
    confirm: { color: green, label: 'ID 07', dashed: false },
    remove: { color: red, label: 'maxAge', dashed: true },
    hold: { color: orange, label: 'lost · ID 07', dashed: true },
  }[state];
  return (
    <>
      <IsoSheet x={43} y={25} w={128} h={43} fill={color} stroke={color} grid={false} />
      <path d="M58 55 Q81 54 100 43" fill="none" stroke={color} strokeWidth="1.4" strokeDasharray="3 3" />
      <rect x="98" y="26" width="24" height="30" rx="2" fill={color} fillOpacity=".14"
        stroke={color} strokeDasharray={dashed ? '3 2' : undefined} strokeWidth="1.7" />
      {state === 'remove' && <path d="M102 33 L118 50 M118 33 L102 50" stroke={red} strokeWidth="2" strokeLinecap="round" />}
      <text x="115" y="77" textAnchor="middle" fill={color} fontSize="9" fontWeight="800">{label}</text>
    </>
  );
}

function GateCost({ blocked = false }: { blocked?: boolean }) {
  return (
    <>
      <IsoSheet x={43} y={25} w={127} h={43} fill={purple} stroke={purple} grid={false} />
      {[0, 1, 2].map((row) => [0, 1, 2].map((col) => {
        const unavailable = row === 0 && col === 2;
        return (
          <rect key={`${row}-${col}`} x={67 + col * 13} y={24 + row * 13 - col * 2} rx="1.5" width="11" height="11"
            fill={unavailable ? red : green} fillOpacity={unavailable ? '.32' : '.14'} stroke={unavailable ? red : green} strokeWidth=".85" />
        );
      }))}
      <text x="135" y="43" textAnchor="middle" fill={blocked ? red : purple} fontSize="11" fontWeight="800">{blocked ? '∞' : 'C ≤ τ ?'}</text>
    </>
  );
}

function Assignment() {
  return (
    <>
      <IsoSheet x={46} y={21} w={124} h={47} fill={green} stroke={green} grid={false} />
      <g stroke={slate} strokeOpacity=".38" strokeWidth="1" strokeDasharray="2 3">
        <path d="M77 29 L137 29 M77 42 L137 54 M77 55 L137 41" />
      </g>
      <g stroke={green} strokeWidth="1.65"><path d="M77 29 L137 41 M77 42 L137 29 M77 55 L137 54" /></g>
      {[29, 42, 55].map((y) => <circle key={`a-${y}`} cx="77" cy={y} r="4" fill={blue} stroke="#FFF" />)}
      {[29, 41, 54].map((y) => <circle key={`b-${y}`} cx="137" cy={y} r="4" fill={green} stroke="#FFF" />)}
      <g textAnchor="middle" fill={slate} fontWeight="700" fontSize="9"><text x="77" y="77">轨迹</text><text x="137" y="77">检测</text></g>
    </>
  );
}

function TrackingTrails() {
  return (
    <>
      <ellipse cx="108" cy="69" rx="73" ry="4.5" fill="#94A3B8" opacity=".16" />
      <IsoSheet x={36} y={22} w={145} h={46} fill={blue} stroke={blue} grid={false} />
      {[
        { x: 90, y: 35, color: blue, trail: 'M44 58 Q64 60 79 47 T94 46', id: '03' },
        { x: 121, y: 24, color: purple, trail: 'M71 52 Q95 46 111 35 L126 34', id: '07' },
        { x: 152, y: 27, color: green, trail: 'M102 57 Q126 53 137 41 L157 38', id: '11' },
      ].map(({ x, y, color, trail, id }) => (
        <g key={id}>
          <path d={trail} stroke={color} strokeWidth="1.55" strokeLinecap="round" fill="none" />
          <rect x={x} y={y} width="12" height="21" rx="1.5" fill={color} fillOpacity=".18" stroke={color} strokeWidth="1.45" />
          <text x={x + 6} y={y - 3} textAnchor="middle" fill={color} fontSize="7.5" fontWeight="800">#{id}</text>
        </g>
      ))}
    </>
  );
}

const prediction = isoVisual(<TrackingBox state="predict" />, '虚线框显示当前时刻由历史状态外推的位置。');
const trails = isoVisual(<TrackingTrails />, '颜色和 ID 区分不同轨迹，并绘制近期中心点形成的尾迹。');

export const DEEPSORT_VISUALS = {
  frame,
  det: isoVisual(
    <>
      <g transform="translate(-16 3) scale(.86)"><Frame mode="boxes" /></g>
      <g transform="translate(133 23) scale(.34 .63)"><IsoBarChart color={purple} mode="vector" /></g>
      <text x="173" y="20" textAnchor="middle" fill={purple} fontSize="9" fontWeight="700">128D</text>
    </>,
    '回放使用行人框，原版 DeepSORT 可另提取 128 维外观向量。',
  ),
  pred: prediction,
  cost: isoVisual(<IsoMatrixGrid mode="cost" color={purple} size={4} label="C(i,j)" />, '矩阵每格是一条轨迹和一个检测的联合代价。'),
  gate: isoVisual(<GateCost />, '代价超门限的配对从可行匹配中排除。'),
  ban: isoVisual(<GateCost blocked />, '不可用的矩阵格以无穷大标记。'),
  km: isoVisual(<Assignment />, '绿色边构成一一匹配且使总代价最小。'),
  m: isoVisual(<TrackingBox state="confirm" />, '命中轨迹用检测框校正位置并延续原 ID。'),
  ut: isoVisual(<TrackingBox state="age" />, '未匹配的轨迹累加丢失帧数。'),
  ud: isoVisual(<TrackingBox state="new" />, '未匹配的检测可初始化一条新轨迹。'),
  trail: trails,
};

export const LIVE_ACTION_VISUALS = {
  cam: camera,
  mp: isoVisual(<IsoCube color={purple} label="MediaPipe · 33" />, 'MediaPipe Pose 从每帧提取 33 个关节点。'),
  vis: isoVisual(<JointGate />, '逐关节根据可见度选择观测校正或惯性外推。'),
  kf: isoVisual(<SmoothTrack />, '可见关节用观测校正后，运动轨迹更平滑。'),
  ext: isoVisual(<Uncertainty mode="missing" />, '暂时被遮挡的关节沿上一时刻运动趋势外推。'),
  geo: isoVisual(
    <>
      <IsoPoseMotion mode="pose" joints={33} color={blue} />
      <path d="M88 29 Q93 27 96 34 M114 48 Q118 44 123 46 M111 27 Q112 31 118 31" fill="none" stroke={orange} strokeWidth="1.5" />
      <text x="147" y="42" fill={orange} fontSize="12" fontWeight="800">θ</text>
    </>,
    '测量肘、膝、肩等关节两侧骨段的夹角。',
  ),
  norm: isoVisual(
    <>
      <g transform="translate(-22 0)"><IsoPoseMotion mode="pose" joints={33} color={blue} /></g>
      <path d="M79 24 V19 H93 V24 M79 17 V20 M93 17 V20 M96 20 L121 25" fill="none" stroke={orange} strokeWidth="1.3" />
      <path d="M123 46 L166 41 M123 42 V50 M132 43 V47 M140 40 V48 M149 41 V45 M158 38 V46 M166 37 V45"
        fill="none" stroke={orange} strokeWidth="1.45" />
      <text x="145" y="31" textAnchor="middle" fill={orange} fontSize="9" fontWeight="700">肩宽 = 1</text>
    </>,
    '以肩宽为尺度，减小不同距离和人物大小的影响。',
  ),
  rule: isoVisual(<IsoBarChart color={purple} values={[.29, .48, .75, .26, .22, .16, .18]} label="7 类动作" />, '每类动作按关节几何与短时运动分别打分。'),
  vote: isoVisual(
    <>
      <IsoSheet x={34} y={25} w={143} h={37} fill={purple} stroke={purple} grid={false} />
      {[blue, blue, orange, green, green, green].map((color, i) => (
        <rect key={i} x={43 + i * 21} y={35 - i} width="15" height="15" rx="2.5" fill={color} fillOpacity={.22 + i * .07} stroke={color} strokeWidth="1" />
      ))}
      <Arrow x={43} y={67} length={128} color={purple} />
      <text x="177" y="70" fill={purple} fontSize="9" fontWeight="700">t</text>
    </>,
    '在连续帧队列中加权投票，近期帧影响更大。',
  ),
  cnt: isoVisual(
    <>
      <IsoBarChart color={green} mode="curve" values={[.08, .14, .77, .84, .81, .11, .09, .77, .81, .76, .11]} label="动作计数" />
      <path d="M35 39 H180" fill="none" stroke={orange} strokeWidth="1.1" strokeDasharray="3 2" />
      <g fill={orange} fontSize="9" fontWeight="800"><text x="75" y="18">+1</text><text x="138" y="18">+1</text></g>
    </>,
    '一次完整的持续动作与回落触发一次计数。',
  ),
  out: isoVisual(
    <>
      <IsoSheet x={41} y={22} w={130} h={46} fill={green} stroke={green} grid={false} />
      <g transform="translate(0 10) scale(.78)"><IsoPoseMotion mode="pose" joints={33} color={green} /></g>
      <rect x="116" y="26" width="47" height="15" rx="4" fill="#FFF" stroke={green} />
      <text x="139" y="37" textAnchor="middle" fill={green} fontSize="9" fontWeight="800">深蹲 × 2</text>
    </>,
    '实时画面叠加骨架、当前动作标签与完成次数。',
  ),
};

export const LIVE_MOT_VISUALS = {
  cam: camera,
  det: isoVisual(<IsoCube color={purple} label="EfficientDet Lite0" />, '运行本地检测模型得到候选目标框与置信度。'),
  app: isoVisual(<IsoBarChart color={blue} values={[.23, .64, .34, .11, .45, .61, .83, .39, .32, .12, .2, .45]} label="4³ = 64D" />, 'RGB 每通道量化四档，得到 64 维联合颜色直方图。'),
  pred: prediction,
  match: isoVisual(<IsoMatrixGrid mode="cost" color={purple} size={4} label="IoU + dcos" />, '结合重叠面积和外观距离，为轨迹和检测做一一匹配。'),
  m: isoVisual(<Assignment />, '对命中配对更新框位置、尺度和外观向量。'),
  hits: isoVisual(
    <>
      <IsoSheet x={44} y={25} w={127} h={38} fill={green} stroke={green} grid={false} />
      <rect x="63" y="33" width="26" height="24" rx="3" fill="#F5F3FF" stroke={purple} strokeDasharray="3 2" />
      <Arrow x={97} y={44} length={23} color={green} />
      <rect x="129" y="28" width="26" height="24" rx="3" fill="#ECFDF5" stroke={green} strokeWidth="1.5" />
      <path d="M136 40 L140 44 L149 35" fill="none" stroke={green} strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
      <text x="108" y="75" textAnchor="middle" fill={green} fontSize="9" fontWeight="800">hits ≥ 2 ?</text>
    </>,
    '默认连续两帧命中后，试用轨迹转为正式轨迹。',
  ),
  conf: trails,
  lost: isoVisual(<TrackingBox state="age" />, '累计丢失帧数并检查是否需要淘汰轨迹。'),
  del: isoVisual(<TrackingBox state="remove" />, '试用轨迹一旦漏检即移除，正式轨迹超过保活上限后移除。'),
  keep: isoVisual(<TrackingBox state="hold" />, '仍在保活期的轨迹用虚线预测框延续原 ID。'),
  new: isoVisual(<TrackingBox state="new" />, '新检测首先建立命中一次的试用轨迹。'),
};
