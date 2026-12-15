import {
  IsoBarChart, IsoCluster, IsoCube, IsoMatrixGrid, IsoSheet, IsoWarpGrid, isoVisual,
} from '../../components/workbench/isoPrimitives';

const blue = '#2563EB';
const cyan = '#0891B2';
const green = '#059669';
const orange = '#C2600A';
const purple = '#6D4AC6';
const red = '#C43D5B';
const slate = '#64748B';

const landmarks5 = [[-9, -4], [9, -4], [0, 3], [-6, 11], [6, 11]];
const landmarkContours = [
  Array.from({ length: 17 }, (_, i) => {
    const angle = Math.PI * i / 16;
    return [-18 * Math.cos(angle), -1 + 20 * Math.sin(angle)];
  }),
  [[-15, -9], [-12, -11], [-9, -12], [-6, -11], [-3, -10]],
  [[3, -10], [6, -11], [9, -12], [12, -11], [15, -9]],
  [[0, -8], [0, -5], [0, -2], [0, 1]],
  [[-4, 3], [-2, 4], [0, 5], [2, 4], [4, 3]],
  [[-14, -4], [-11, -6], [-7, -6], [-4, -4], [-7, -2], [-11, -2]],
  [[4, -4], [7, -6], [11, -6], [14, -4], [11, -2], [7, -2]],
  [[-9, 11], [-6, 9], [-3, 8], [0, 9], [3, 8], [6, 9], [9, 11], [6, 13], [3, 14], [0, 15], [-3, 14], [-6, 13]],
  [[-6, 11], [-3, 10], [0, 10], [3, 10], [6, 11], [3, 12], [0, 13], [-3, 12]],
];

function FaceGlyph({ color, points = 0 }: { color: string; points?: 0 | 5 | 68 }) {
  return (
    <g>
      <path d="M-25 26 Q-24 17 -11 15 H11 Q24 17 25 26Z" fill={color} fillOpacity=".16" stroke={color} strokeWidth="1.1" />
      <ellipse cy="-1" rx="18" ry="21" fill="#FFF" stroke={color} strokeWidth="1.35" />
      <path d="M-13 -4 Q-9 -7 -5 -4 M5 -4 Q9 -7 13 -4 M0 -2 L-1 3 L2 4 M-6 11 Q0 14 6 11"
        fill="none" stroke={color} strokeOpacity=".64" strokeWidth="1.1" strokeLinecap="round" />
      {points === 5 && landmarks5.map(([x, y]) => (
        <circle key={`${x}-${y}`} cx={x} cy={y} r="2.6" fill={color} stroke="#FFF" strokeWidth=".85" />
      ))}
      {points === 68 && landmarkContours.map((contour, i) => (
        <g key={i}>
          <polyline points={contour.map(([x, y]) => `${x},${y}`).join(' ')} fill="none" stroke={color} strokeWidth=".75" />
          {contour.map(([x, y], index) => <circle key={index} cx={x} cy={y} r=".85" fill={color} />)}
        </g>
      ))}
    </g>
  );
}

function FaceCard({ color, sizeLabel, points = 0 }: { color: string; sizeLabel?: string; points?: 0 | 5 | 68 }) {
  return (
    <>
      <ellipse cx="106" cy="69" rx="47" ry="5" fill="#94A3B8" opacity=".16" />
      <IsoSheet x={77} y={18} w={67} h={45} fill={color} stroke={color} grid={false} />
      <IsoSheet x={70} y={21} w={67} h={45} fill="#FFF" fillOpacity={0.95} stroke={color} grid={false} />
      <g transform="translate(103 40) scale(.75)"><FaceGlyph color={color} points={points} /></g>
      {sizeLabel && <text x="156" y="43" fill={color} fontSize="10" fontWeight="700">{sizeLabel}</text>}
    </>
  );
}

function GroupPhoto({ detected = false, landmarks = detected }: { detected?: boolean; landmarks?: boolean }) {
  return (
    <>
      <ellipse cx="108" cy="70" rx="69" ry="4.5" fill="#94A3B8" opacity=".16" />
      <IsoSheet x={37} y={21} w={134} h={45} fill={blue} stroke={blue} grid={false} />
      {[
        { x: 65, y: 45, tilt: -11, color: blue },
        { x: 105, y: 41, tilt: 7, color: detected ? orange : purple },
        { x: 144, y: 40, tilt: -8, color: cyan },
      ].map(({ x, y, tilt, color }, i) => (
        <g key={x} transform={`translate(${x} ${y}) rotate(${tilt}) scale(.7)`}>
          <FaceGlyph color={color} points={landmarks && i === 1 ? 5 : 0} />
          {detected && <rect x="-22" y="-24" width="44" height="47" rx="2" fill="none" stroke={color}
            strokeDasharray={i === 1 ? undefined : '3 2'} strokeWidth="1.85" />}
        </g>
      ))}
    </>
  );
}

function Alignment() {
  return (
    <>
      <IsoSheet x={31} y={22} w={60} h={44} fill={orange} stroke={orange} />
      <IsoSheet x={124} y={22} w={60} h={44} fill={blue} stroke={blue} />
      <g transform="translate(61 41) rotate(-19) scale(.7)"><FaceGlyph color={orange} points={5} /></g>
      <g transform="translate(154 41) scale(.7)"><FaceGlyph color={blue} points={5} /></g>
      <path d="M96 43 H118 M113 38 L118 43 L113 48" fill="none" stroke={purple} strokeWidth="1.6" strokeLinejoin="round" />
      <text x="107" y="32" textAnchor="middle" fill={purple} fontSize="10" fontWeight="800">M</text>
    </>
  );
}

function Confidence({ rejected }: { rejected?: boolean }) {
  return (
    <>
      <IsoSheet x={42} y={25} w={130} h={40} fill={orange} stroke={orange} grid={false} />
      <path d="M58 48 H157 M108 26 V58" fill="none" stroke={slate} strokeWidth="1.2" strokeDasharray="3 2" />
      <path d="M58 48 H90" stroke={red} strokeWidth="5" strokeLinecap="round" />
      {!rejected && <path d="M111 48 H151" stroke={green} strokeWidth="5" strokeLinecap="round" />}
      <text x="108" y="20" textAnchor="middle" fill={slate} fontSize="10" fontWeight="700">τdet</text>
      {rejected && <path d="M80 31 L91 42 M91 31 L80 42" stroke={red} strokeWidth="2.4" strokeLinecap="round" />}
    </>
  );
}

function Gallery({ enrolling = false }: { enrolling?: boolean }) {
  const x = enrolling ? 139 : 108;
  return (
    <>
      <ellipse cx={x} cy="66" rx="41" ry="5" fill="#94A3B8" opacity=".16" />
      {[51, 39, 27].map((y) => (
        <g key={y}>
          <path d={`M${x - 35} ${y} v10 a35 8 0 0 0 70 0 v-10`} fill="#EDE9FE" stroke={purple} strokeWidth="1.15" />
          <ellipse cx={x} cy={y} rx="35" ry="8" fill="#F5F3FF" stroke={purple} strokeWidth="1.3" />
        </g>
      ))}
      {[11, 5, 8, 12, 6, 9].map((height, i) => (
        <rect key={i} x={x - 17 + i * 6} y={29 - height} width="4" height={height} rx="1" fill={purple} opacity=".7" />
      ))}
      {enrolling && (
        <g stroke={green} strokeWidth="1.5" fill="none" strokeLinejoin="round" strokeLinecap="round">
          <rect x="42" y="29" width="26" height="30" rx="4" fill="#ECFDF5" />
          <path d="M49 44 H61 M55 38 V50 M75 44 H99 M93 39 L99 44 L93 49" />
        </g>
      )}
    </>
  );
}

function Identity({ accepted, label = 'Hopkins' }: { accepted: boolean; label?: string }) {
  const color = accepted ? green : red;
  return (
    <>
      <ellipse cx="108" cy="65" rx="64" ry="5" fill="#94A3B8" opacity=".16" />
      <IsoSheet x={51} y={22} w={124} h={37} fill={color} stroke={color} grid={false} />
      <IsoSheet x={44} y={26} w={124} h={37} fill="#FFF" fillOpacity={0.95} stroke={color} grid={false} />
      <circle cx="69" cy="44" r="11" fill={color} fillOpacity=".15" stroke={color} strokeWidth="1.15" />
      <path d={accepted ? 'M63 44 L67 48 L75 39' : 'M65 40 L73 48 M73 40 L65 48'} fill="none"
        stroke={color} strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" />
      <text x="91" y="47" fill={color} fontSize="11" fontWeight="800">{accepted ? label : 'Unknown'}</text>
    </>
  );
}

const faceInput = isoVisual(<GroupPhoto />, '整张图像保留多人场景与原图坐标。');
const detection = isoVisual(<GroupPhoto detected />, '保留人脸框和双眼、鼻尖、嘴角五点。');
const confidence = isoVisual(<Confidence />, '只有达到检测分数门限的候选才进入下一步。');
const rejectedDetection = isoVisual(<Confidence rejected />, '低分人脸候选在检测阶段丢弃。');
const alignment = isoVisual(<Alignment />, 'M 用旋转、统一缩放和平移将检测点映射至标准五点。');
const alignedFace = isoVisual(<FaceCard color={blue} sizeLabel="160×160" points={5} />, '对齐后的人脸有统一尺寸和五官位置。');
const embedding = isoVisual(<IsoCluster color={purple} mode="sphere" label="128D · ‖e‖₂ = 1" />, '128 维单位嵌入按身份聚集，图中用低维球面示意。');
const gallery = isoVisual(<Gallery />, '已注册的人脸向量与身份标签共同存储。');
const distances = isoVisual(<IsoMatrixGrid color={purple} mode="distance" size={5} label="d(i,j)" />, '两两欧氏距离构成对称矩阵，主对角为零。');
const threshold = isoVisual(<IsoBarChart mode="distribution" label="τ" />, '阈值 τ 区分较近的同人样本和较远的异人样本。');
const accepted = isoVisual(<Identity accepted />, '最近底库样本的距离通过门限，显示对应身份。');
const unknown = isoVisual(<Identity accepted={false} />, '距离达到或超过阈值，输出 Unknown。');

export const LBP_FACE_VISUALS = {
  input: isoVisual(<FaceCard color={red} points={5} />),
  gray: isoVisual(<>
    <g transform="translate(54 38)"><FaceGlyph color={slate} /></g>
    <g transform="translate(68 5) scale(.72 .9)"><IsoBarChart color={red} values={[2, 6, 9, 5, 7, 4, 3, 1]} /></g>
  </>),
  encode: isoVisual(<>
    <IsoSheet x={66} y={18} w={84} h={54} fill={cyan} stroke={cyan} />
    {[1, 0, 1, 1, 2, 0, 0, 1, 1].map((v, i) => <circle key={i}
      cx={80 + i % 3 * 28} cy={25 + Math.floor(i / 3) * 18 - i % 3 * 3}
      r={v === 2 ? 7 : 5} stroke={slate} fill={[slate, '#fff', red][v]} />)}
  </>),
  uniform: isoVisual(<>
    {[65, 151].map((cx, j) => <g key={cx}>
      <ellipse cx={cx} cy={65} rx={31} ry={4} fill={slate} opacity=".12" />
      <circle cx={cx} cy={36} r={25} fill="none" stroke={j ? red : green} strokeWidth={2} />
      {Array.from({ length: 8 }, (_, i) => <circle key={i} r={6} stroke={slate}
        cx={cx + 25 * Math.cos(i * Math.PI / 4)} cy={36 + 25 * Math.sin(i * Math.PI / 4)}
        fill={(j ? i % 2 : i < 4) ? slate : 'white'} />)}
    </g>)}
  </>),
  blocks: isoVisual(<>
    <g transform="translate(56 38)"><FaceGlyph color={slate} /></g>
    <IsoSheet x={29} y={12} w={54} h={51} dy={0} fill={red} stroke={red} />
    <g transform="translate(70 4) scale(.72 .9)"><IsoBarChart mode="vector" values={[2, 9, 3, 8, 3, 2, 7, 1]} /></g>
  </>),
  match: isoVisual(<IsoMatrixGrid size={5} mode="distance" color={green} />),
};

function AngleDiagram({ margin = false, unit = false }: { margin?: boolean; unit?: boolean }) {
  return <>
    <ellipse cx={108} cy={70} rx={46} ry={4} fill={slate} opacity=".12" />
    <circle cx={108} cy={37} r={31} fill="#F8FAFC" stroke={slate} />
    <path d="M77 37H139M108 6V68" stroke="#CBD5E1" />
    <path d="M108 37L132 17M108 37L81 22" fill="none" stroke={red} strokeWidth={2} />
    {margin && <path d="M108 37L98 8A31 31 0 0 1 118 8Z" fill="#F59E0B" opacity=".65" />}
    {!unit && <path d="M123 37A15 15 0 0 0 119.5 27" stroke={cyan} strokeWidth={2} fill="none" />}
    <circle cx={132} cy={17} r={4} fill={green} /><circle cx={81} cy={22} r={4} fill={red} />
  </>;
}

export const ARCFACE_VISUALS = {
  feature: isoVisual(<>
    <g transform="translate(50 38)"><FaceGlyph color={red} /></g>
    <g transform="translate(64 1) scale(.75 1)"><IsoBarChart mode="vector" color={cyan} /></g>
  </>),
  unit: isoVisual(<AngleDiagram unit />),
  theta: isoVisual(<AngleDiagram />),
  margin: isoVisual(<AngleDiagram margin />),
  scale: isoVisual(<IsoBarChart values={[2, 4, 8, 12, 16]} color={red} />),
  train: isoVisual(<IsoCluster color={green} />),
};

export const RETINAFACE_VISUALS = {
  in: faceInput, det: detection, dc: confidence, skip: rejectedDetection, sim: alignment,
  warp: isoVisual(
    <>
      <IsoWarpGrid color={blue} samples label="M⁻¹ · Bilinear" />
      <g transform="translate(43 41) scale(.46)" opacity=".8"><FaceGlyph color={cyan} /></g>
      <g transform="translate(154 39) rotate(-16) scale(.46)" opacity=".8"><FaceGlyph color={blue} /></g>
    </>,
    '从左侧标准画布逆向查找右侧倾斜人脸上的采样位置，再做双线性插值。',
  ),
  out: alignedFace,
};

export const FACENET_VISUALS = {
  in: alignedFace, emb: embedding, gal: gallery, dist: distances, th: threshold, id: accepted, unk: unknown,
};

export const FACE_VISUALS = {
  ...FACENET_VISUALS, in: faceInput, det: detection, dc: confidence, skip: rejectedDetection, align: alignment,
};

export const FACE_LIVE_VISUALS = {
  load: isoVisual(<IsoCube color={purple} depth={22} label="4 networks" />, '浏览器加载两套检测器、关键点模型和描述子模型。'),
  src: isoVisual(
    <>
      <g fill="#EFF6FF" stroke={blue} strokeWidth="1.35" strokeLinejoin="round">
        <rect x="36" y="24" width="40" height="30" rx="4" />
        <path d="M41 48 L51 39 L57 44 L63 35 L71 48Z" fill={blue} fillOpacity=".18" />
        <circle cx="47" cy="32" r="2.4" fill={blue} />
        <path d="M97 19 H115 L123 27 V58 H97Z M115 19 V27 H123 M103 48 L110 40 L117 48" />
        <rect x="143" y="27" width="36" height="24" rx="4" />
        <circle cx="161" cy="39" r="7" fill="#FFF" />
        <path d="M155 51 L153 57 H169 L167 51" />
      </g>
      <g fill={slate} fontSize="9" textAnchor="middle">
        <text x="56" y="71">样例</text><text x="110" y="71">上传</text><text x="161" y="71">摄像头</text>
      </g>
    </>,
    '输入可来自内置样例、上传图片或实时摄像头。',
  ),
  det: isoVisual(<GroupPhoto detected landmarks={false} />, '所选检测器在输入帧上预测人脸框与置信度。'),
  mc: confidence, drop: rejectedDetection,
  lm: isoVisual(<FaceCard color={orange} points={68} sizeLabel="68 pts" />, '68 个关键点描绘脸廓及眉、眼、鼻与嘴。'),
  desc: isoVisual(<IsoBarChart mode="vector" color={purple} label="128D" />, '统一五官坐标后，从人脸提取 128 维描述子。'),
  mode: isoVisual(
    <>
      <IsoSheet x={45} y={29} w={49} h={32} fill={purple} stroke={purple} label="128D" grid={false} />
      <path d="M99 42 H113 L130 25 H143 M113 42 L130 58 H143 M139 21 L143 25 L139 29 M139 54 L143 58 L139 62"
        fill="none" stroke={blue} strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
      <g fontSize="10" fontWeight="700">
        <text x="150" y="28" fill={green}>注册</text><text x="150" y="61" fill={blue}>识别</text>
      </g>
    </>,
    '同一个描述子可用于注册新样本或检索现有身份。',
  ),
  reg: isoVisual(<Gallery enrolling />, '将新样本向量追加到对应身份的注册底库。'),
  match: isoVisual(<IsoCluster color={purple} mode="search" label="min d" />, '先为每个身份找到最近的注册样本，再对身份排名。'),
  th: threshold,
  ok: isoVisual(<Identity accepted label="已注册姓名" />, '最近样本通过距离门限，画面显示其已注册姓名。'),
  unk: unknown,
};
