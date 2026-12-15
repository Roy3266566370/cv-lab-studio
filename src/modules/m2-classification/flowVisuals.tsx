import {
  IsoBarChart, IsoCluster, IsoConvFrustum, IsoCube, IsoMatrixGrid, IsoSheet, IsoStack, isoVisual,
} from '../../components/workbench/isoPrimitives';

const indigo = '#4F46E5';
const cyan = '#0891B2';
const emerald = '#059669';
const violet = '#7C3AED';
const amber = '#D97706';
const slate = '#64748B';

function Note({ x, y, children, color = slate }: { x: number; y: number; children: string; color?: string }) {
  return <text x={x} y={y} fill={color} textAnchor="middle" fontFamily="var(--font-mono)" fontSize="9" fontWeight="700">{children}</text>;
}

function Arrow({ x, y }: { x: number; y: number }) {
  return <path d={`M ${x - 8} ${y} h 16 m -4 -3.8 4 3.8 -4 3.8`} stroke={indigo} strokeWidth="1.4" fill="none" strokeLinecap="round" strokeLinejoin="round" />;
}

function Landscape({ x, y, color = cyan }: { x: number; y: number; color?: string }) {
  return (
    <g transform={`translate(${x} ${y})`}>
      <IsoSheet x={0} y={0} w={83} h={42} fill={color} stroke={color} grid={false} />
      <path d="M 0 32 L 21 15 L 40 26 L 62 10 L 83 18 V 32 L 0 42 Z" fill={color} fillOpacity="0.23" stroke={color} strokeWidth="1.2" />
      <circle cx="30" cy="7" r="4.4" fill={amber} fillOpacity="0.65" />
    </g>
  );
}

const featurePoints = [[15, 21], [26, 13], [40, 28], [52, 15], [62, 30], [73, 20]];

function LocalFeatures({ training = false }: { training?: boolean }) {
  return (
    <>
      {training && <Landscape x={38} y={16} color={indigo} />}
      <Landscape x={training ? 27 : 34} y={26} />
      <g transform={`translate(${training ? 27 : 34} 26)`}>
        {featurePoints.map(([x, y], i) => (
          <circle key={x} cx={x} cy={y} r={i % 2 === 0 ? 3.6 : 2.9} fill={i % 2 === 0 ? indigo : amber} stroke="white" strokeWidth="1.15" />
        ))}
      </g>
      <Arrow x={129} y={39} />
      {[indigo, amber, cyan].map((color, row) => (
        <g key={color} transform={`translate(145 ${24 + 11 * row})`}>
          {[0, 1, 2, 3, 4, 5].map((col) => (
            <rect key={col} x={col * 7} width="6" height="7" fill={color} fillOpacity={0.2 + ((col + row * 2) % 7) * 0.11} />
          ))}
        </g>
      ))}
      <Note x={165} y={66}>{training ? 'SIFT / KAZE' : 'm 向量'}</Note>
    </>
  );
}

const wordColors = [cyan, violet, amber];

export const bovwVisuals = {
  train: isoVisual(
    <>
      <ellipse cx="109" cy="70" rx="58" ry="4" fill="#94A3B8" fillOpacity="0.16" />
      <Landscape x={85} y={17} color={indigo} />
      <Landscape x={66} y={23} color={violet} />
      <Landscape x={47} y={29} />
    </>,
    '使用来自七类场景的训练图像',
  ),
  feat: isoVisual(<LocalFeatures training />, '在训练图像上提取 SIFT 和 KAZE 局部描述子'),
  pool: isoVisual(
    <>
      {wordColors.map((color, row) => (
        <g key={color}>
          <path d={`M 67 ${24 + row * 14} Q 100 ${24 + row * 14} 124 40`} fill="none" stroke={color} strokeWidth="1.3" strokeDasharray="3 2" />
          {[0, 1, 2, 3].map((point) => <circle key={point} cx={37 + point * 8} cy={24 + row * 14} r="2.8" fill={color} fillOpacity={0.48 + point * 0.16} />)}
        </g>
      ))}
      <IsoSheet x={128} y={19} w={48} h={46} fill={indigo} stroke={indigo} grid={false} />
      {[0, 1, 2, 3].flatMap((row) => [0, 1, 2, 3].map((col) => (
        <circle key={`${row}-${col}`} cx={134 + col * 11} cy={25 + row * 10 - col * 2} r="2.5" fill={wordColors[(row + col) % 3]} />
      )))}
      <Note x={152} y={74}>≤20,000</Note>
    </>,
    '把不同训练图像的描述子汇入同一个特征池',
  ),
  km: isoVisual(<IsoCluster mode="clusters" label="K" />, 'K 个聚类中心组成视觉词典'),
  img: isoVisual(
    <>
      <ellipse cx="108" cy="69" rx="46" ry="4" fill="#94A3B8" fillOpacity="0.16" />
      <Landscape x={66} y={22} />
    </>,
    '对一张测试图像进行编码',
  ),
  feat2: isoVisual(<LocalFeatures />, '测试图像用同样的方式生成局部描述子'),
  assign: isoVisual(
    <>
      <IsoSheet x={45} y={21} w={127} h={44} fill={cyan} stroke={cyan} grid={false} />
      {wordColors.map((color, index) => {
        const x = 88 + index * 30;
        const y = [45, 25, 50][index];
        return (
          <g key={color} stroke={color}>
            <circle cx={x} cy={y} r="10" fill={color} fillOpacity="0.14" strokeDasharray="3 2" />
            <path d={`M ${x - 4} ${y} h 8 m -4 -4 v 8`} strokeWidth="1.7" />
          </g>
        );
      })}
      <path d="M 106 36 L 118 25 M 113 26 L 118 25 L 118 30" stroke={violet} strokeWidth="1.5" fill="none" />
      <circle cx="106" cy="36" r="4.2" fill={violet} stroke="white" strokeWidth="1.3" />
      <Note x={108} y={75}>argmin ‖x−cₖ‖₂</Note>
    </>,
    '每个描述子只分给距离最小的中心',
  ),
  hist: isoVisual(<IsoBarChart values={[0.4, 0.16, 0.71, 0.28, 0.54, 0.2, 0.34, 0.47]} label="K · L1" color={cyan} />, '统计词频，并使直方图各项之和为 1'),
  fuse: isoVisual(
    <>
      <IsoSheet x={29} y={31} w={158} h={24} fill={indigo} stroke={indigo} grid={false} />
      {Array.from({ length: 12 }, (_, index) => (
        <path key={index} d={`M ${34 + index * 12} ${35 - index * .76} l 10 -.63 v 14 l -10 .63 Z`} fill={index < 6 ? cyan : violet} fillOpacity={0.23 + ((index * 7) % 5) * 0.13} />
      ))}
      <path d="M 107 25 V 50" stroke="white" strokeWidth="1.6" />
      <Note x={69} y={67} color={cyan}>SIFT 50</Note>
      <Note x={149} y={67} color={violet}>KAZE 50</Note>
    </>,
    '拼接两组 50 维词频，再做训练集标准化',
  ),
  svm: isoVisual(<IsoCluster mode="margin" label="w·x+b=0" />, '用线性超平面的有符号分数做一对多分类'),
  out: isoVisual(
    <>
      <IsoSheet x={31} y={22} w={109} h={45} fill={emerald} stroke={emerald} grid={false} />
      {[0.48, 0.31, 0.58, 0.28, 0.91, 0.41, 0.19].map((score, index) => {
        const bottom = 60 - index * 1.3;
        return <rect key={index} x={39 + 14 * index} y={bottom - 35 * score} width="9.3" height={35 * score} fill={index === 4 ? emerald : slate} fillOpacity={index === 4 ? .83 : .4} />;
      })}
      <path d="M 153 41 L 161 48 L 176 32" stroke={emerald} fill="none" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" />
      <Note x={165} y={61} color={emerald}>Top-1</Note>
    </>,
    '在 7 个场景类别中选择最高分',
  ),
};

function DigitSheet({ normalized = false }: { normalized?: boolean }) {
  return (
    <>
      <ellipse cx="106" cy="72" rx="38" ry="4" fill="#94A3B8" fillOpacity="0.16" />
      <IsoSheet x={70} y={19} w={73} h={51} fill={cyan} stroke={cyan} grid={false} />
      <path
        d="M 82 18 V 68 M 94 16 V 66 M 107 14 V 65 M 119 12 V 63 M 131 10 V 61 M 70 27 L 143 17 M 70 36 L 143 26 M 70 44 L 143 34 M 70 53 L 143 43 M 70 61 L 143 51"
        stroke={cyan} strokeOpacity=".29" strokeWidth=".7"
      />
      {normalized && <path d="M 82 26 L 132 19 V 52 L 82 59 Z" fill="none" stroke={indigo} strokeWidth="1.1" strokeDasharray="3 2" />}
      <path
        d={normalized ? 'M 92 30 L 121 26 L 104 53' : 'M 80 26 Q 87 24 116 21 Q 109 28 96 54'}
        fill="none" stroke={indigo} strokeWidth="4.8" strokeLinecap="round" strokeLinejoin="round"
      />
      <Note x={172} y={45} color={cyan}>{normalized ? '28×28×1' : 'MNIST'}</Note>
    </>
  );
}

const digitProbabilities = [.025, .014, .038, .016, .02, .017, .015, .8, .036, .019];

function DigitScores({ prediction = false }: { prediction?: boolean }) {
  return (
    <>
      <path d="M 34 16 V 59 H 177" stroke="#CBD5E1" strokeWidth="1" fill="none" />
      {digitProbabilities.map((score, digit) => {
        const height = 2 + 45 * score;
        const x = 41 + digit * 13;
        return (
          <g key={digit}>
            <rect x={x} y={58 - height} width="8.5" height={height} rx="1.5" fill={digit === 7 ? emerald : indigo} fillOpacity={digit === 7 ? 0.86 : 0.42} />
            <Note x={x + 4.5} y={71} color={digit === 7 ? emerald : slate}>{String(digit)}</Note>
          </g>
        );
      })}
      <Note x={prediction ? 186 : 157} y={25} color={emerald}>{prediction ? 'ŷ = 7' : 'p(7)'}</Note>
    </>
  );
}

function DenseLayers({ final = false }: { final?: boolean }) {
  const counts = final ? [4, 5, 3] : [4, 6, 5];
  const labels = final ? ['120', '84', '10'] : ['400', '120', '84'];
  const layers = counts.map((count, i) => Array.from({ length: count }, (_, p) => ({
    x: 56 + i * 52,
    y: 38 + (p - (count - 1) / 2) * 9,
  })));
  return (
    <>
      {layers.slice(0, 2).flatMap((layer, i) => layer.flatMap((from, p) => layers[i + 1].map((to, q) => (
        <line key={`${i}-${p}-${q}`} x1={from.x} x2={to.x} y1={from.y} y2={to.y} stroke={i === 1 ? violet : cyan} strokeOpacity=".24" strokeWidth=".85" />
      ))))}
      {layers.map((layer, index) => (
        <g key={labels[index]}>
          {layer.map((node) => <circle key={node.y} cx={node.x} cy={node.y} r="3.5" fill={index === 2 ? violet : cyan} stroke="white" />)}
          <Note x={layer[0].x} y={75}>{labels[index]}</Note>
        </g>
      ))}
    </>
  );
}

export const lenetVisuals = {
  draw: isoVisual(<DigitSheet />, '从画板或 MNIST 读取手写笔迹'),
  prep: isoVisual(<DigitSheet normalized />, '缩放并居中到 28×28 单通道输入'),
  c1: isoVisual(
    <>
      <g transform="translate(5 11) scale(.59 .76)"><IsoConvFrustum color={cyan} label="5×5 → 1" /></g>
      <g transform="translate(88 0) scale(.69 .91)"><IsoCube color={indigo} depth={16} height={33} /></g>
      <Note x={163} y={74} color={indigo}>6×28×28</Note>
    </>,
    '使用 5×5 核和两格零填充，输出 6 个 28×28 通道',
  ),
  p1: isoVisual(<IsoCube color={cyan} label="6×14×14" depth={16} height={27} />, '每个通道独立平均池化，宽高减半'),
  c2: isoVisual(<IsoCube color={violet} label="16×10×10" depth={30} height={23} />, '跨 6 个输入通道累加，得到 16 张 10×10 激活图'),
  p2: isoVisual(<IsoCube color={violet} label="16×5×5" depth={30} height={15} />, '第二次池化将空间大小减至 5×5'),
  w: isoVisual(
    <>
      <ellipse cx="106" cy="66" rx="50" ry="5" fill="#94A3B8" fillOpacity="0.16" />
      {[29, 39, 23, 45, 35].map((height, index) => {
        const x = 66 + index * 15;
        const y = 57 - height;
        return (
          <g key={index} fill={violet} stroke={violet} strokeWidth="1.1" strokeLinejoin="round">
            <path d={`M ${x} ${y} l 5 -5 h 9 l -5 5 Z`} fillOpacity=".3" />
            <path d={`M ${x + 9} ${y} l 5 -5 v ${height} l -5 5 Z`} fillOpacity=".42" />
            <rect x={x} y={y} width="9" height={height} fillOpacity=".18" />
          </g>
        );
      })}
      <Note x={108} y={77} color={violet}>Wₗ, bₗ</Note>
    </>,
    '用训练好的卷积核、连接权重与偏置执行推理',
  ),
  flat: isoVisual(
    <>
      <g transform="translate(-24 6) scale(.73 .78)"><IsoCube color={violet} depth={24} height={17} /></g>
      <Arrow x={100} y={39} />
      {[.33, .5, .8, .63, .23, .44, .85, .54, .33, .65, .90].map((opacity, index) => (
        <rect key={index} x={116 + index * 6.6} y="33" width="5.7" height="13" fill={index < 6 ? cyan : violet} fillOpacity={opacity} />
      ))}
      <Note x={151} y={62} color={violet}>400D</Note>
    </>,
    '按 HWC 顺序展平 5×5×16 个值',
  ),
  fc: isoVisual(<DenseLayers />, '连接 400 维输入到 120、84 个神经元'),
  fc3: isoVisual(<DenseLayers final />, '将 84 维隐藏向量映射成 10 类 logits'),
  sm: isoVisual(<DigitScores />, '把 10 类分数转换成总和为 1 的概率'),
  out: isoVisual(<DigitScores prediction />, '输出概率最高的数字'),
};

function ResidualBlock({ stage }: { stage: number }) {
  const centers = [28, 67, 111, 155, 190];
  return (
    <>
      <ellipse cx="108" cy="65" rx="80" ry="4" fill="#94A3B8" fillOpacity="0.16" />
      <path d="M 28 42 C 47 3 138 3 155 29 M 149 25 L 155 30 L 155 23" stroke={cyan} strokeWidth="1.7" fill="none" strokeLinecap="round" strokeLinejoin="round" />
      <Note x={95} y={15} color={cyan}>x</Note>
      <path d="M 28 42 H 190 M 118 39 L 123 42 L 118 45 M 170 39 L 175 42 L 170 45" stroke={indigo} strokeOpacity=".75" strokeWidth="1.4" fill="none" />
      <circle cx="28" cy="42" r="4.2" fill={stage === 0 ? amber : cyan} stroke="white" strokeWidth="1.3" />
      {[1, 2].map((index) => {
        const x = centers[index] - 11;
        const color = stage === index ? amber : indigo;
        return (
          <g key={index} stroke={color} fill={color} strokeWidth="1.2" strokeLinejoin="round">
            <path d={`M ${x} 33 l 8 -6 h 21 l -8 6 Z`} fillOpacity=".22" />
            <path d={`M ${x + 21} 33 l 8 -6 v 27 l -8 6 Z`} fillOpacity=".32" />
            <rect x={x} y="33" width="21" height="27" fillOpacity=".16" />
          </g>
        );
      })}
      <circle cx="155" cy="42" r="10" fill="white" stroke={stage === 3 ? amber : indigo} strokeWidth={stage === 3 ? 2.1 : 1.45} />
      <path d="M 150 42 H 160 M 155 37 V 47" stroke={stage === 3 ? amber : indigo} strokeWidth="1.5" />
      <circle cx="190" cy="42" r="4.2" fill={stage === 4 ? amber : emerald} stroke="white" strokeWidth="1.3" />
      <Note x={67} y={74}>3×3</Note>
      <Note x={111} y={74}>3×3</Note>
      <Note x={155} y={68}>F(x)+x</Note>
      <Note x={191} y={57} color={stage === 4 ? amber : emerald}>ReLU</Note>
    </>
  );
}

function TopFive({ sorted = false }: { sorted?: boolean }) {
  const probabilities = sorted ? [.58, .21, .11, .065, .035] : [.11, .58, .065, .21, .035];
  return (
    <>
      {probabilities.map((probability, index) => {
        const y = 13 + index * 11;
        const highest = probability === .58;
        const color = highest ? emerald : cyan;
        return (
          <g key={probability}>
            <rect x="60" y={y} width="98" height="7.6" rx="3.8" fill={slate} fillOpacity=".12" />
            <rect x="60" y={y} width={98 * probability / .58} height="7.6" rx="3.8" fill={color} fillOpacity={highest ? .82 : .55} />
            <Note x={49} y={y + 7}>{sorted ? String(index + 1) : `c${index + 1}`}</Note>
          </g>
        );
      })}
      <Note x={183} y={38} color={emerald}>{sorted ? 'Top-5' : 'p(c)'}</Note>
    </>
  );
}

export const resnetVisuals = {
  in: isoVisual(<IsoCube color={cyan} label="3×32×32" depth={10} height={35} />, 'CIFAR-100 彩色输入张量'),
  stem: isoVisual(<IsoCube color={indigo} label="64×32×32" depth={32} height={35} />, '3×3 Stem 保持空间大小并扩展到 64 通道'),
  x: isoVisual(<ResidualBlock stage={0} />, '同一输入送入两层卷积和恒等捷径'),
  f1: isoVisual(<ResidualBlock stage={1} />, '主路第一层 3×3 卷积后接 BN 与 ReLU'),
  f2: isoVisual(<ResidualBlock stage={2} />, '主路第二层 3×3 卷积后接 BN'),
  add: isoVisual(<ResidualBlock stage={3} />, '将主路残差与捷径输入逐元素相加'),
  relu: isoVisual(<ResidualBlock stage={4} />, '对相加后的残差块输出执行 ReLU'),
  stack: isoVisual(
    <>
      {[
        { x: 28, channels: '64', depth: 12, height: 35, color: cyan },
        { x: 76, channels: '128', depth: 20, height: 28, color: indigo },
        { x: 124, channels: '256', depth: 28, height: 21, color: violet },
        { x: 172, channels: '512', depth: 36, height: 14, color: emerald },
      ].map(({ x, channels, depth, height, color }) => (
        <g key={channels}>
          <g transform={`translate(${x - 42} 11) scale(.39 .8)`}><IsoCube color={color} depth={depth} height={height} /></g>
          <Note x={x} y={76} color={color}>{channels}</Note>
        </g>
      ))}
      <path d="M 42 61 H 61 M 90 61 H 109 M 138 61 H 157" stroke={slate} strokeOpacity=".6" strokeWidth="1.15" strokeDasharray="2.5 2" />
    </>,
    '四阶段逐步缩小空间大小并增厚通道',
  ),
  gap: isoVisual(
    <>
      {[3, 2, 1, 0].map((layer) => (
        <IsoSheet key={layer} x={32 + layer * 13} y={25 - layer * 2} w={42} h={38} fill={indigo} stroke={indigo} grid={layer === 0} />
      ))}
      <Arrow x={128} y={38} />
      {[0, 1, 2, 3, 4].map((point) => <circle key={point} cx={147 + point * 9} cy="39" r="3.3" fill={emerald} fillOpacity={.53 + point * .1} />)}
      <Note x={166} y={58} color={emerald}>512D</Note>
    </>,
    '每个空间特征平面平均为单一数值',
  ),
  train: isoVisual(
    <>
      <rect x="32" y="11" width="148" height="51" rx="5" fill="#F8FAFF" stroke="#CBD5E1" />
      <path d="M 76 14 V 60 M 121 14 V 60 M 150 14 V 60" stroke="#CBD5E1" strokeDasharray="3 2" />
      <path d="M 35 17 C 52 30 60 37 75 38 Q 84 43 93 47 Q 101 43 111 47 L 120 47 Q 127 52 140 52 L 150 52 Q 155 55 177 55" stroke={indigo} strokeWidth="1.7" fill="none" />
      <path d="M 35 56 Q 48 44 61 40 Q 66 39 75 37 Q 81 30 92 35 Q 98 27 111 29 L 120 28 Q 125 23 140 24 L 150 24 Q 158 20 177 20" stroke={emerald} strokeWidth="1.7" fill="none" />
      <Note x={51} y={75} color={indigo}>Loss</Note>
      <Note x={109} y={75} color={emerald}>Acc</Note>
      <Note x={170} y={75}>终点</Note>
    </>,
    '回放离线训练，观察损失下降和准确率上升',
  ),
  sm: isoVisual(<TopFive />, '将 100 个类别的 logits 转为概率'),
  out: isoVisual(<TopFive sorted />, '按概率排序输出前五个类别'),
};

export const alexnetVisuals = {
  stem: isoVisual(<IsoConvFrustum color={indigo} label="11×11 · S4" />, '大核按步长四采样输入'),
  pool: isoVisual(<IsoStack layers={5} pyramid color={cyan} label="MaxPool" />, '五层卷积之间插入最大池化'),
  relu: isoVisual(<>
    <IsoSheet x={46} y={19} w={124} h={49} stroke={indigo} fill={indigo} />
    <path d="M108 11V68 M45 51L174 40" stroke={slate} />
    <path d="M50 50L108 45L158 13" stroke={emerald} fill="none" strokeWidth="3" />
    <Note x={143} y={60} color={emerald}>ReLU</Note>
  </>, '左侧置零，右侧保持线性'),
  grad: isoVisual(<IsoBarChart values={[1, 0.25, 0.0625, 0.015625]} color={amber} label="σ′" />, '零点处逐层乘以四分之一'),
  drop: isoVisual(<>
    <IsoSheet x={48} y={21} w={120} h={46} fill={indigo} stroke={indigo} grid={false} />
    {Array.from({ length: 18 }, (_, i) => {
      const off = [0, 3, 5, 7, 8, 12, 16].includes(i);
      return <g key={i} transform={`translate(${58 + i % 6 * 20} ${29 + Math.floor(i / 6) * 15 - i % 6 * 2})`}>
        <circle r="5" fill={off ? 'white' : indigo} />
        {off && <path d="M-3 -3L3 3M-3 3L3 -3" stroke="#E11D48" strokeWidth="1.6" />}
      </g>;
    })}
  </>, '掩码将部分激活置零'),
  fc: isoVisual(<IsoCube color={amber} depth={42} label="FC6" />, '将全部空间位置连接到隐藏层'),
};

export const vggVisuals = {
  kernel: isoVisual(<IsoMatrixGrid size={3} mode="kernel" label="3×3" />, '中心像素的邻域'),
  field: isoVisual(<IsoStack layers={4} pyramid color={indigo} label="RF" />, '逐层回推，覆盖范围扩张'),
  single: isoVisual(<IsoMatrixGrid size={7} color={amber} label="7×7" />, '大核一次覆盖相同范围'),
  stack: isoVisual(<IsoStack layers={3} color={emerald} label="3 × ReLU" />, '每一层后都能加入非线性'),
  blocks: isoVisual(<IsoStack layers={5} color={cyan} pyramid label="B1 → B5" />, '每块末尾的池化将宽高减半'),
  head: isoVisual(<IsoConvFrustum color={amber} label="FC × 3" />, '展平后接三个全连接层'),
};

function FourPaths({ concat = false }: { concat?: boolean }) {
  return <>
    {[cyan, indigo, emerald, amber].map((color, i) => {
      const x = concat ? 64 + i * 14 : 20 + i * 47;
      return <g key={color}>
        <IsoSheet x={x} y={concat ? 38 - i * 6 : 24} w={concat ? 52 : 35} h={31} fill={color} stroke={color} />
        {!concat && <Note x={x + 18} y={69} color={color}>{['1×1', '3×3', '5×5', 'Pool'][i]}</Note>}
      </g>;
    })}
    {concat && <Note x={113} y={77}>Concat</Note>}
  </>;
}

export const googlenetVisuals = {
  split: isoVisual(<FourPaths />, '同一输入分送四路'),
  concat: isoVisual(<FourPaths concat />, '保留空间位置，拼接不同通道'),
  naive: isoVisual(<IsoCube depth={44} color={amber} label="C in" />, '大核直接读取全部通道'),
  reduce: isoVisual(<IsoConvFrustum color={emerald} label="1×1" />, '逐像素混合并压缩通道'),
  gap: isoVisual(<IsoMatrixGrid size={7} color={cyan} label="Mean" />, '每张特征图取一个均值'),
  classifier: isoVisual(<IsoCube depth={12} color={indigo} label="FC" />, '一个线性层给出类别得分'),
};
