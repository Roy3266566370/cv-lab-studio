import { useState } from 'react';
import { Link } from 'react-router-dom';
import { IsoSheet } from '../../components/workbench/isoPrimitives';
import { compareSkipFusion, computeUNetProfile, evaluateSegmentationLosses, type UNetPaddingMode } from '../../core/algorithms/unet';
import { chapterPath } from '../../core/registry';
import { UNET_FLOWCHART as chart } from './flowcharts';
import {
  action, amber, Bars, cyan, fmt, green, indigo, makeSteps, panel, percent, purple, red,
  SegmentationLesson, Slider, Stats, violet,
} from './SegmentationLesson';

export const UNET_STEPS = makeSteps(chart, [
  ['u-topology', 'encode', '点击任一级，跟踪两次卷积后的张量和同级裁剪量。',
    'S_{out}=S_{in}-4+4p, \\newline p_{Same}=1, p_{Valid}=0, \\newline m=(S_{enc}-2S_{deep})/2'],
  ['concat-vs-add', 'concat', '改变两路输入通道数，比较融合后的维度与权重数量。',
    'F_{dec}^{(l)} = Conv_{3×3}(Concat( \\newline Up_{2×}(F_{dec}^{(l+1)}), \\newline Crop(F_{enc}^{(l)})))'],
  ['dice-vs-bce', 'mask', '试试全猜背景，观察像素准确率和前景重叠如何分离。',
    'Dice(P,G)=2|P ∩ G|/(|P|+|G|), \\newline L_{Dice}=1-Dice(P,G), \\newline L_{BCE}=-(1/N)Σ_i [y_i log(p_i) \\newline +(1-y_i)log(1-p_i)]'],
  ['seg-compare', 'up', '比较恢复分辨率的三条路径，选择适合当前场景的结构。',
    'FCN: S_1+S_2, \\newline U-Net: Concat(F_1,F_2), \\newline DeepLab: k_{eff}=1+2r'],
]);

type Profile = ReturnType<typeof computeUNetProfile>;
const square = (size: number) => size + '×' + size;
const levelName = { encoder: '编码器', decoder: '解码器', bottleneck: '瓶颈层' };

function Topology({ profile, active, select }: { profile: Profile; active: number; select: (index: number) => void }) {
  const selected = profile.stages[active];
  return <svg viewBox="0 0 620 372" className="w-full" aria-label="U-Net 编码器、瓶颈与解码器">
    <defs>
      <marker id="unet-arrow" orient="auto" markerWidth="6" markerHeight="6" refX="5" refY="3">
        <path d="M0 0L6 3L0 6Z" fill="#94A3B8" />
      </marker>
    </defs>
    <g textAnchor="middle" fill="#475569" fontSize="13" fontWeight="600">
      <text x="89" y="18">编码 · MaxPool</text>
      <text x="310" y="18" fill={violet}>跳跃连接 · 单侧裁剪</text>
      <text x="531" y="18">解码 · Up Conv</text>
    </g>
    {profile.encoder.map((encoder, i) => {
      const x = 90 + i * 28;
      const y = 56 + i * 75;
      const sameLevel = selected.level === encoder.level;
      const margin = profile.decoder[3 - i].cropMargin;
      return <g key={encoder.id}>
        <path d={'M' + (x + 72) + ' ' + y + ' H' + (620 - x - 76)} fill="none"
          stroke={sameLevel ? violet : '#94A3B8'} strokeDasharray="5 4" strokeWidth="1.8" markerEnd="url(#unet-arrow)" />
        <rect x="272" y={y - 12} width="76" height="24" rx="12" fill={sameLevel ? '#EDE9FE' : '#F8FAFC'} />
        <text x="310" y={y + 5} fill={sameLevel ? violet : '#475569'} textAnchor="middle" fontSize="14">{margin} px</text>
        {i < 3 && <g stroke="#94A3B8" fill="none" strokeWidth="2" markerEnd="url(#unet-arrow)">
          <path d={'M' + x + ' ' + (y + 26) + ' l28 20'} />
          <path d={'M' + (620 - x - 28) + ' ' + (y + 49) + ' l28 -20'} />
        </g>}
      </g>;
    })}
    <g fill="none" stroke="#94A3B8" strokeWidth="2" markerEnd="url(#unet-arrow)">
      <path d="M174 307 Q174 340 232 340" /><path d="M384 340 Q446 340 446 310" />
    </g>
    {profile.stages.map((s, i) => {
      const x = s.level === 5 ? 310 : i < 4 ? 90 + i * 28 : 530 - (s.level - 1) * 28;
      const y = s.level === 5 ? 340 : 56 + (s.level - 1) * 75;
      const color = i < 4 ? '#0E7490' : i === 4 ? indigo : violet;
      const on = i === active;
      return <g key={s.id} transform={'translate(' + x + ' ' + y + ')'} className="cursor-pointer"
        role="button" tabIndex={0} aria-label={levelName[s.branch] + ' ' + s.id} aria-pressed={on}
        onClick={() => select(i)} onKeyDown={e => {
          if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); select(i); }
        }}>
        <rect x="-71" y="-24" width="142" height="50" rx="9" stroke={color} strokeWidth={on ? 2 : 1}
          fill={on ? color : i < 4 ? '#ECFEFF' : '#F5F3FF'} />
        <g fill={on ? 'white' : color} textAnchor="middle">
          <text y="-5" fontSize="14" fontWeight="bold" className="max-sm:text-[19px]">{s.id} · {s.outC} 通道</text>
          <text y="16" className="mono max-sm:text-[20px]" fontSize="16">{square(s.outSize)}</text>
        </g>
      </g>;
    })}
  </svg>;
}

function FusionDiagram({ channels, add }: { channels: number; add: boolean }) {
  return <svg viewBox="0 0 260 112" className="w-full" role="img" aria-label={add ? '投影后相加' : '沿通道拼接'}>
    {[cyan, violet].map((color, i) => <g key={color}>
      <IsoSheet x={8} y={14 + i * 54} w={54} h={35} fill={color} stroke={color} label={String(channels)} />
      <path d={'M64 ' + (25 + i * 54) + 'H89L110 52H165'} stroke={color} fill="none" strokeWidth="2" />
    </g>)}
    <circle cx="116" cy="52" r="15" fill="white" stroke={indigo} />
    <text x="116" y="58" fontSize="19" fill={indigo} textAnchor="middle">{add ? '+' : '∥'}</text>
    <text x="94" y="104" fontSize="11" fill="#475569" textAnchor="middle">{add ? '各投影到 2 通道' : '保留双路特征'}</text>
    {(add ? [indigo] : [cyan, cyan, violet, violet]).map((color, i) =>
      <IsoSheet key={i} x={164 + 9 * i} y={34 + 3 * i} w={55} h={44} fill={color} stroke={color} fillOpacity={0.4} />)}
    <text x="203" y="104" fill={indigo} fontWeight="bold" textAnchor="middle">{add ? 2 : 2 * channels} 通道</text>
  </svg>;
}

// 按到中心的距离排列示意格。面积按 25 像素一格取整，指标始终使用原始计数。
const cells = Array.from({ length: 400 }, (_, i) => ({ x: i % 20, y: Math.floor(i / 20) }))
  .sort((a, b) => Math.hypot(a.x - 9.5, a.y - 9.5) - Math.hypot(b.x - 9.5, b.y - 9.5));

function Mask({ m }: { m: ReturnType<typeof evaluateSegmentationLosses> }) {
  const hits = Math.round(m.tp / 25);
  const fg = Math.round(m.foreground / 25);
  const extra = Math.round(m.fp / 25);
  return <div className={panel}>
    <h3 className="mb-2 font-bold">真值与预测重叠 · 20×20</h3>
    <svg viewBox="0 0 200 200" className="mx-auto max-h-60 w-full" role="img" aria-label="前景重叠示意图">
      {cells.map(({ x, y }, i) => <rect key={i} x={10 * x} y={10 * y} width="9" height="9" rx="1.4"
        fill={i < hits ? green : i < fg ? amber : i < fg + extra ? red : '#E2E8F0'} />)}
    </svg>
    <div className="mt-2 grid grid-cols-2 gap-1">
      {[['命中 TP', green, m.tp], ['漏检 FN', amber, m.fn], ['误报 FP', red, m.fp], ['背景 TN', '#CBD5E1', m.tn]].map(([name, color, n]) =>
        <span key={name}><i className="mr-1 inline-block size-2.5 rounded-sm" style={{ background: String(color) }} />{name} {n}</span>)}
    </div>
    <p className="mt-1 text-slate-500">每格约 25 像素，按面积取整。</p>
  </div>;
}

const models = [
  ['FCN-8s', '转置卷积逐级上采样类别得分', '浅层与深层得分逐元素相加', '通用场景的像素分类基线'],
  ['U-Net', '对称四级上采样，必要时中心裁剪', '同级特征沿通道拼接，再卷积融合', '医学图像、小样本与细小边界'],
  ['DeepLab v3+', '空洞卷积保留分辨率，解码器逐级恢复边界', 'ASPP 整合多尺度上下文，拼接低层细节', '尺度差异大的自然场景'],
];

const widths = [64, 128, 256, 512];
const defaults = { mode: 'same' as UNetPaddingMode, active: 0, width: 1, fg: 12, recall: 75, fp: 3 };

export default function UNetLab() {
  const [step, select] = useState(0);
  const [params, set] = useState(defaults);
  const update = (patch: Partial<typeof defaults>) => set(old => ({ ...old, ...patch }));
  const { mode, active, width, fg, recall, fp } = params;
  const profile = computeUNetProfile(mode);
  const stage = profile.stages[active];
  const pair = profile.decoder.find(s => s.level === stage.level);
  const size = profile.decoder[3 - width].inSize * 2;
  const { channels, add, concat, dimensionRatio } = compareSkipFusion(size, widths[width], 2);
  const m = evaluateSegmentationLosses(fg / 100, recall / 100, fp / 100);
  const io = profile.inputSize + ' → ' + profile.outputSize;
  const metrics = {
    input: square(profile.inputSize), encode: mode === 'same' ? 'Same · 4 级' : 'Valid · 4 级',
    bridge: square(profile.bottleneck.outSize) + ' × 1024', up: io,
    concat: concat.channels + ' 通道', mask: 'Dice ' + m.dice.toFixed(3),
  };
  const controls = [
    <>
      <div className="flex flex-wrap gap-2">{(['same', 'valid'] as const).map(v =>
        <button key={v} className={action} aria-pressed={mode === v} onClick={() => update({ mode: v })}>
          {v === 'same' ? 'Same 填充 (256→256)' : '原论文 Valid 裁剪 (572→388)'}</button>)}</div>
      <div className={panel}>
        <h3 className="mb-2 font-bold text-violet-800">{levelName[stage.branch]} {stage.id} · {fmt(stage.params)} 个参数</h3>
        <Stats items={[[ '输入', square(stage.inSize) + ' × ' + stage.inC ], ['输出', square(stage.outSize) + ' × ' + stage.outC]]} />
        <p className="mt-2">{pair ? '同级旁路每边裁掉 ' + pair.cropMargin + ' px，保留 ' + square(pair.inSize * 2) +
          '，拼接后为 ' + 2 * pair.skipC + ' 通道。' : '底部保留最丰富的语义特征，不再向下池化。'}</p>
      </div>
      <p>单通道输入，所有卷积含偏置。总量含末端 1×1 二分类头的 {profile.headParams} 个参数。</p>
    </>,
    <>
      <Slider label="每路特征通道 C" min={0} max={3} value={width} display={String(channels)} change={width => update({ width })} />
      <Stats items={[[ '对齐尺寸', square(size) ], ['类别数', 2], ['融合维度比', dimensionRatio + '×']]} />
      <p>两路都输入 C 通道。Add 统计两次 1×1 投影，相加本身没有参数。Concat 统计拼接后的 3×3 卷积，输出 C 通道。两者均不计偏置。</p>
    </>,
    <>
      <button className={action} onClick={() => update({ fg: 2, recall: 0, fp: 0 })}>极端小病灶 (2%) · 全猜背景</button>
      <Slider label="真实前景占比" min={1} max={50} value={fg} display={fg + '%'} change={fg => update({ fg })} />
      <Slider label="前景召回率" min={0} max={100} value={recall} display={recall + '%'} change={recall => update({ recall })} />
      <Slider label="背景误报率" min={0} max={30} value={fp} display={fp + '%'} change={fp => update({ fp })} />
      <p>共 10,000 像素。用预测类别概率 0.9、另一类概率 0.1 估算 BCE，Dice 和 IoU 按离散掩码计算。</p>
    </>,
    <>
      <p>回到 FCN 核对得分图的相加过程，或前往 DeepLab 试验不同采样间距。</p>
      <div className="flex flex-wrap gap-2">
        <Link className={action} to={chapterPath('ch4-segmentation', 'deconv-fcn')}>查看 FCN</Link>
        <Link className={action} to={chapterPath('ch4-segmentation', 'deeplab-aspp')}>进入 DeepLab →</Link>
      </div>
    </>,
  ];
  const live = [
    { label: '当前层 · ' + stage.id, expression: stage.branch === 'decoder' ? '先上采样到 ' + stage.inSize * 2 : '输入边长 ' + stage.inSize,
      result: '两次卷积后边长 ' + stage.outSize + '，通道数 ' + stage.outC },
    { label: '融合后的元素总数', expression: size + '² × 2 与 ' + size + '² × ' + concat.channels,
      result: fmt(add.elements) + ' 与 ' + fmt(concat.elements) },
    { label: '前景重叠', expression: 'Dice ≈ ' + 2 * m.tp + ' / ' + (2 * m.tp + m.fp + m.fn),
      result: 'Dice = ' + m.dice.toFixed(3) + '，Dice Loss = ' + m.diceLoss.toFixed(2) },
    { label: '本次 U-Net 设置', expression: io + ' · ' + mode, result: '前景保留率 ' + recall + '%，IoU ' + percent(m.iou) },
  ];
  const layerCode = stage.branch === 'encoder' ? undefined :
    chart.nodes.find(node => node.id === (stage.branch === 'decoder' ? 'up' : 'bridge'))!.code.python;
  return <SegmentationLesson title="U-Net 对称编解码与通道拼接" chart={chart} steps={UNET_STEPS} step={step}
    select={select} reset={() => set(defaults)} metrics={metrics} controls={controls[step]} live={live[step]}
    code={step === 0 ? layerCode : undefined}>
    {step === 0 && <>
      <Stats items={[[ '边长变化', io ], ['编码器', fmt(profile.encoderParams)], ['瓶颈', fmt(profile.bottleneckParams)],
        ['解码器', fmt(profile.decoderParams)], ['总参数', fmt(profile.totalParams)]]} />
      <div className={panel}><Topology profile={profile} active={active} select={active => update({ active })} /></div>
    </>}
    {step === 1 && <>
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        {[add, concat].map((branch, i) => <div key={i} className={panel}>
          <h3 className="font-bold">{i ? 'U-Net · Concat 通道拼接' : 'FCN · Add 逐元素相加'}</h3>
          <FusionDiagram channels={channels} add={!i} />
          <Stats items={[[ '特征维度保留', percent(branch.retainedRatio) ], ['权重数', fmt(branch.params)]]} />
        </div>)}
      </div>
      <div className="grid grid-cols-2 gap-3">
        <div className={panel}><h3 className="font-bold">融合通道数</h3>
          <Bars items={[[ 'Add', add.channels, indigo ], ['Concat', concat.channels, violet]]} /></div>
        <div className={panel}><h3 className="font-bold">融合权重数</h3>
          <Bars items={[[ 'Add', add.params, cyan ], ['Concat', concat.params, purple]]} /></div>
      </div>
    </>}
    {step === 2 && <>
      <Stats items={[[ 'Pixel Acc', percent(m.pixelAcc) ], ['BCE', m.bceLoss.toFixed(3)],
        ['IoU', percent(m.iou)], ['Dice', m.dice.toFixed(3)], ['Dice Loss', m.diceLoss.toFixed(2)]]} />
      <div className="grid gap-3 sm:grid-cols-[1fr_1.15fr]">
        <Mask m={m} />
        <div className={panel}>
          <h3 className="font-bold">准确率、前景重叠与损失</h3>
          <Bars height={228} items={[[ 'Acc', m.pixelAcc, indigo ], ['BCE', +m.bceLoss.toFixed(3), amber],
            ['IoU', +m.iou.toFixed(3), green], ['Dice L.', +m.diceLoss.toFixed(3), red]]} max={Math.max(1, m.bceLoss)} />
          <p>Acc、IoU 越高越好，损失越低越好。BCE 可以超过 1。</p>
        </div>
      </div>
      <p className="rounded-lg bg-amber-50 p-3 text-amber-900">{!recall && !fp
        ? '全部预测为背景，仍有 ' + percent(m.pixelAcc) + ' 的像素正确，但 ' + m.fn + ' 个前景像素全部漏检。'
        : 'Dice 只看前景重叠，不计真阴性。固定召回率与误报率，缩小前景占比，观察误报对小目标的影响。'}</p>
    </>}
    {step === 3 && <div className="space-y-3">
      {models.map(([name, up, skip, use], i) => <article className={panel} key={name}>
        <h3 className="mb-2 text-sm font-bold" style={{ color: [indigo, violet, green][i] }}>{name}</h3>
        <div className="grid grid-cols-[4em_1fr] gap-1"><b>分辨率</b><span>{up}</span><b>融合</b><span>{skip}</span>
          <b>场景</b><span>{use}</span></div>
      </article>)}
    </div>}
  </SegmentationLesson>;
}
