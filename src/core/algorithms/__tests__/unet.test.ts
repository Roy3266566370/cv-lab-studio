import { expect, it } from 'vitest';
import { compareSkipFusion, computeUNetProfile, evaluateSegmentationLosses } from '../unet';

it('Valid 双卷积逐级缩小，先放大再中心裁剪拼接', () => {
  const p = computeUNetProfile('valid');
  expect([...p.encoder, p.bottleneck].flatMap(s => [s.inSize, s.outSize]))
    .toEqual([572, 568, 284, 280, 140, 136, 68, 64, 32, 28]);
  expect(p.decoder.map(s => s.outSize)).toEqual([52, 100, 196, 388]);
  expect(p.decoder.map(s => s.cropMargin)).toEqual([4, 16, 40, 88]);
  for (const stage of p.decoder) {
    const skip = p.encoder[stage.level - 1];
    expect(skip.outSize - 2 * stage.cropMargin).toBe(stage.inSize * 2);
    expect(stage.skipC).toBe(skip.outC);
  }
  expect(p.outputSize).toBe(388);
  expect(p.totalParams).toBe(31030658);
  expect(p.totalParams).toBe(p.encoderParams + p.bottleneckParams + p.decoderParams + p.headParams);
});

it('Same 输入输出对齐，填充模式不影响权重数量', () => {
  const p = computeUNetProfile('same');
  expect(p.stages.map(s => s.outSize)).toEqual([256, 128, 64, 32, 16, 32, 64, 128, 256]);
  expect(p.stages.map(s => s.outC)).toEqual([64, 128, 256, 512, 1024, 512, 256, 128, 64]);
  expect(p.stages.every(s => s.cropMargin === 0)).toBe(true);
  expect(p.totalParams).toBe(computeUNetProfile('valid').totalParams);
  expect(computeUNetProfile('same', 32, 5).headParams).toBe(33 * 5);
});

it('Add 压缩两路到类别数，Concat 保留全部通道后再卷积', () => {
  const { add, concat, dimensionRatio } = compareSkipFusion(32, 128, 4);
  expect(add).toMatchObject({ channels: 4, params: 1024, elements: 4096, retainedRatio: 1 / 64 });
  expect(concat).toMatchObject({ channels: 256, params: 9 * 256 * 128, retainedRatio: 1 });
  expect(dimensionRatio).toBe(64);
});

it('全猜背景时准确率虚高，前景完全漏检', () => {
  const m = evaluateSegmentationLosses(0.02, 0, 0);
  expect(m).toMatchObject({ tp: 0, fp: 0, fn: 200, tn: 9800, pixelAcc: 0.98, dice: 0, diceLoss: 1, iou: 0 });
  expect(m.bceLoss).toBeCloseTo(-0.98 * Math.log(0.9) - 0.02 * Math.log(0.1));
});

it('误报按背景数计，像素数守恒且完全命中时损失趋于零', () => {
  const m = evaluateSegmentationLosses(0.2, 0.75, 0.1);
  expect(m).toMatchObject({ tp: 1500, fp: 800, fn: 500, tn: 7200 });
  expect(m.iou).toBeCloseTo(1500 / 2800);
  expect(m.dice).toBeCloseTo(3000 / 4300);
  expect(evaluateSegmentationLosses(0.01, 1, 0).diceLoss).toBeCloseTo(0);
  expect(() => evaluateSegmentationLosses(0, 0, 0)).toThrow(RangeError);
});
