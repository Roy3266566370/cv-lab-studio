import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  computePersonFootFocus,
  matchOpenPosePerson,
  type PosePerson17Like,
  type PosePerson25Like,
} from '../poseCompareUtils';

interface PoseSample {
  id: string;
  width: number;
  height: number;
  focusSpot: { x: number; y: number; note: string };
  alphaPose: PosePerson17Like[];
  openPose: PosePerson25Like[];
}

const POSE_ASSET = JSON.parse(
  fs.readFileSync(
    path.resolve(process.cwd(), 'public/data/m6-video/pose_compare.json'),
    'utf-8',
  ),
) as { samples: PoseSample[] };

function getSample(id: string): PoseSample {
  const s = POSE_ASSET.samples.find((item) => item.id === id);
  if (!s) throw new Error(`缺少姿态样例：${id}`);
  return s;
}

describe('专题八 · 姿态估计对比配对与 4× 焦点算法（基于真实 pose_compare.json）', () => {
  it('pose-f150 #1 准确配对到真实的 OpenPose #4（而非质心更近的旁人 #1）', () => {
    const sample = getSample('pose-f150');
    expect(matchOpenPosePerson(sample.alphaPose[0], sample.openPose)).toBe(3);
    expect(matchOpenPosePerson(sample.alphaPose[1], sample.openPose)).toBe(0);
    expect(matchOpenPosePerson(sample.alphaPose[2], sample.openPose)).toBe(1);
    expect(matchOpenPosePerson(sample.alphaPose[4], sample.openPose)).toBe(4);
  });

  it('OpenPose 未检出的人物返回 null，不再强行配对远处陌生人', () => {
    expect(matchOpenPosePerson(getSample('person-2').alphaPose[3], getSample('person-2').openPose)).toBeNull();
    expect(matchOpenPosePerson(getSample('pose-f100').alphaPose[2], getSample('pose-f100').openPose)).toBeNull();
    expect(matchOpenPosePerson(getSample('pose-f150').alphaPose[3], getSample('pose-f150').openPose)).toBeNull();
  });

  it('person-2 与 pose-f150 的 4× 局部放大焦点随选中人物动态对准真实脚部关键点', () => {
    const cropSide = 80; // LOUPE_SIZE=320, LOUPE_ZOOM=4
    for (const id of ['person-1', 'person-2', 'pose-f100', 'pose-f150']) {
      const s = getSample(id);
      s.alphaPose.forEach((ap) => {
        const oi = matchOpenPosePerson(ap, s.openPose);
        const op = oi !== null ? s.openPose[oi] : null;
        const focus = computePersonFootFocus(
          ap,
          op,
          { x: s.focusSpot.x * s.width, y: s.focusSpot.y * s.height, note: s.focusSpot.note },
          s.width,
          s.height,
          cropSide,
        );
        const half = cropSide / 2;
        const cropX = Math.max(0, Math.min(s.width - cropSide, focus.x - half));
        const cropY = Math.max(0, Math.min(s.height - cropSide, focus.y - half));
        const inCrop = (pt: [number, number, number]) =>
          pt[2] > 0.15 &&
          pt[0] >= cropX - 1 &&
          pt[0] <= cropX + cropSide + 1 &&
          pt[1] >= cropY - 1 &&
          pt[1] <= cropY + cropSide + 1;

        // 选中人物至少有一只脚踝落入 4× 放大框内（不会框住空地毯或无关路人）
        const alphaAnkles = [ap.keypoints[15], ap.keypoints[16]];
        if (alphaAnkles.some((k) => k[2] > 0.15)) {
          expect(alphaAnkles.some(inCrop), `${id} 选中人物脚踝未落入放大框`).toBe(true);
        }
        // 对于默认人物 #1（若 OpenPose 有足部点），OpenPose 足部点也必须出现在放大框内
        if (op && ap === s.alphaPose[0]) {
          const footPts = [19, 20, 21, 22, 23, 24].map((i) => op.keypoints[i]);
          if (footPts.some((k) => k[2] > 0.15)) {
            expect(footPts.some(inCrop), `${id} #1 OpenPose 足部点未落入放大框`).toBe(true);
          }
        }
      });
    }
  });
});
