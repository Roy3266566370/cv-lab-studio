import { describe, it, expect } from 'vitest';
import {
  computeEuclideanDistance,
  matchDescriptorAgainstGallery,
  reapplyThreshold,
  extract5KeypointsFrom68,
  serializeGallery,
  deserializeGallery,
  persistGallery,
  loadPersistedGallery,
  readGallerySnapshot,
  GALLERY_STORAGE_KEY,
  type GalleryIdentity,
  type DetectedFaceResult,
} from '../faceSystemEngine';

function makeDescriptor(seed: number, length = 128): number[] {
  return Array.from({ length }, (_, i) => Math.sin(seed * (i + 1)) * 0.5);
}

function makeIdentity(id: string, name: string, descriptors: number[][]): GalleryIdentity {
  return {
    id,
    name,
    samples: descriptors.map((d, i) => ({
      id: `${id}-s${i}`,
      descriptor: d,
      thumbnailDataUrl: '',
      createdAt: i,
    })),
  };
}

describe('faceSystemEngine 纯函数算法核单元测试', () => {
  describe('computeEuclideanDistance', () => {
    it('自身距离为 0', () => {
      const a = makeDescriptor(1);
      expect(computeEuclideanDistance(a, a)).toBe(0);
    });

    it('满足对称性 d(a,b) === d(b,a)', () => {
      const a = makeDescriptor(1);
      const b = makeDescriptor(2);
      expect(computeEuclideanDistance(a, b)).toBeCloseTo(computeEuclideanDistance(b, a), 10);
    });

    it('已知坐标精确值验证（3-4-5 直角三角形）', () => {
      expect(computeEuclideanDistance([0, 0, 0], [3, 4, 0])).toBeCloseTo(5, 10);
      expect(computeEuclideanDistance([1, 1], [1, 1])).toBe(0);
    });

    it('维度不等时抛出异常', () => {
      expect(() => computeEuclideanDistance([1, 2], [1, 2, 3])).toThrow();
    });
  });

  describe('matchDescriptorAgainstGallery', () => {
    it('空底库返回 accepted=false 且 displayLabel=Unknown', () => {
      const r = matchDescriptorAgainstGallery(makeDescriptor(1), [], 0.52);
      expect(r.accepted).toBe(false);
      expect(r.displayLabel).toBe('Unknown');
      expect(r.bestMatch).toBeNull();
      expect(r.rankings).toHaveLength(0);
    });

    it('多样本底库正确取该身份下的最小距离', () => {
      const probe = makeDescriptor(1);
      // 样本 1 与 probe 相同（距离 0），样本 2 距离较远
      const gallery = [makeIdentity('p1', 'Hopkins', [makeDescriptor(5), makeDescriptor(1)])];
      const r = matchDescriptorAgainstGallery(probe, gallery, 0.52);
      expect(r.bestMatch?.minDistance).toBeCloseTo(0, 10);
      expect(r.bestMatch?.sampleCount).toBe(2);
      expect(r.accepted).toBe(true);
      expect(r.displayLabel).toBe('Hopkins');
    });

    it('距离 < tau 判定通过，>= tau 判定为 Unknown', () => {
      const probe = [0, 0, 0].concat(Array(125).fill(0));
      const nearDesc = [0.3, 0, 0].concat(Array(125).fill(0)); // d=0.3
      const farDesc = [0.9, 0, 0].concat(Array(125).fill(0)); // d=0.9
      const galleryNear = [makeIdentity('p1', 'Near', [nearDesc])];
      const galleryFar = [makeIdentity('p1', 'Far', [farDesc])];

      expect(matchDescriptorAgainstGallery(probe, galleryNear, 0.52).accepted).toBe(true);
      const rFar = matchDescriptorAgainstGallery(probe, galleryFar, 0.52);
      expect(rFar.accepted).toBe(false);
      expect(rFar.displayLabel).toBe('Unknown');
    });

    it('多身份底库 rankings 严格按距离升序', () => {
      const probe = [0, 0, 0].concat(Array(125).fill(0));
      const gallery = [
        makeIdentity('far', 'Far', [[0.8, 0, 0].concat(Array(125).fill(0))]),
        makeIdentity('near', 'Near', [[0.2, 0, 0].concat(Array(125).fill(0))]),
        makeIdentity('mid', 'Mid', [[0.5, 0, 0].concat(Array(125).fill(0))]),
      ];
      const r = matchDescriptorAgainstGallery(probe, gallery, 0.52);
      expect(r.rankings.map((x) => x.name)).toEqual(['Near', 'Mid', 'Far']);
      expect(r.bestMatch?.name).toBe('Near');
    });
  });

  describe('reapplyThreshold', () => {
    it('修改 tau 后判定结果实时翻转且不修改原 descriptor', () => {
      const probe = [0.4, 0, 0].concat(Array(125).fill(0));
      const gallery = [makeIdentity('p1', 'Hopkins', [[0, 0, 0].concat(Array(125).fill(0))])];
      const face: DetectedFaceResult = {
        id: 'f1',
        box: { x: 0, y: 0, width: 10, height: 10 },
        score: 0.99,
        landmarks68: [],
        landmarks5: [],
        descriptor: probe,
      };

      const loose = reapplyThreshold([face], gallery, 0.52);
      expect(loose[0].accepted).toBe(true);
      expect(loose[0].displayLabel).toBe('Hopkins');

      const strict = reapplyThreshold([face], gallery, 0.3);
      expect(strict[0].accepted).toBe(false);
      expect(strict[0].displayLabel).toBe('Unknown');

      // 原数组引用内容不变
      expect(face.descriptor).toEqual(probe);
      expect(strict[0].descriptor).toEqual(probe);
    });
  });

  describe('extract5KeypointsFrom68', () => {
    it('输入 68 个坐标点正确输出 5 个语义关键点', () => {
      // 构造可验证的坐标：每点 [i, i*2]
      const pts68 = Array.from({ length: 68 }, (_, i) => [i, i * 2] as [number, number]);
      const pts5 = extract5KeypointsFrom68(pts68);
      expect(pts5).toHaveLength(5);

      // 左眼中心 = 36..41 均值: x=(36+41)/2=38.5, y=77
      expect(pts5[0][0]).toBeCloseTo(38.5, 10);
      expect(pts5[0][1]).toBeCloseTo(77, 10);
      // 右眼中心 = 42..47 均值: x=44.5, y=89
      expect(pts5[1][0]).toBeCloseTo(44.5, 10);
      expect(pts5[1][1]).toBeCloseTo(89, 10);
      // 鼻尖 = 30, 左嘴角 = 48, 右嘴角 = 54
      expect(pts5[2]).toEqual([30, 60]);
      expect(pts5[3]).toEqual([48, 96]);
      expect(pts5[4]).toEqual([54, 108]);
    });

    it('关键点不足 68 个时抛出异常', () => {
      expect(() => extract5KeypointsFrom68([[0, 0]])).toThrow();
    });
  });

  describe('底库序列化与持久化容错', () => {
    it('serialize/deserialize 往返一致', () => {
      const gallery = [makeIdentity('p1', 'Hopkins', [makeDescriptor(1)])];
      gallery[0].isPreset = true;
      const round = deserializeGallery(serializeGallery(gallery));
      expect(round).toHaveLength(1);
      expect(round[0].name).toBe('Hopkins');
      expect(round[0].isPreset).toBe(true);
      expect(round[0].samples[0].descriptor).toEqual(gallery[0].samples[0].descriptor);
    });

    it('非法 JSON 字符串安全返回空数组而不崩溃', () => {
      expect(deserializeGallery('{{{not json')).toEqual([]);
      expect(deserializeGallery(null)).toEqual([]);
      expect(deserializeGallery('{"foo": 1}')).toEqual([]);
    });

    it('结构损坏的样本被过滤（非 128 维 descriptor）', () => {
      const bad = JSON.stringify({
        identities: [
          { id: 'x', name: 'X', samples: [{ id: 'a', descriptor: [1, 2, 3], thumbnailDataUrl: '', createdAt: 0 }] },
        ],
      });
      expect(deserializeGallery(bad)).toEqual([]);
    });

    it('不把非法特征强制转为数字，拒绝重复身份 ID 与远程缩略图', () => {
      const identity = makeIdentity('a', '甲', [makeDescriptor(1)]);
      const sample = identity.samples[0];
      for (const invalid of [null, '1', '坏数据', false]) {
        const raw = JSON.stringify({ identities: [{ ...identity, samples: [
          { ...sample, descriptor: [invalid, ...sample.descriptor.slice(1)] },
        ] }] });
        expect(deserializeGallery(raw)).toEqual([]);
      }
      expect(deserializeGallery(serializeGallery([identity, identity]))).toEqual([]);
      sample.thumbnailDataUrl = 'https://example.invalid/thumb.jpg';
      expect(deserializeGallery(serializeGallery([identity]))[0].samples[0].thumbnailDataUrl).toBe('');
      sample.thumbnailDataUrl = 'data:image/jpeg;base64,YWJj';
      expect(deserializeGallery(serializeGallery([identity]))[0].samples[0].thumbnailDataUrl).toBe(sample.thumbnailDataUrl);
    });

    it('空底库与初次访问不同，超额写入返回失败', () => {
      expect(readGallerySnapshot({ getItem: () => null } as unknown as Storage)).toEqual({ status: 'missing' });
      expect(readGallerySnapshot({ getItem: () => serializeGallery([]) } as unknown as Storage)).toEqual({ status: 'saved', identities: [] });
      expect(readGallerySnapshot({ getItem: () => { throw new Error('blocked'); } } as unknown as Storage)).toEqual({ status: 'unreadable' });
      expect(persistGallery([], { setItem: () => { throw new Error('quota'); } } as unknown as Storage)).toBe(false);
    });

    it('persist/load 通过注入 storage 往返', () => {
      const store = new Map<string, string>();
      const fakeStorage = {
        getItem: (k: string) => store.get(k) ?? null,
        setItem: (k: string, v: string) => void store.set(k, v),
      } as Storage;
      const gallery = [makeIdentity('p1', 'Hopkins', [makeDescriptor(2)])];
      expect(persistGallery(gallery, fakeStorage)).toBe(true);
      expect(store.has(GALLERY_STORAGE_KEY)).toBe(true);
      const loaded = loadPersistedGallery(fakeStorage);
      expect(loaded[0]?.name).toBe('Hopkins');
    });
  });
});
