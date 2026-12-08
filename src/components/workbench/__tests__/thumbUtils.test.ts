import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { rgbaToThumbDataUrl, imageDataToThumbDataUrl } from '../../../core/thumbUtils';

function makeRgba(w: number, h: number, fill = 128): Uint8ClampedArray {
  const buf = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < buf.length; i += 4) {
    buf[i] = fill;
    buf[i + 1] = fill;
    buf[i + 2] = fill;
    buf[i + 3] = 255;
  }
  return buf;
}

describe('thumbUtils 缩略图工具', () => {
  let getContextSpy: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    // jsdom 未实现 canvas 2d：显式模拟「无上下文」降级分支，避免控制台打印 Not implemented 栈追踪
    getContextSpy = vi
      .spyOn(HTMLCanvasElement.prototype, 'getContext')
      .mockReturnValue(null as unknown as RenderingContext);
  });

  afterEach(() => {
    getContextSpy.mockRestore();
  });

  it('非法尺寸或缓冲区返回空串，不抛异常', () => {
    expect(rgbaToThumbDataUrl(new Uint8ClampedArray(0), 0, 0)).toBe('');
    expect(rgbaToThumbDataUrl(new Uint8ClampedArray(4), 2, 2)).toBe('');
  });

  it('jsdom 无 canvas 实现时安全降级，不抛错', () => {
    const url = rgbaToThumbDataUrl(makeRgba(4, 4), 4, 4);
    expect(typeof url).toBe('string');
  });

  it('imageDataToThumbDataUrl 对空值返回空串', () => {
    expect(imageDataToThumbDataUrl(null as unknown as ImageData)).toBe('');
  });

  it('imageDataToThumbDataUrl 对合法 ImageData 返回字符串', () => {
    // jsdom 未实现全局 ImageData，这里用结构等价对象验证类型契约
    const img = { data: makeRgba(6, 4), width: 6, height: 4 } as unknown as ImageData;
    const url = imageDataToThumbDataUrl(img, 48);
    expect(typeof url).toBe('string');
  });
});
