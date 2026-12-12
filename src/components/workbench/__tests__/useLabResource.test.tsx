import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { useLabImage, useLabJson, useLabResource } from '../useLabResource';

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

it('样图失败提示校准图，重新加载同一 URL 后恢复真实像素', async () => {
  const pending: HTMLImageElement[] = [];
  const drawImage = vi.fn();
  const getImageData = vi.fn().mockReturnValueOnce('calibration').mockReturnValueOnce('original');
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
    drawImage, getImageData,
    createLinearGradient: () => ({ addColorStop() {} }),
    fillRect() {}, beginPath() {}, moveTo() {}, lineTo() {}, stroke() {}, fill() {}, arc() {},
  } as unknown as CanvasRenderingContext2D);
  vi.stubGlobal('Image', class {
    set src(_: string) { pending.push(this as unknown as HTMLImageElement); }
  });
  const apply = vi.fn();
  function Sample() {
    return useLabImage('missing-test.png', 320, apply);
  }
  render(<Sample />);
  await act(async () => { pending[0].onerror?.(new Event('error')); });
  expect(screen.getByRole('alert').textContent).toContain('合成校准图');
  expect(apply).toHaveBeenCalledWith('calibration');
  fireEvent.click(screen.getByRole('button', { name: '重新加载' }));
  await act(async () => { pending[1].onload?.(new Event('load')); });
  expect(apply).toHaveBeenLastCalledWith('original');
  expect(screen.queryByRole('alert')).toBeNull();
});

it('JSON 加载失败不会缓存失败结果，重试读取新值', async () => {
  const fetch = vi.fn().mockResolvedValueOnce({ ok: false, status: 404 })
    .mockResolvedValueOnce({ ok: true, json: async () => ({ epoch: 123 }) });
  vi.stubGlobal('fetch', fetch);
  const apply = vi.fn();
  function Data() {
    return useLabJson('retry.json', apply);
  }
  render(<Data />);
  fireEvent.click(await screen.findByRole('button', { name: '重新加载' }));
  await act(async () => {});
  expect(fetch).toHaveBeenCalledTimes(2);
  expect(apply).toHaveBeenCalledWith({ epoch: 123 });
  expect(screen.queryByRole('alert')).toBeNull();
});

it('切换样本后忽略原请求的迟到错误', async () => {
  const oldRequest = Promise.withResolvers<string>();
  const apply = vi.fn();
  function Sample({ id }: { id: string }) {
    return useLabResource(id, () => id === 'old' ? oldRequest.promise : Promise.resolve(id), apply, [id]);
  }
  const view = render(<Sample id="old" />);
  view.rerender(<Sample id="new" />);
  await act(async () => oldRequest.reject(new Error('late')));
  expect(apply).toHaveBeenCalledTimes(1);
  expect(apply).toHaveBeenCalledWith('new');
  expect(screen.queryByRole('alert')).toBeNull();
});
