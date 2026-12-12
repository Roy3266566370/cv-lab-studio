import { act, cleanup, renderHook } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { useFaceCamera } from '../useFaceCamera';

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

function setup() {
  const getUserMedia = vi.fn();
  vi.stubGlobal('navigator', { mediaDevices: { getUserMedia } });
  const onFrame = vi.fn();
  const onStop = vi.fn();
  const hook = renderHook((enabled) => useFaceCamera(enabled, onFrame, onStop), { initialProps: true });
  const video = { play: vi.fn().mockResolvedValue(undefined), readyState: 2, srcObject: null };
  Object.assign(hook.result.current.videoRef, { current: video });
  const stop = vi.fn();
  const stream = { getTracks: () => [{ stop }] };
  return { ...hook, getUserMedia, stop, stream, video, onFrame };
}

it.each(['卸载', '切换模式', '主动取消'])('%s后授权才返回，立即停止轨道', async (reason) => {
  const { getUserMedia, result, unmount, rerender, stop, stream, video } = setup();
  const pending = Promise.withResolvers();
  getUserMedia.mockReturnValue(pending.promise);
  act(() => { void result.current.startCamera(); void result.current.startCamera(); });
  expect(getUserMedia).toHaveBeenCalledTimes(1);
  expect(result.current.cameraPending).toBe(true);
  if (reason === '卸载') unmount();
  else if (reason === '切换模式') rerender(false);
  else act(result.current.stopCamera);
  await act(async () => pending.resolve(stream));
  expect(stop).toHaveBeenCalledTimes(1);
  expect(video.play).not.toHaveBeenCalled();
});

it('播放等待期间取消后旧请求不能覆盖新会话', async () => {
  const { getUserMedia, result, stop, stream, video, onFrame, unmount } = setup();
  const pending = Promise.withResolvers();
  const newStop = vi.fn();
  const next = { getTracks: () => [{ stop: newStop }] };
  video.play.mockReturnValueOnce(pending.promise);
  getUserMedia.mockResolvedValueOnce(stream).mockResolvedValueOnce(next);
  await act(async () => { void result.current.startCamera(); });
  act(result.current.stopCamera);
  await act(result.current.startCamera);
  await act(async () => pending.reject(new Error('old')));
  expect(stop).toHaveBeenCalledTimes(1);
  expect(video.srcObject).toBe(next);
  expect(result.current.cameraActive).toBe(true);
  expect(onFrame).toHaveBeenCalledTimes(1);
  unmount();
  expect(newStop).toHaveBeenCalledTimes(1);
  expect(video.srcObject).toBeNull();
});

it('播放失败也释放流并允许重试', async () => {
  const { getUserMedia, result, stop, stream, video } = setup();
  getUserMedia.mockResolvedValue(stream);
  video.play.mockRejectedValueOnce(new Error('play failed'));
  await act(result.current.startCamera);
  expect(stop).toHaveBeenCalledTimes(1);
  expect(video.srcObject).toBeNull();
  expect(result.current.cameraPending).toBe(false);
  expect(result.current.cameraError).toContain('play failed');
});

it('授权超时结束启动等待，迟到的轨道立即关闭', async () => {
  vi.useFakeTimers();
  const { getUserMedia, result, stop, stream, video } = setup();
  const pending = Promise.withResolvers();
  getUserMedia.mockReturnValue(pending.promise);
  await act(async () => {
    const start = result.current.startCamera();
    vi.advanceTimersByTime(12000);
    await start;
  });
  expect(result.current.cameraPending).toBe(false);
  expect(result.current.cameraError).toContain('超时');
  await act(async () => pending.resolve(stream));
  expect(stop).toHaveBeenCalledTimes(1);
  expect(video.play).not.toHaveBeenCalled();
});
