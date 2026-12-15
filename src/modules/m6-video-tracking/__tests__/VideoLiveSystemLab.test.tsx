import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { loadObjectDetector } from '../../../core/algorithms/visionLiveRuntime';
import { VideoLiveSystemLab } from '../VideoLiveSystemLab';

vi.mock('../../../core/algorithms/visionLiveRuntime', () => ({
  loadObjectDetector: vi.fn(),
  disposeVisionRuntime: vi.fn(),
}));

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

function stream() {
  const track = Object.assign(new EventTarget(), { stop: vi.fn() });
  return { getTracks: () => [track], track };
}

async function setup() {
  const getUserMedia = vi.fn();
  const devices = ['cam1', 'cam2'].map(deviceId => ({ kind: 'videoinput', deviceId, label: deviceId }));
  vi.stubGlobal('navigator', { mediaDevices: { getUserMedia, enumerateDevices: async () => devices } });
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {});
  vi.spyOn(HTMLMediaElement.prototype, 'load').mockImplementation(() => {});
  vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue(undefined);
  vi.mocked(loadObjectDetector).mockResolvedValue({ backend: 'WASM CPU' });
  const view = render(<VideoLiveSystemLab focusMode="mot" />);
  await act(async () => { fireEvent.click(screen.getByText('实时摄像头')); });
  const start = () => act(async () => { fireEvent.click(screen.getByText('开启摄像头')); });
  return { ...view, getUserMedia, start, video: view.container.querySelector('video')! };
}

it('视频解码失败时可以重新加载，自动播放被拦截时仍可手动继续', async () => {
  const { video } = await setup();
  const play = vi.mocked(HTMLMediaElement.prototype.play);
  play.mockRejectedValueOnce(new DOMException('decode', 'NotSupportedError'));
  await act(async () => { fireEvent.click(screen.getByText('内置样例视频')); });
  expect(screen.getByRole('alert').textContent).toContain('样例视频加载失败');
  expect(screen.queryByText('继续推理')).toBeNull();
  play.mockRejectedValueOnce(new DOMException('blocked', 'NotAllowedError'));
  await act(async () => { fireEvent.click(screen.getByText('重试视频')); });
  expect(screen.queryByRole('alert')).toBeNull();
  await act(async () => { fireEvent.click(screen.getByText('继续推理')); });
  expect(screen.getByText('暂停推理')).toBeTruthy();
  Object.defineProperty(video, 'error', { value: { code: 3 } });
  fireEvent.error(video);
  expect(screen.getByText('重试视频')).toBeTruthy();
  expect(screen.queryByText('暂停推理')).toBeNull();
});

it('等待模型时切换输入源不会再请求授权', async () => {
  const { start, getUserMedia } = await setup();
  const pending = Promise.withResolvers<{ backend: 'WASM CPU' }>();
  vi.mocked(loadObjectDetector).mockReturnValueOnce(pending.promise);
  await start();
  fireEvent.click(screen.getByText('上传本地视频 / 图片'));
  await act(async () => pending.resolve({ backend: 'WASM CPU' }));
  expect(getUserMedia).not.toHaveBeenCalled();
});

it('授权拒绝后可重试，超时释放迟到的流，不影响重试', async () => {
  const { start, getUserMedia, video } = await setup();
  vi.useFakeTimers();
  const pending = Promise.withResolvers<ReturnType<typeof stream>>();
  const stale = stream();
  const current = stream();
  getUserMedia.mockRejectedValueOnce(new DOMException('denied', 'NotAllowedError'))
    .mockReturnValueOnce(pending.promise).mockResolvedValueOnce(current);
  await start();
  expect(screen.getByText(/摄像头授权被拒绝/)).toBeTruthy();
  await start();
  act(() => { vi.advanceTimersByTime(12000); });
  expect(screen.getByText(/摄像头启动超时/)).toBeTruthy();
  await start();
  await act(async () => pending.resolve(stale));
  expect(stale.track.stop).toHaveBeenCalledTimes(1);
  expect(video.srcObject).toBe(current);
  expect(current.track.stop).not.toHaveBeenCalled();
});

it('切换摄像头使用指定设备，停止旧流，断开时清理并提示', async () => {
  const { start, getUserMedia, video } = await setup();
  const first = stream();
  const second = stream();
  getUserMedia.mockResolvedValueOnce(first).mockResolvedValueOnce(second);
  await start();
  await act(async () => { fireEvent.change(screen.getByLabelText('选择摄像头'), { target: { value: 'cam2' } }); });
  expect(getUserMedia.mock.calls[1][0].video.deviceId).toEqual({ exact: 'cam2' });
  expect(first.track.stop).toHaveBeenCalledTimes(1);
  expect(video.srcObject).toBe(second);
  act(() => { second.track.dispatchEvent(new Event('ended')); });
  expect(screen.getByText(/摄像头连接已中断/)).toBeTruthy();
  expect(video.srcObject).toBeNull();
});

it('用户取消、切换到样例和卸载后，迟到授权都不能开启视频', async () => {
  const { start, getUserMedia, video, unmount } = await setup();
  for (const label of ['取消开启摄像头', '内置样例视频', '卸载']) {
    const pending = Promise.withResolvers<ReturnType<typeof stream>>();
    const stale = stream();
    getUserMedia.mockReturnValueOnce(pending.promise);
    await start();
    if (label === '卸载') unmount();
    else fireEvent.click(screen.getByText(label));
    await act(async () => pending.resolve(stale));
    expect(stale.track.stop).toHaveBeenCalledTimes(1);
    expect(video.srcObject).toBeFalsy();
    if (label === '内置样例视频') await act(async () => { fireEvent.click(screen.getByText('实时摄像头')); });
  }
});
