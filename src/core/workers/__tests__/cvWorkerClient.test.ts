import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { runMeanShiftInWorker, runSlicInWorker } from '../cvWorkerClient';
import { computeTask, type CvTask } from '../cvTask';

const workers: FakeWorker[] = [];
class FakeWorker {
  constructor() { workers.push(this); }
  postMessage = vi.fn<(task: CvTask) => void>();
  terminate = vi.fn();
  onerror!: (event: ErrorEvent) => void;
  onmessageerror!: () => void;
  onmessage!: (event: MessageEvent) => void;
}

const image = { rgba: new Uint8ClampedArray(16 * 16 * 4), width: 16, height: 16 };
const mean = { ...image, spatialRadius: 3, colorRadius: 8 };
const slic = { ...image, K: 4, compactness: 10, iterations: 1 };

beforeEach(() => {
  workers.length = 0;
  vi.useFakeTimers();
  vi.stubGlobal('Worker', FakeWorker);
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

it('超时后停止线程，重试成功并清除计时器', async () => {
  const pending = runMeanShiftInWorker(mean, { timeoutMs: 50 });
  vi.advanceTimersByTime(50);
  await expect(pending).rejects.toThrow('超时');
  expect(workers[0].terminate).toHaveBeenCalledOnce();
  const retry = runMeanShiftInWorker(mean);
  workers[1].onmessage(new MessageEvent('message', { data: computeTask(workers[1].postMessage.mock.calls[0][0]) }));
  await expect(retry).resolves.toMatchObject({ clusterCount: 1 });
  expect(workers[1].terminate).toHaveBeenCalledOnce();
  expect(vi.getTimerCount()).toBe(0);
});

it('取消只终止对应任务，SLIC 继续返回标签和中心颜色', async () => {
  const controller = new AbortController();
  const first = runMeanShiftInWorker(mean, { signal: controller.signal });
  const second = runSlicInWorker(slic);
  controller.abort();
  await expect(first).rejects.toMatchObject({ name: 'AbortError' });
  expect(workers[0].terminate).toHaveBeenCalledOnce();
  expect(workers[1].terminate).not.toHaveBeenCalled();
  workers[1].onmessage(new MessageEvent('message', { data: computeTask(workers[1].postMessage.mock.calls[0][0]) }));
  const result = await second;
  expect(result.labels).toHaveLength(256);
  expect(result.centers[0].r).toBe(0);
  await expect(runSlicInWorker(slic, { signal: controller.signal })).rejects.toMatchObject({ name: 'AbortError' });
  expect(workers).toHaveLength(2);
});

it.each(['error', 'messageerror', 'invalid'])('处理 %s 并释放线程', async (event) => {
  const promise = runSlicInWorker(slic);
  if (event === 'error') workers[0].onerror(new ErrorEvent('error', { message: 'failed' }));
  if (event === 'messageerror') workers[0].onmessageerror();
  if (event === 'invalid') workers[0].onmessage(new MessageEvent('message', { data: {} }));
  await expect(promise).rejects.toThrow();
  expect(workers[0].terminate).toHaveBeenCalledOnce();
  expect(vi.getTimerCount()).toBe(0);
});

it('无 Worker 的浏览器仍可本地执行', async () => {
  vi.stubGlobal('Worker', undefined);
  expect((await runSlicInWorker(slic)).labels.length).toBe(256);
});
