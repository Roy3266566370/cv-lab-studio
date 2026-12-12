import { computeTask, type CvResult, type CvTask, type MeanShiftParams, type SlicParams } from './cvTask';

interface TaskOptions {
  signal?: AbortSignal;
  timeoutMs?: number;
}

// 每个任务独占 Worker。同步像素循环无法接收取消消息，终止实例才会立即停止计算。
async function runTask<T extends CvTask['type']>(
  task: CvTask & { type: T },
  { signal, timeoutMs = 15000 }: TaskOptions = {},
): Promise<Extract<CvResult, { type: T }>> {
  signal?.throwIfAborted();
  type Result = Extract<CvResult, { type: T }>;
  if (typeof Worker === 'undefined') return computeTask(task) as Result;
  const worker = new Worker(new URL('./cv.worker.ts', import.meta.url), { type: 'module' });
  let timer: ReturnType<typeof setTimeout> | undefined;
  let cancel: (() => void) | undefined;
  try {
    return await new Promise<Result>((resolve, reject) => {
      cancel = () => reject(signal?.reason ?? new DOMException('已取消计算', 'AbortError'));
      signal?.addEventListener('abort', cancel, { once: true });
      timer = setTimeout(() => reject(new Error('计算超时，请降低参数或重试')), timeoutMs);
      worker.onerror = (event) => {
        event.preventDefault();
        reject(new Error(event.message || '计算线程运行失败'));
      };
      worker.onmessageerror = () => reject(new Error('无法读取计算结果'));
      worker.onmessage = ({ data }: MessageEvent<CvResult>) => {
        const pixels = task.width * task.height;
        if (data?.type !== task.type || !(data.segmentedRgba instanceof Uint8ClampedArray)
          || data.segmentedRgba.length !== pixels * 4 || !Number.isFinite(data.elapsedMs)
          || (data.type === 'slic'
            ? data.labels?.length !== pixels || !Array.isArray(data.centers) || !Number.isFinite(data.superpixelCount)
            : !Number.isFinite(data.clusterCount))) {
          reject(new Error('计算结果格式不正确'));
          return;
        }
        resolve(data as Result);
      };
      worker.postMessage(task);
    });
  } finally {
    clearTimeout(timer);
    if (cancel) signal?.removeEventListener('abort', cancel);
    worker.terminate();
  }
}

export function runMeanShiftInWorker(params: MeanShiftParams, options?: TaskOptions) {
  return runTask({ ...params, type: 'meanShiftImage' }, options);
}

export function runSlicInWorker(params: SlicParams, options?: TaskOptions) {
  return runTask({ ...params, type: 'slic' }, options);
}
