import { runImageMeanShift, runSlicSuperpixels } from '../algorithms/clustering';

type Pixels = { rgba: Uint8ClampedArray; width: number; height: number };
export type MeanShiftParams = Pixels & { spatialRadius: number; colorRadius: number; maxIter?: number };
export type SlicParams = Pixels & { K: number; compactness: number; iterations: number };
export type CvTask = ({ type: 'meanShiftImage' } & MeanShiftParams) | ({ type: 'slic' } & SlicParams);

export function computeTask(task: CvTask) {
  const start = performance.now();
  const { rgba, width, height } = task;
  const elapsed = () => Number((performance.now() - start).toFixed(1));
  if (task.type === 'slic') {
    const result = runSlicSuperpixels(rgba, width, height, task);
    return { ...result, type: task.type, elapsedMs: elapsed() };
  }
  const result = runImageMeanShift(rgba, width, height, task.spatialRadius, task.colorRadius, task.maxIter ?? 5);
  return { ...result, type: task.type, elapsedMs: elapsed() };
}

export type CvResult = ReturnType<typeof computeTask>;
