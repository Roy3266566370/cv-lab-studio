import { runImageMeanShift, runSlicSuperpixels } from '../algorithms/clustering';
import type { CvWorkerRequest, CvWorkerResponse } from './cv.worker';

let sharedWorker: Worker | null = null;
let reqSeq = 1;
const pending = new Map<number, (resp: CvWorkerResponse) => void>();

function getWorker(): Worker | null {
  if (typeof Worker === 'undefined') return null;
  if (!sharedWorker) {
    try {
      sharedWorker = new Worker(new URL('./cv.worker.ts', import.meta.url), {
        type: 'module',
      });
      sharedWorker.onmessage = (e: MessageEvent<CvWorkerResponse>) => {
        const cb = pending.get(e.data.id);
        if (cb) {
          pending.delete(e.data.id);
          cb(e.data);
        }
      };
    } catch {
      sharedWorker = null;
    }
  }
  return sharedWorker;
}

export function runMeanShiftInWorker(params: {
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
  spatialRadius: number;
  colorRadius: number;
  maxIter?: number;
}): Promise<{ segmentedRgba: Uint8ClampedArray; clusterCount: number; elapsedMs: number }> {
  const w = getWorker();
  const maxIter = params.maxIter ?? 5;
  if (!w) {
    const t0 = performance.now();
    const res = runImageMeanShift(
      params.rgba,
      params.width,
      params.height,
      params.spatialRadius,
      params.colorRadius,
      maxIter,
    );
    return Promise.resolve({
      ...res,
      elapsedMs: Number((performance.now() - t0).toFixed(1)),
    });
  }

  return new Promise((resolve) => {
    const id = reqSeq++;
    pending.set(id, (resp) => {
      if (resp.type === 'meanShiftImage') {
        resolve({
          segmentedRgba: resp.segmentedRgba,
          clusterCount: resp.clusterCount,
          elapsedMs: resp.elapsedMs,
        });
      }
    });
    const req: CvWorkerRequest = {
      id,
      type: 'meanShiftImage',
      rgba: new Uint8ClampedArray(params.rgba),
      width: params.width,
      height: params.height,
      spatialRadius: params.spatialRadius,
      colorRadius: params.colorRadius,
      maxIter,
    };
    w.postMessage(req);
  });
}

export function runSlicInWorker(params: {
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
  K: number;
  compactness: number;
  iterations: number;
}): Promise<{
  segmentedRgba: Uint8ClampedArray;
  superpixelCount: number;
  centers: Array<{ x: number; y: number }>;
  elapsedMs: number;
}> {
  const w = getWorker();
  if (!w) {
    const t0 = performance.now();
    const res = runSlicSuperpixels(params.rgba, params.width, params.height, {
      K: params.K,
      compactness: params.compactness,
      iterations: params.iterations,
    });
    return Promise.resolve({
      segmentedRgba: res.segmentedRgba,
      superpixelCount: res.superpixelCount,
      centers: res.centers.map((c) => ({ x: c.x, y: c.y })),
      elapsedMs: Number((performance.now() - t0).toFixed(1)),
    });
  }

  return new Promise((resolve) => {
    const id = reqSeq++;
    pending.set(id, (resp) => {
      if (resp.type === 'slic') {
        resolve({
          segmentedRgba: resp.segmentedRgba,
          superpixelCount: resp.superpixelCount,
          centers: resp.centers,
          elapsedMs: resp.elapsedMs,
        });
      }
    });
    const req: CvWorkerRequest = {
      id,
      type: 'slic',
      rgba: new Uint8ClampedArray(params.rgba),
      width: params.width,
      height: params.height,
      K: params.K,
      compactness: params.compactness,
      iterations: params.iterations,
    };
    w.postMessage(req);
  });
}
