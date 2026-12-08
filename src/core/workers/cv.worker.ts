import { runImageMeanShift, runSlicSuperpixels } from '../algorithms/clustering';

export type CvWorkerRequest =
  | {
      id: number;
      type: 'meanShiftImage';
      rgba: Uint8ClampedArray;
      width: number;
      height: number;
      spatialRadius: number;
      colorRadius: number;
      maxIter: number;
    }
  | {
      id: number;
      type: 'slic';
      rgba: Uint8ClampedArray;
      width: number;
      height: number;
      K: number;
      compactness: number;
      iterations: number;
    };

export type CvWorkerResponse =
  | {
      id: number;
      type: 'meanShiftImage';
      segmentedRgba: Uint8ClampedArray;
      clusterCount: number;
      elapsedMs: number;
    }
  | {
      id: number;
      type: 'slic';
      segmentedRgba: Uint8ClampedArray;
      superpixelCount: number;
      centers: Array<{ x: number; y: number }>;
      elapsedMs: number;
    };

self.onmessage = (e: MessageEvent<CvWorkerRequest>) => {
  const msg = e.data;
  const t0 = performance.now();

  if (msg.type === 'meanShiftImage') {
    const res = runImageMeanShift(
      msg.rgba,
      msg.width,
      msg.height,
      msg.spatialRadius,
      msg.colorRadius,
      msg.maxIter,
    );
    const resp: CvWorkerResponse = {
      id: msg.id,
      type: 'meanShiftImage',
      segmentedRgba: res.segmentedRgba,
      clusterCount: res.clusterCount,
      elapsedMs: Number((performance.now() - t0).toFixed(1)),
    };
    self.postMessage(resp);
  } else if (msg.type === 'slic') {
    const res = runSlicSuperpixels(msg.rgba, msg.width, msg.height, {
      K: msg.K,
      compactness: msg.compactness,
      iterations: msg.iterations,
    });
    const resp: CvWorkerResponse = {
      id: msg.id,
      type: 'slic',
      segmentedRgba: res.segmentedRgba,
      superpixelCount: res.superpixelCount,
      centers: res.centers.map((c) => ({ x: c.x, y: c.y })),
      elapsedMs: Number((performance.now() - t0).toFixed(1)),
    };
    self.postMessage(resp);
  }
};
