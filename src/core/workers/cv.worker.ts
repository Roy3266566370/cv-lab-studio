import { computeTask, type CvTask } from './cvTask';

self.onmessage = ({ data }: MessageEvent<CvTask>) => {
  const result = computeTask(data);
  const transfer = [result.segmentedRgba.buffer];
  if (result.type === 'slic') transfer.push(result.labels.buffer);
  self.postMessage(result, { transfer });
};
