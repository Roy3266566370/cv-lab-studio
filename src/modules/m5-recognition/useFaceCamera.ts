import { useRef } from 'react';
import { useCameraStream } from '../../components/workbench/useCameraStream';

type FrameHandler = (video: HTMLVideoElement, isCurrent: () => boolean) => Promise<void>;

export function useFaceCamera(enabled: boolean, onFrame: FrameHandler, onStop: () => void) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const camera = useCameraStream({
    scope: enabled ? 'face' : null,
    videoRef,
    onStop,
    onReady(video, isCurrent, signal) {
      let timer: number | undefined;
      signal.addEventListener('abort', () => window.clearTimeout(timer), { once: true });
      const tick = async () => {
        if (!isCurrent()) return;
        if (video.readyState >= 2) await onFrame(video, isCurrent);
        if (isCurrent()) timer = window.setTimeout(tick, 80);
      };
      void tick();
    },
  });
  return { videoRef, ...camera };
}
