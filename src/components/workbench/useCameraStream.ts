import { useCallback, useLayoutEffect, useRef, useState, type RefObject } from 'react';

type Current = () => boolean;
interface CameraOptions {
  // 关闭输入源时传 null，切换推理模式时更换标识。
  scope: string | null;
  videoRef: RefObject<HTMLVideoElement | null>;
  prepare?: (isCurrent: Current) => Promise<boolean>;
  onReady: (video: HTMLVideoElement, isCurrent: Current, signal: AbortSignal) => void;
  onStop: () => void;
}

function cameraMessage(error: unknown) {
  switch (error && typeof error === 'object' && 'name' in error ? error.name : '') {
    case 'NotAllowedError': return '摄像头授权被拒绝，请在浏览器地址栏允许访问后重试。';
    case 'NotFoundError':
    case 'OverconstrainedError': return '未找到所选摄像头，请检查连接或切换设备。';
    case 'NotReadableError': return '摄像头可能正被占用，请关闭其他使用摄像头的程序后重试。';
    default: return `摄像头启动失败：${error instanceof Error ? error.message : String(error)}`;
  }
}

export function useCameraStream({ scope, videoRef, prepare, onReady, onStop }: CameraOptions) {
  const [status, setStatus] = useState<'idle' | 'pending' | 'active'>('idle');
  const [cameraError, setCameraError] = useState('');
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [deviceId, setDeviceId] = useState('');
  const session = useRef<AbortController | null>(null);
  const refresh = useRef<(() => void) | null>(null);

  const stopCamera = useCallback(() => {
    const request = session.current;
    session.current = null;
    request?.abort();
    setStatus('idle');
    setCameraError('');
    if (request) onStop();
  }, [onStop]);

  useLayoutEffect(() => {
    if (!scope) return;
    const media = navigator.mediaDevices;
    let revision = 0;
    const update = async () => {
      if (!media?.enumerateDevices) return;
      const id = ++revision;
      try {
        const list = await media.enumerateDevices();
        if (id === revision) setDevices(list.filter(d => d.kind === 'videoinput' && d.deviceId));
      } catch {
        // 无法枚举设备时仍允许请求默认摄像头。
        if (id === revision) setDevices([]);
      }
    };
    refresh.current = update;
    void update();
    media?.addEventListener?.('devicechange', update);
    return () => {
      revision++;
      refresh.current = null;
      media?.removeEventListener?.('devicechange', update);
      stopCamera();
    };
  }, [scope, stopCamera]);

  async function startCamera(id = deviceId) {
    const video = videoRef.current;
    if (!scope || !video || session.current) return;
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError('当前环境不支持摄像头访问，请使用 localhost 或 HTTPS。');
      return;
    }
    const request = new AbortController();
    const { signal } = request;
    session.current = request;
    const isCurrent = () => session.current === request && !signal.aborted;
    function fail(message: string) {
      if (!isCurrent()) return;
      stopCamera();
      setCameraError(message);
    }

    setStatus('pending');
    setCameraError('');
    const timer = window.setTimeout(() => fail('摄像头启动超时，请检查模型加载和浏览器授权后重试。'), 12000);
    // 停止时立即结束调用者的等待，后台授权返回后仍执行下方释放检查。
    const cancelled = new Promise<void>(resolve => {
      signal.addEventListener('abort', () => {
        window.clearTimeout(timer);
        resolve();
      }, { once: true });
    });
    const open = async () => {
      if (prepare && !await prepare(isCurrent)) {
        if (isCurrent()) stopCamera();
        return;
      }
      if (!isCurrent()) return;
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, ...(id ? { deviceId: { exact: id } } : { facingMode: 'user' }) },
        audio: false,
      });
      const tracks = stream.getTracks();
      const release = () => {
        for (const track of tracks) track.stop();
        if (video.srcObject === stream) video.srcObject = null;
      };
      // 权限弹窗不能由 AbortController 关闭，迟到的流只做释放。
      if (!isCurrent()) return release();
      signal.addEventListener('abort', release, { once: true });
      for (const track of tracks) {
        track.addEventListener?.('ended', () => fail('摄像头连接已中断，请重新开启或切换设备。'), { signal });
      }
      video.srcObject = stream;
      void refresh.current?.();
      await video.play();
      if (!isCurrent()) return;
      window.clearTimeout(timer);
      setStatus('active');
      onReady(video, isCurrent, signal);
    };
    try {
      await Promise.race([open(), cancelled]);
    } catch (error) {
      fail(cameraMessage(error));
    }
  }

  function selectDevice(id: string) {
    if (id === deviceId) return;
    const restart = !!session.current;
    stopCamera();
    setDeviceId(id);
    if (restart) void startCamera(id);
  }

  return {
    startCamera, stopCamera, cameraError, cameraPending: status === 'pending', cameraActive: status === 'active',
    devicePicker: { devices, deviceId, selectDevice },
  };
}
