import { useEffect, useState, type DependencyList } from 'react';
import { createSyntheticCalibrationImageData, loadImageAsImageData, loadJsonAsset } from '../../core/assetLoader';

// 依赖变化或重试时只重新加载对应资源，保留当前步骤、参数和其他已加载数据。
export function useLabResource<T>(
  label: string,
  load: (() => Promise<T>) | null,
  apply: (value: T) => void,
  dependencies: DependencyList,
  fallback?: () => T,
) {
  const [attempt, setAttempt] = useState(0);
  const [status, setStatus] = useState<'ok' | 'failed' | 'retrying'>('ok');
  useEffect(() => {
    if (!load) {
      setStatus('ok');
      return;
    }
    let current = true;
    load().then(value => {
      if (!current) return;
      apply(value);
      setStatus('ok');
    }, () => {
      if (!current) return;
      setStatus('failed');
      if (fallback) apply(fallback());
    });
    return () => { current = false; };
  }, [attempt, ...dependencies]);

  if (status === 'ok') return null;
  return (
    <div role="alert" className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-300 bg-amber-50 px-3 py-2 text-sm text-amber-950">
      <span className="min-w-0 break-all">{label}加载失败。{fallback
        ? '当前使用合成校准图，结果仅供演示。'
        : '相关实验数据暂不可用，请检查本地资源。'}</span>
      <button type="button" className="cursor-pointer rounded border border-amber-500 bg-white px-3 py-1 font-semibold"
        disabled={status === 'retrying'}
        onClick={() => { setStatus('retrying'); setAttempt(n => n + 1); }}>
        {status === 'retrying' ? '正在重新加载…' : '重新加载'}
      </button>
    </div>
  );
}

export function useLabImage(src: string | undefined, size: number, apply: (image: ImageData) => void) {
  const label = src?.startsWith('data:') || src?.startsWith('blob:') ? '上传图片' : `样图 ${src?.split('/').pop()} `;
  return useLabResource(label, src ? () => loadImageAsImageData(src, size) : null, apply, [src, size],
    () => createSyntheticCalibrationImageData(size, Math.round(size * 2 / 3)));
}

export function useLabJson<T>(path: string | undefined, apply: (data: T) => void) {
  return useLabResource(
    `实验数据 ${path?.split('/').pop() ?? ''} `,
    path ? () => loadJsonAsset<T>(path) : null,
    apply,
    [path],
  );
}
