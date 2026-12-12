import { useCallback, useLayoutEffect, useRef, useState } from 'react';

export const IMAGE_TYPES = ['image/jpeg', 'image/png', 'image/webp', 'image/gif', 'image/bmp', 'image/avif'];
export const IMAGE_LIMITS = '支持 JPG、PNG、WebP、GIF、BMP、AVIF，最大 10 MB、1600 万像素，单边不超过 8192 像素。';

// URL 由使用图片的实验持有，临时隐藏工具栏时仍可重新加载当前图片。
export function useLocalImage() {
  const current = useRef<string | null>(null);
  const pending = useRef<HTMLImageElement | null>(null);
  const [error, setError] = useState('');

  const cancel = useCallback(() => {
    const image = pending.current;
    if (!image) return;
    pending.current = null;
    image.onload = image.onerror = null;
    URL.revokeObjectURL(image.src);
    image.removeAttribute('src');
  }, []);

  const release = useCallback(() => {
    cancel();
    if (current.current) URL.revokeObjectURL(current.current);
    current.current = null;
  }, [cancel]);

  useLayoutEffect(() => release, [release]);

  const clear = useCallback(() => {
    release();
    setError('');
  }, [release]);

  function select(file: File, onReady: (url: string, image: HTMLImageElement) => void) {
    cancel();
    if (!IMAGE_TYPES.includes(file.type)) return setError('不支持该图片类型。' + IMAGE_LIMITS);
    if (!file.size) return setError('图片文件为空，请重新选择。');
    if (file.size > 10 * 1024 * 1024) return setError('图片超过 10 MB，请压缩后重试。');
    setError('');
    const image = new Image();
    const fail = (message: string) => {
      if (pending.current !== image) return;
      cancel();
      setError(message);
    };
    const decodeError = () => fail('图片解码失败，请检查文件是否损坏或更换图片。');
    image.onerror = decodeError;
    image.onload = async () => {
      if (pending.current !== image) return;
      const { naturalWidth: w, naturalHeight: h } = image;
      if (!w || !h) return decodeError();
      if (w * h > 16_000_000 || Math.max(w, h) > 8192) {
        return fail('图片尺寸过大，请缩小至 1600 万像素以内，单边不超过 8192 像素。');
      }
      try {
        await image.decode();
      } catch {
        return decodeError();
      }
      if (pending.current !== image) return;
      pending.current = null;
      image.onload = image.onerror = null;
      // 新图片验证通过后才替换旧图，失败时原图仍可用。
      release();
      current.current = image.src;
      onReady(image.src, image);
    };
    pending.current = image;
    try {
      image.src = URL.createObjectURL(file);
    } catch {
      fail('无法打开本地图片，请重新选择。');
    }
  }

  return { select, clear, error };
}
