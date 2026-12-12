import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { SamplePicker, useSampleImage } from '../SamplePicker';

const sample = { id: 'preset', url: 'sample.png', label: '内置图片' };

function Lab({ hidden = false }) {
  const { selectedSample, pickerProps } = useSampleImage(sample);
  return <>
    <output>{selectedSample.url}</output>
    {!hidden && <SamplePicker samples={[sample]} {...pickerProps} />}
  </>;
}

function setup() {
  const images: HTMLImageElement[] = [];
  const revoke = vi.fn();
  const create = vi.fn(() => 'blob:sample-' + images.length);
  vi.stubGlobal('URL', class extends URL {
    static createObjectURL = create;
    static revokeObjectURL = revoke;
  });
  vi.stubGlobal('Image', function () {
    const image = document.createElement('img');
    Object.defineProperties(image, { naturalWidth: { value: 200, configurable: true }, naturalHeight: { value: 100 } });
    image.decode = vi.fn().mockResolvedValue(undefined);
    images.push(image);
    return image;
  });
  const view = render(<Lab />);
  function select(type = 'image/png', size = 20) {
    const file = new File(['img'], 'photo.png', { type });
    Object.defineProperty(file, 'size', { value: size });
    fireEvent.change(screen.getByLabelText('选择本地图片'), { target: { files: [file] } });
  }
  return { images, revoke, create, select, view };
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

it('拒绝无效类型、空文件和超限图片，不创建 URL', () => {
  const { select, create } = setup();
  select('text/plain');
  expect(screen.getByRole('alert').textContent).toContain('类型');
  select('image/jpeg', 0);
  expect(screen.getByRole('alert').textContent).toContain('为空');
  select('image/jpeg', 15 * 1024 * 1024);
  expect(screen.getByRole('alert').textContent).toContain('10 MB');
  expect(create).not.toHaveBeenCalled();
});

it('解码失败与超大尺寸时释放新 URL，保留上一张可用图片', async () => {
  const { select, images, revoke } = setup();
  select();
  await act(async () => { fireEvent.load(images[0]); });
  select();
  vi.mocked(images[1].decode).mockRejectedValue(new Error('bad file'));
  await act(async () => { fireEvent.load(images[1]); });
  expect(screen.getByRole('alert').textContent).toContain('解码失败');
  select();
  Object.defineProperty(images[2], 'naturalWidth', { value: 9000 });
  fireEvent.load(images[2]);
  expect(screen.getByRole('alert').textContent).toContain('尺寸过大');
  expect(images[2].decode).not.toHaveBeenCalled();
  expect(revoke.mock.calls).toEqual([['blob:sample-2'], ['blob:sample-3']]);
  expect(screen.getByText('blob:sample-1')).toBeTruthy();
});

it('连续选择、临时隐藏工具栏、切换样图和卸载时按归属释放 URL', async () => {
  const { select, images, revoke, view } = setup();
  const pending = Promise.withResolvers<void>();
  select();
  vi.mocked(images[0].decode).mockReturnValue(pending.promise);
  fireEvent.load(images[0]);
  select();
  await act(async () => { fireEvent.load(images[1]); });
  await act(async () => pending.resolve());
  view.rerender(<Lab hidden />);
  expect(screen.getByText('blob:sample-2')).toBeTruthy();
  expect(revoke.mock.calls).toEqual([['blob:sample-1']]);
  view.rerender(<Lab />);
  select();
  await act(async () => { fireEvent.load(images[2]); });
  fireEvent.click(screen.getByText('内置图片'));
  expect(screen.getByText('sample.png')).toBeTruthy();
  select();
  view.unmount();
  expect(revoke.mock.calls).toEqual([1, 2, 3, 4].map(i => ['blob:sample-' + i]));
});
