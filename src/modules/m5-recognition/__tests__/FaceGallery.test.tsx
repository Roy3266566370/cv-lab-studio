import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { loadImageElement } from '../../../core/assetLoader';
import { GALLERY_STORAGE_KEY, serializeGallery } from '../../../core/algorithms/faceSystemEngine';
import FaceLiveSystemLab from '../FaceLiveSystemLab';

vi.mock('../../../core/assetLoader', async importOriginal => ({
  ...await importOriginal<typeof import('../../../core/assetLoader')>(),
  loadImageElement: vi.fn(),
}));

vi.mock('../../../core/algorithms/faceSystemEngine', async importOriginal => ({
  ...await importOriginal<typeof import('../../../core/algorithms/faceSystemEngine')>(),
  loadFaceModels: async () => ({ backend: 'cpu' }),
  detectAndEmbedFaces: async () => ({ faces: [], elapsedMs: 1 }),
}));

const saved = serializeGallery([{
  id: 'sample', name: '测试用户', samples: [{
    id: 'one', thumbnailDataUrl: '', descriptor: Array(128).fill(0.2), createdAt: 1,
  }],
}]);

beforeEach(() => {
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null);
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {});
  vi.mocked(loadImageElement).mockResolvedValue(new Image());
  localStorage.setItem(GALLERY_STORAGE_KEY, saved);
});

afterEach(() => {
  cleanup();
  localStorage.removeItem(GALLERY_STORAGE_KEY);
  vi.restoreAllMocks();
  vi.clearAllMocks();
});

it('预设未检出人脸和文件读取失败都保留原底库', async () => {
  const view = render(<FaceLiveSystemLab />);
  await act(async () => {});
  fireEvent.click(screen.getByText('恢复预设'));
  expect(await screen.findByText(/未检测到预设人脸，原底库已保留/)).toBeTruthy();
  fireEvent.change(view.container.querySelector('input[accept="application/json"]')!, {
    target: { files: [{ text: async () => { throw new Error('read error'); } }] },
  });
  expect(await screen.findByText(/读取文件失败，原底库已保留/)).toBeTruthy();
  expect(screen.getByText('测试用户')).toBeTruthy();
  expect(localStorage.getItem(GALLERY_STORAGE_KEY)).toBe(saved);
});

it('迟到的导入不能覆盖删除操作，删除最后一人后刷新保持为空', async () => {
  const view = render(<FaceLiveSystemLab />);
  const late = Promise.withResolvers<string>();
  fireEvent.change(view.container.querySelector('input[accept="application/json"]')!, {
    target: { files: [{ text: () => late.promise }] },
  });
  fireEvent.click(screen.getByTitle('删除该身份'));
  await act(async () => late.resolve(saved));
  expect(localStorage.getItem(GALLERY_STORAGE_KEY)).toBe(serializeGallery([]));
  view.unmount();
  await act(async () => { render(<FaceLiveSystemLab />); });
  expect(screen.getByText(/底库为空/)).toBeTruthy();
  expect(loadImageElement).not.toHaveBeenCalledWith('data/m5-face/hopkins_ref.jpg');
});

it('本地底库损坏时保留原始记录，避免自动写入预设', async () => {
  localStorage.setItem(GALLERY_STORAGE_KEY, '{"identities":[');
  await act(async () => { render(<FaceLiveSystemLab />); });
  expect(screen.getByText(/无法读取本地底库/)).toBeTruthy();
  expect(loadImageElement).not.toHaveBeenCalledWith('data/m5-face/hopkins_ref.jpg');
  expect(localStorage.getItem(GALLERY_STORAGE_KEY)).toBe('{"identities":[');
});

it('浏览器存储不可写时提示导出，原有持久化数据仍可用', async () => {
  render(<FaceLiveSystemLab />);
  vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => { throw new Error('quota'); });
  fireEvent.click(screen.getByTitle('删除该身份'));
  expect(await screen.findByRole('alert')).toBeTruthy();
  expect(screen.getByText(/离开前导出备份/)).toBeTruthy();
  expect(localStorage.getItem(GALLERY_STORAGE_KEY)).toBe(saved);
});
