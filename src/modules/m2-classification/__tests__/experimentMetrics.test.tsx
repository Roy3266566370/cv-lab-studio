import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import source from '../../../../public/data/m2-classify/cifar100.json';
import { CifarBoardLab } from '../CifarBoardLab';

vi.mock('../../../components/charts/MetricChart', () => ({ MetricChart: () => null }));

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

it('更换实验 JSON 后曲线说明、统计值与回放游标同步更新', async () => {
  const asset = {
    ...source, epochs: 9, bestEpoch: 8, history: source.history.slice(0, 9),
    samples: source.samples.slice(0, 3), testAccuracy: 0.6721, top5Accuracy: 0.8856, testLoss: 1.1111,
  };
  vi.stubGlobal('fetch', async () => ({ ok: true, json: async () => asset }));
  render(<CifarBoardLab />);
  expect(await screen.findByText(/Top-1 67.21% · Top-5 88.56% · Loss 1.1111/)).toBeTruthy();
  expect(screen.getByText(/完整 9 轮收敛曲线（标注第 8 轮/)).toBeTruthy();
  expect(document.body.textContent).toContain('3 张真实测试样本');
  fireEvent.keyDown(window, { key: 'ArrowLeft' });
  expect(screen.getByRole('slider', { name: '9 轮训练过程游标' }).getAttribute('aria-valuetext')).toBe('第 8 / 9 轮');
  expect(document.body.textContent).not.toContain('76.03%');
});
