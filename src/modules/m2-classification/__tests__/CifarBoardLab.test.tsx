import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import asset from '../../../../public/data/m2-classify/cifar100.json';
import { CifarBoardLab } from '../CifarBoardLab';

vi.mock('../../../components/charts/MetricChart', () => ({ MetricChart: () => null }));

beforeEach(() => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: true, json: async () => asset }));
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

it('增加深度后普通网络的浅层梯度衰减，关闭捷径会更新数据流', async () => {
  await act(async () => { render(<CifarBoardLab />); });
  fireEvent.keyDown(window, { key: 'ArrowLeft' });
  fireEvent.keyDown(window, { key: 'ArrowLeft' });
  const depth = screen.getByRole('slider', { name: '网络深度 L' });
  const alpha = screen.getByRole('slider', { name: '单层梯度衰减系数 α' });
  const readout = screen.getByRole('group', { name: '第 1 层梯度' });
  fireEvent.change(alpha, { target: { value: '0.5' } });
  fireEvent.change(depth, { target: { value: '4' } });
  expect(within(readout).getByText('0.125')).toBeTruthy();
  fireEvent.change(depth, { target: { value: '34' } });
  expect(within(readout).getByText('1.16e-10')).toBeTruthy();
  fireEvent.click(screen.getByRole('switch', { name: '恒等捷径 +x' }));
  expect(screen.getByRole('img', { name: '普通网络反向梯度路径' })).toBeTruthy();
});

it('悬停预览张量详情，点击固定 R4 的投影和参数占比', async () => {
  await act(async () => { render(<CifarBoardLab />); });
  const r4 = screen.getByRole('button', { name: /探针 R4/ });
  fireEvent.mouseEnter(r4);
  expect(screen.getByText(/256×8×8 → 512×4×4/)).toBeTruthy();
  fireEvent.mouseLeave(r4);
  expect(screen.queryByText(/8,393,728 · 74\.81%/)).toBeNull();
  fireEvent.click(r4);
  expect(r4.getAttribute('aria-pressed')).toBe('true');
  expect(screen.getByText(/8,393,728 · 74\.81%/)).toBeTruthy();
});

it('回放按顶部倍速推进，手动选择里程碑时暂停', async () => {
  vi.useFakeTimers();
  await act(async () => { render(<CifarBoardLab />); });
  fireEvent.keyDown(window, { key: 'ArrowLeft' });
  const cursor = screen.getByRole<HTMLInputElement>('slider', { name: '200 轮训练过程游标' });
  fireEvent.click(screen.getByRole('button', { name: '2x' }));
  fireEvent.click(screen.getByRole('button', { name: '播放 200 轮训练回放' }));
  expect(cursor.value).toBe('0');
  act(() => { vi.advanceTimersByTime(40); });
  expect(cursor.value).toBe('1');
  fireEvent.click(screen.getByRole('button', { name: /第 60 轮学习率衰减/ }));
  expect(cursor.value).toBe('59');
  expect(cursor.getAttribute('aria-valuetext')).toBe('第 60 / 200 轮');
  act(() => { vi.advanceTimersByTime(1000); });
  expect(cursor.value).toBe('59');
});

it('筛选后自动选中可见样本，升温压低 Top-1 置信度', async () => {
  await act(async () => { render(<CifarBoardLab />); });
  fireEvent.click(screen.getByRole('button', { name: /仅看答错/ }));
  const sampleGrid = screen.getByRole('group', { name: '测试样本' });
  expect(within(sampleGrid).getAllByRole('button')).toHaveLength(8);
  expect(within(sampleGrid).getByRole('button', { pressed: true }).getAttribute('aria-label')).toContain('mountain');
  fireEvent.click(within(sampleGrid).getByRole('button', { name: /seal/ }));
  const diagnosis = screen.getByRole('region', { name: '测试样本诊断' });
  expect(within(diagnosis).getByText('otter (92.7%)')).toBeTruthy();
  fireEvent.change(screen.getByRole('slider', { name: 'Softmax 温度系数 T' }), { target: { value: '4' } });
  expect(within(diagnosis).getByText('otter (7.0%)')).toBeTruthy();
});
