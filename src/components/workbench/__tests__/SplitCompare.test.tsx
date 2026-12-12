import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { SplitCompare } from '../SplitCompare';

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

function pointer(target: Element, type: string, clientX: number, pointerId = 1) {
  fireEvent(target, Object.assign(new MouseEvent(type, { bubbles: true, clientX }), { pointerId }));
}

function renderComparison() {
  const { container } = render(<SplitCompare leftUrl="/before.png" rightUrl="/after.png" />);
  const surface = container.firstElementChild!;
  vi.spyOn(surface, 'getBoundingClientRect').mockReturnValue(new DOMRect(100, 0, 400, 250));
  return surface;
}

it('只从手柄开始拖动，保持按下位置的偏移，松开后停止跟随', () => {
  const surface = renderComparison();
  Object.assign(surface, { setPointerCapture: vi.fn() });
  const leftImage = screen.getByRole('img', { name: '处理前 / 基准' });
  const rightImage = screen.getByRole('img', { name: '处理后 / 增强' });

  pointer(rightImage, 'pointerdown', 450);
  pointer(rightImage, 'pointerup', 450);
  expect(leftImage.parentElement?.style.clipPath).toBe('inset(0 50% 0 0)');

  const handle = screen.getByRole('slider', { name: '图像对比滑块' });
  Object.assign(handle, { setPointerCapture: vi.fn() });
  pointer(handle, 'pointerdown', 308);
  expect(handle.getAttribute('aria-valuenow')).toBe('50');
  pointer(handle, 'pointermove', 408, 2);
  expect(handle.getAttribute('aria-valuenow')).toBe('50');
  pointer(handle, 'pointermove', 368);
  expect(handle.getAttribute('aria-valuenow')).toBe('65');
  expect(leftImage.parentElement?.style.clipPath).toBe('inset(0 35% 0 0)');

  pointer(handle, 'pointermove', 540);
  expect(handle.getAttribute('aria-valuenow')).toBe('96');
  pointer(handle, 'pointerup', 540);
  pointer(handle, 'pointermove', 210);
  expect(handle.getAttribute('aria-valuenow')).toBe('96');
});

it.each(['pointercancel', 'lostpointercapture'])('收到 %s 后结束拖动，并可以重新按住手柄', (eventType) => {
  renderComparison();
  const handle = screen.getByRole('slider', { name: '图像对比滑块' });
  Object.assign(handle, { setPointerCapture: vi.fn() });

  pointer(handle, 'pointerdown', 300);
  pointer(handle, 'pointermove', 260);
  expect(handle.getAttribute('aria-valuenow')).toBe('40');
  pointer(handle, eventType, 260);
  pointer(handle, 'pointermove', 300);
  expect(handle.getAttribute('aria-valuenow')).toBe('40');

  pointer(handle, 'pointerdown', 260, 2);
  pointer(handle, 'pointermove', 300, 2);
  expect(handle.getAttribute('aria-valuenow')).toBe('50');
});

it('支持方向键和首尾键，避免方向键同时切换实验步骤', () => {
  renderComparison();
  const handle = screen.getByRole('slider', { name: '图像对比滑块' });
  expect(handle.tabIndex).toBe(0);
  expect(fireEvent.keyDown(handle, { key: 'ArrowRight' })).toBe(false);
  expect(handle.getAttribute('aria-valuenow')).toBe('51');
  fireEvent.keyDown(handle, { key: 'Home' });
  expect(handle.getAttribute('aria-valuenow')).toBe('4');
  fireEvent.keyDown(handle, { key: 'End' });
  expect(handle.getAttribute('aria-valuenow')).toBe('96');
});
