import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { CanvasViewport } from '../CanvasViewport';

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

function setup() {
  const frame = vi.fn().mockReturnValue(0);
  const cancel = vi.fn();
  vi.stubGlobal('requestAnimationFrame', frame);
  vi.stubGlobal('cancelAnimationFrame', cancel);
  const read = vi.fn(() => ({ data: new Uint8ClampedArray([21, 42, 63, 255]) }));
  const probe = vi.fn();
  const stage = (enabled: boolean) => (
    <CanvasViewport enableAutoCanvasProbe={enabled} onCanvasProbe={probe}>
      <canvas width={200} height={100} />
    </CanvasViewport>
  );
  const view = render(stage(true));
  const canvas = view.container.querySelector('canvas')!;
  vi.spyOn(canvas, 'getContext').mockReturnValue({ getImageData: read } as unknown as CanvasRenderingContext2D);
  vi.spyOn(canvas, 'getBoundingClientRect').mockReturnValue(new DOMRect(10, 10, 100, 50));
  const move = (x: number) => fireEvent.mouseMove(canvas, { clientX: x, clientY: 20 });
  return { view, move, frame, cancel, read, probe, stage, canvas };
}

it('一帧内只回读最后一个位置，按画布比例换算坐标', () => {
  const { move, frame, read, probe } = setup();
  move(11);
  move(34);
  expect(frame).toHaveBeenCalledTimes(1);
  expect(read).not.toHaveBeenCalled();
  act(() => frame.mock.calls[0][0]());
  expect(read).toHaveBeenCalledExactlyOnceWith(48, 20, 1, 1);
  expect(probe).toHaveBeenCalledTimes(1);
  expect(screen.getByText(/XY\(48, 20\)/)).toBeTruthy();
});

it('禁用、移出和卸载都会取消排队的回读', () => {
  const { view, stage, move, canvas, read, frame, cancel } = setup();
  move(15);
  fireEvent.mouseLeave(canvas.closest('div')!.parentElement!);
  expect(cancel).toHaveBeenCalledTimes(1);
  move(16);
  view.rerender(stage(false));
  expect(cancel).toHaveBeenCalledTimes(2);
  move(17);
  expect(frame).toHaveBeenCalledTimes(2);
  view.rerender(stage(true));
  move(18);
  view.unmount();
  expect(cancel).toHaveBeenCalledTimes(3);
  expect(read).not.toHaveBeenCalled();
});
