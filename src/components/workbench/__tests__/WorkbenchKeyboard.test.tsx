import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { AlgorithmWorkbench } from '../AlgorithmWorkbench';

afterEach(cleanup);

it('不占用浏览器导航、编辑或输入法按键，只有提供播放回调时才显示空格提示', () => {
  const props = {
    title: '示例', subtitle: '', engine: 'L1' as const, stageSlot: <input />,
    steps: ['一', '二'].map(id => ({ id, title: id, summary: id })),
    currentStep: 0, onStepChange: vi.fn(),
  };
  const { rerender } = render(<AlgorithmWorkbench {...props} />);
  expect(screen.getByTitle('键盘快捷键').textContent).not.toContain('Space');
  for (const flags of [{ altKey: true }, { ctrlKey: true }, { metaKey: true }, { shiftKey: true }, { isComposing: true }]) {
    expect(fireEvent.keyDown(window, { key: 'ArrowRight', ...flags })).toBe(true);
  }
  fireEvent.keyDown(screen.getByRole('textbox'), { key: 'ArrowRight' });
  expect(props.onStepChange).not.toHaveBeenCalled();
  fireEvent.keyDown(window, { key: 'ArrowRight' });
  expect(props.onStepChange).toHaveBeenCalledWith(1);
  const play = vi.fn();
  rerender(<AlgorithmWorkbench {...props} onTogglePlay={play} />);
  expect(screen.getByTitle('键盘快捷键').textContent).toContain('Space');
  fireEvent.keyDown(window, { key: ' ' });
  expect(play).toHaveBeenCalledTimes(1);
});
