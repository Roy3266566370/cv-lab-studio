import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { afterEach, expect, it, vi } from 'vitest';
import ChapterPage from '../ChapterPage';
import * as registry from '../../core/registry';

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

function setup() {
  vi.spyOn(console, 'error').mockImplementation(() => {});
  vi.spyOn(window, 'scrollTo').mockImplementation(() => {});
  let failed = true;
  const chapter = registry.getChapterById('ch2-basics')!;
  const [first, second] = chapter.entries;
  vi.spyOn(registry, 'getChapterById').mockReturnValue({
    ...chapter,
    entries: [
      { ...first, component: () => {
        if (failed) throw new Error('render failure');
        return <p>恢复成功</p>;
      } },
      { ...second, component: () => <p>其他实验正常</p> },
    ],
  });
  render(
    <MemoryRouter initialEntries={['/chapter/ch2-basics']}>
      <Routes>
        <Route path="/chapter/:chapterId" element={<ChapterPage />} />
        <Route path="/" element={<p>课程首页</p>} />
      </Routes>
    </MemoryRouter>,
  );
  return () => { failed = false; };
}

it('实验异常时保留章节导航，可原地重置实验', () => {
  const recover = setup();
  expect(screen.getByRole('navigation', { name: '实验章节导航' })).toBeTruthy();
  expect(screen.getByRole('alert')).toBeTruthy();
  recover();
  fireEvent.click(screen.getByRole('button', { name: '重置当前实验' }));
  expect(screen.getByText('恢复成功')).toBeTruthy();
});

it('切换实验时清除旧错误', () => {
  setup();
  fireEvent.click(screen.getAllByRole('tab')[1]);
  expect(screen.getByText('其他实验正常')).toBeTruthy();
  expect(screen.queryByRole('alert')).toBeNull();
});

it('可以从错误提示返回首页', () => {
  setup();
  fireEvent.click(screen.getByRole('link', { name: '返回首页' }));
  expect(screen.getByText('课程首页')).toBeTruthy();
});
