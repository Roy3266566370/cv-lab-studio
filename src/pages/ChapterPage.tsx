import { RenderErrorBoundary } from '../components/RenderErrorBoundary';
import React, { Suspense, useEffect } from 'react';
import { useParams, useSearchParams, Link, Navigate } from 'react-router-dom';
import { ArrowLeft, ArrowRight, Info, Loader2 } from 'lucide-react';
import { CHAPTER_REGISTRY, chapterPath, getChapterById } from '../core/registry';

const courseEntries = CHAPTER_REGISTRY.flatMap((chapter) =>
  chapter.entries.map((entry) => ({ chapter, entry })),
);

export const ChapterPage: React.FC = () => {
  const { chapterId } = useParams<{ chapterId: string }>();
  const [searchParams, setSearchParams] = useSearchParams();

  useEffect(() => {
    window.scrollTo({ top: 0, behavior: 'instant' });
  }, [chapterId, searchParams]);

  const chapter = chapterId ? getChapterById(chapterId) : undefined;
  if (!chapter) {
    return <Navigate to="/" replace />;
  }

  const entryParam = searchParams.get('entry');
  const activeEntry = chapter.entries.find((entry) => entry.entryId === entryParam) ?? chapter.entries[0];
  const ActiveComponent = activeEntry.component;
  const activeIndex = courseEntries.findIndex(({ chapter: owner, entry }) =>
    owner.id === chapter.id && entry.entryId === activeEntry.entryId,
  );
  const neighbors = [
    { destination: courseEntries[activeIndex - 1], label: '上一节', Icon: ArrowLeft, rel: 'prev' },
    { destination: courseEntries[activeIndex + 1], label: '下一节', Icon: ArrowRight, rel: 'next' },
  ];

  return (
    <div className="space-y-4">
      <div className="spectral-card flex flex-wrap items-center justify-between gap-x-3 gap-y-2 px-4 py-2">
        <div className="flex items-center gap-2.5">
          <Link
            to="/"
            className="grid h-7 w-7 place-items-center rounded-full border no-underline transition-colors hover:border-indigo-400"
            style={{
              background: 'var(--bg-surface-alt)',
              borderColor: 'var(--border-subtle)',
              color: 'var(--text-primary)',
            }}
            title="返回课件首页"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
          </Link>
          <span
            className="mono rounded-full px-2 py-0.5 text-[11px] font-bold"
            style={{
              background: `color-mix(in srgb, ${chapter.accent} 15%, white)`,
              color: `color-mix(in srgb, ${chapter.accent} 55%, #182337)`,
            }}
          >
            {chapter.code} · {chapter.chapterLabel}
          </span>
          <h1 className="text-[15px] font-bold" style={{ color: 'var(--text-primary)' }}>
            {chapter.title}
          </h1>
          <div className="group relative flex items-center">
            <button
              type="button"
              aria-label="查看章节说明"
              className="grid h-5 w-5 cursor-help place-items-center rounded-full border transition-colors hover:border-indigo-400"
              style={{ borderColor: 'var(--border-subtle)', color: 'var(--text-muted)' }}
            >
              <Info className="h-3 w-3" />
            </button>
            <div
              className="pointer-events-none absolute top-full right-0 z-30 mt-1.5 w-56 rounded-lg border px-3 py-2 text-[12px] leading-relaxed opacity-0 shadow-lg backdrop-blur-md transition-opacity duration-150 group-hover:opacity-100 group-focus-within:opacity-100 sm:right-auto sm:left-0 sm:w-64"
              style={{
                background: 'var(--bg-surface-solid)',
                borderColor: 'var(--border-subtle)',
                color: 'var(--text-secondary)',
              }}
            >
              {chapter.description}
            </div>
          </div>
        </div>

        {chapter.entries.length > 1 && (
          <div
            className="flex flex-wrap items-center gap-1 rounded-full border p-0.5"
            role="tablist"
            aria-label="实验算法切换"
            style={{
              background: 'var(--bg-surface-alt)',
              borderColor: 'var(--border-subtle)',
            }}
          >
            {chapter.entries.map((entry, idx) => {
              const isSelected = entry.entryId === activeEntry.entryId;
              return (
                <button
                  key={entry.entryId}
                  type="button"
                  role="tab"
                  aria-selected={isSelected}
                  title={entry.title}
                  onClick={() => {
                    if (!isSelected) setSearchParams({ entry: entry.entryId });
                  }}
                  className="flex cursor-pointer items-center gap-1.5 whitespace-nowrap rounded-full px-3 py-1 text-xs font-semibold transition-all"
                  style={
                    isSelected
                      ? {
                          background: 'var(--btn-gradient)',
                          color: '#FFFFFF',
                          boxShadow: '0 2px 10px rgba(79, 70, 229, 0.25)',
                        }
                      : { color: 'var(--text-secondary)' }
                  }
                >
                  <span className="mono text-[11px] opacity-80">{idx + 1}</span>
                  <span>{entry.tabTitle ?? entry.title}</span>
                </button>
              );
            })}
          </div>
        )}
      </div>

      {/* 挂载当前选中的算法解剖台 */}
      <RenderErrorBoundary key={`${chapter.id}:${activeEntry.entryId}`} experiment={activeEntry.title}>
        <Suspense
          fallback={
            <div className="spectral-card flex min-h-[380px] items-center justify-center gap-2.5 p-8 text-sm">
              <Loader2 className="h-5 w-5 animate-spin" style={{ color: 'var(--accent-primary)' }} />
              <span style={{ color: 'var(--text-secondary)' }}>正在初始化算法过程解剖台…</span>
            </div>
          }
        >
          <ActiveComponent initialView={activeEntry.initialView} focusMode={activeEntry.focusMode} />
        </Suspense>
      </RenderErrorBoundary>

      <nav aria-label="实验章节导航" className="grid grid-cols-2 gap-3">
        {neighbors.map(({ destination, label, Icon, rel }) => {
          if (!destination) return null;
          const next = rel === 'next';

          return (
            <Link
              key={rel}
              to={chapterPath(destination.chapter.id, destination.entry.entryId)}
              rel={rel}
              className={`spectral-card flex min-w-0 items-center gap-2 px-3 py-3 no-underline hover:border-indigo-400 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-indigo-600 sm:gap-3 sm:px-4 ${next ? 'col-start-2 flex-row-reverse text-right' : 'col-start-1'}`}
            >
              <Icon aria-hidden="true" className="h-4 w-4 shrink-0 text-[var(--accent-primary)]" />
              <span className="min-w-0">
                <span className="block text-xs font-semibold text-[var(--accent-primary)]">
                  {label}{destination.chapter.id !== chapter.id && ` · ${destination.chapter.code}`}
                </span>
                <span className="block break-words text-sm font-semibold text-[var(--text-primary)]">
                  {destination.entry.title}
                </span>
              </span>
            </Link>
          );
        })}
      </nav>
    </div>
  );
};

export default ChapterPage;
