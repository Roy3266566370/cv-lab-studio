import React, { Suspense, useEffect } from 'react';
import { useParams, useSearchParams, Link, Navigate } from 'react-router-dom';
import { ArrowLeft, Info, Loader2 } from 'lucide-react';
import { getChapterById } from '../core/registry';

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
      <Suspense
        fallback={
          <div className="spectral-card flex min-h-[380px] items-center justify-center gap-2.5 p-8 text-sm">
            <Loader2 className="h-5 w-5 animate-spin" style={{ color: 'var(--accent-primary)' }} />
            <span style={{ color: 'var(--text-secondary)' }}>正在初始化算法过程解剖台…</span>
          </div>
        }
      >
        <ActiveComponent key={`${chapter.id}:${activeEntry.entryId}`} initialView={activeEntry.initialView} focusMode={activeEntry.focusMode} />
      </Suspense>
    </div>
  );
};

export default ChapterPage;
