import React, { Suspense } from 'react';
import { useParams, useSearchParams, Link, Navigate } from 'react-router-dom';
import { ArrowLeft, Info, Loader2 } from 'lucide-react';
import { getModuleById } from '../core/registry';

export const ModulePage: React.FC = () => {
  const { moduleId } = useParams<{ moduleId: string }>();
  const [searchParams, setSearchParams] = useSearchParams();

  const mod = moduleId ? getModuleById(moduleId) : undefined;
  if (!mod) {
    return <Navigate to="/" replace />;
  }

  const labParam = searchParams.get('lab');
  const activeLab = mod.labs.find((l) => l.id === labParam) ?? mod.labs[0];
  const ActiveComponent = activeLab.component;

  return (
    <div className="space-y-4">
      {/* 紧凑单行模块顶栏：描述收进悬浮气泡，释放首屏高度 */}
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
            title="返回知识总览"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
          </Link>
          <span
            className="mono rounded-full px-2 py-0.5 text-[11px] font-bold"
            style={{
              background: 'var(--accent-primary-soft)',
              color: 'var(--accent-primary)',
            }}
          >
            {mod.code} · {mod.chapter}
          </span>
          <h1 className="text-[15px] font-bold" style={{ color: 'var(--text-primary)' }}>
            {mod.title}
          </h1>
          <div className="group relative flex items-center">
            <button
              type="button"
              aria-label="查看模块说明"
              className="grid h-5 w-5 cursor-help place-items-center rounded-full border transition-colors hover:border-indigo-400"
              style={{ borderColor: 'var(--border-subtle)', color: 'var(--text-muted)' }}
            >
              <Info className="h-3 w-3" />
            </button>
            <div
              className="pointer-events-none absolute top-full left-0 z-30 mt-1.5 w-64 rounded-lg border px-3 py-2 text-[12px] leading-relaxed opacity-0 shadow-lg backdrop-blur-md transition-opacity duration-150 group-hover:opacity-100"
              style={{
                background: 'var(--bg-surface-solid)',
                borderColor: 'var(--border-subtle)',
                color: 'var(--text-secondary)',
              }}
            >
              {mod.description}
            </div>
          </div>
        </div>

        {/* 模块内算法胶囊切换 Tab */}
        {mod.labs.length > 1 && (
          <div
            className="flex flex-wrap items-center gap-1 rounded-full border p-0.5"
            role="tablist"
            aria-label="实验算法切换"
            style={{
              background: 'var(--bg-surface-alt)',
              borderColor: 'var(--border-subtle)',
            }}
          >
            {mod.labs.map((lab, idx) => {
              const isSelected = lab.id === activeLab.id;
              return (
                <button
                  key={lab.id}
                  type="button"
                  role="tab"
                  aria-selected={isSelected}
                  onClick={() => setSearchParams({ lab: lab.id })}
                  className="flex cursor-pointer items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold transition-all"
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
                  <span>{lab.title}</span>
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
        <ActiveComponent key={activeLab.id} />
      </Suspense>
    </div>
  );
};

export default ModulePage;
