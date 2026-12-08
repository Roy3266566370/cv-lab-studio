import React from 'react';
import { Link, useLocation } from 'react-router-dom';
import { Compass } from 'lucide-react';
import { MODULE_REGISTRY } from '../../core/registry';

export const TopNav: React.FC = () => {
  const location = useLocation();

  return (
    <header
      className="sticky top-0 z-50 border-b backdrop-blur-md transition-all"
      style={{
        background: 'var(--bg-glass)',
        borderColor: 'var(--border-subtle)',
      }}
    >
      <div
        className="h-[2px] w-full opacity-90"
        style={{ background: 'var(--accent-gradient)' }}
      />
      <div className="mx-auto flex max-w-[1360px] flex-wrap items-center justify-between gap-3 px-5 py-2.5">
        <Link to="/" className="flex items-center gap-3 no-underline">
          <div
            className="mono grid h-9 w-9 place-items-center text-sm font-bold text-white shadow-md"
            style={{
              borderRadius: 'var(--radius-inner)',
              background: 'var(--btn-gradient)',
            }}
          >
            CV
          </div>
          <div>
            <div
              className="text-[15px] font-bold tracking-tight"
              style={{ color: 'var(--text-primary)' }}
            >
              CV-Lab Studio
            </div>
            <div className="text-[11px]" style={{ color: 'var(--text-muted)' }}>
              计算机视觉算法过程可视化平台 · Spectral Glass
            </div>
          </div>
        </Link>

        <nav
          aria-label="课程模块导航"
          className="flex flex-wrap items-center gap-1 rounded-full border p-1"
          style={{
            background: 'var(--bg-surface-alt)',
            borderColor: 'var(--border-subtle)',
          }}
        >
          <Link
            to="/"
            className="flex items-center gap-1.5 rounded-full px-3 py-1.5 text-xs font-semibold no-underline transition-all"
            style={
              location.pathname === '/'
                ? {
                    background: 'var(--bg-surface-solid)',
                    color: 'var(--accent-primary)',
                    boxShadow: '0 2px 8px rgba(15, 23, 42, 0.08)',
                  }
                : { color: 'var(--text-secondary)' }
            }
          >
            <Compass className="h-3.5 w-3.5" />
            知识总览
          </Link>

          {MODULE_REGISTRY.map((mod) => {
            const active = location.pathname.startsWith(`/module/${mod.id}`);
            return (
              <Link
                key={mod.id}
                to={`/module/${mod.id}`}
                className="flex items-center gap-1.5 rounded-full px-3 py-1.5 text-xs font-semibold no-underline transition-all"
                style={
                  active
                    ? {
                        background: 'var(--bg-surface-solid)',
                        color: 'var(--accent-primary)',
                        boxShadow: '0 2px 8px rgba(15, 23, 42, 0.08)',
                      }
                    : { color: 'var(--text-secondary)' }
                }
              >
                <span className="mono text-[10.5px] opacity-75">{mod.code}</span>
                <span>{mod.shortTitle}</span>
              </Link>
            );
          })}
        </nav>
      </div>
    </header>
  );
};
