import React, { useMemo, useState } from 'react';
import { CheckCircle2, XCircle } from 'lucide-react';

export interface AuditFilterItem {
  id: string;
  label: string;
  status: 'kept' | 'rejected';
  /** 如 "IoU = 0.72" / "ratio = 0.89" / "dist = 1.24" */
  metricText: string;
  /** 如 "与 Box#1 重叠度超过阈值 0.45，被抑制" */
  reason: string;
}

export interface AuditFilterPanelProps {
  title: string;
  items: AuditFilterItem[];
  selectedId?: string | null;
  onSelect?: (id: string | null) => void;
  maxHeightClass?: string;
}

type FilterTab = 'all' | 'kept' | 'rejected';

export const AuditFilterPanel: React.FC<AuditFilterPanelProps> = ({
  title,
  items,
  selectedId,
  onSelect,
  maxHeightClass = 'max-h-64',
}) => {
  const [tab, setTab] = useState<FilterTab>('all');

  const counts = useMemo(() => {
    let kept = 0;
    let rejected = 0;
    for (const item of items) {
      if (item.status === 'kept') kept += 1;
      else rejected += 1;
    }
    return { all: items.length, kept, rejected };
  }, [items]);

  const visibleItems = useMemo(() => {
    if (tab === 'all') return items;
    return items.filter((item) => item.status === tab);
  }, [items, tab]);

  const tabs: Array<{ key: FilterTab; label: string; count: number }> = [
    { key: 'all', label: '全部', count: counts.all },
    { key: 'kept', label: '保留', count: counts.kept },
    { key: 'rejected', label: '淘汰', count: counts.rejected },
  ];

  return (
    <div
      className="flex flex-col rounded-xl border"
      style={{
        background: 'var(--bg-surface)',
        borderColor: 'var(--border-subtle)',
      }}
    >
      <div className="border-b px-3.5 py-2.5" style={{ borderColor: 'var(--border-subtle)' }}>
        <div className="text-xs font-bold" style={{ color: 'var(--text-primary)' }}>
          {title}
        </div>
      </div>

      {/* 筛选 Tab */}
      <div
        className="flex items-center gap-1 border-b px-3 py-2"
        style={{ borderColor: 'var(--border-subtle)' }}
      >
        {tabs.map((t) => {
          const active = tab === t.key;
          return (
            <button
              key={t.key}
              type="button"
              onClick={() => setTab(t.key)}
              className="flex cursor-pointer items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-semibold transition-all"
              style={
                active
                  ? {
                      borderColor: 'var(--accent-primary)',
                      background: 'var(--accent-primary-soft)',
                      color: 'var(--accent-primary)',
                    }
                  : {
                      borderColor: 'var(--border-subtle)',
                      background: 'var(--bg-surface)',
                      color: 'var(--text-secondary)',
                    }
              }
            >
              {t.label}
              <span
                className="mono rounded-full px-1.5 text-[10px]"
                style={
                  active
                    ? { background: 'var(--accent-primary)', color: '#fff' }
                    : { background: 'var(--bg-surface-alt)', color: 'var(--text-muted)' }
                }
              >
                {t.count}
              </span>
            </button>
          );
        })}
      </div>

      {/* 审计列表 */}
      <div className={`overflow-y-auto px-2 py-2 ${maxHeightClass}`}>
        {visibleItems.length === 0 ? (
          <div className="px-2 py-4 text-center text-[11px]" style={{ color: 'var(--text-muted)' }}>
            当前筛选条件下暂无候选样本
          </div>
        ) : (
          <ul className="space-y-1.5">
            {visibleItems.map((item) => {
              const selected = selectedId === item.id;
              const kept = item.status === 'kept';
              return (
                <li key={item.id}>
                  <button
                    type="button"
                    onClick={() => onSelect?.(selected ? null : item.id)}
                    className="w-full cursor-pointer rounded-lg border px-2.5 py-1.5 text-left transition-all"
                    style={
                      selected
                        ? {
                            borderColor: 'var(--accent-primary)',
                            background: 'var(--accent-primary-soft)',
                            boxShadow: '0 0 0 1px var(--border-strong)',
                          }
                        : {
                            borderColor: 'var(--border-subtle)',
                            background: 'var(--bg-surface)',
                          }
                    }
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span
                        className="flex items-center gap-1.5 text-xs font-semibold"
                        style={{ color: 'var(--text-primary)' }}
                      >
                        {kept ? (
                          <CheckCircle2 className="h-3.5 w-3.5" style={{ color: 'var(--sem-inlier)' }} />
                        ) : (
                          <XCircle className="h-3.5 w-3.5" style={{ color: 'var(--sem-outlier)' }} />
                        )}
                        {item.label}
                      </span>
                      <span
                        className="mono text-[10.5px] font-semibold"
                        style={{
                          color: kept ? 'var(--sem-inlier)' : 'var(--sem-outlier)',
                        }}
                      >
                        {item.metricText}
                      </span>
                    </div>
                    <div
                      className="mt-0.5 text-[11px] leading-snug"
                      style={{ color: 'var(--text-muted)' }}
                    >
                      {item.reason}
                    </div>
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </div>
    </div>
  );
};
