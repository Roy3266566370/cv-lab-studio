import { useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { ArrowRight, Search, X } from 'lucide-react';
import { useLocation, useNavigate } from 'react-router-dom';
import { searchExperiments } from '../../core/experimentSearch';

export function ExperimentSearch() {
  const [open, setOpen] = useState(false);
  const location = useLocation();

  useEffect(() => {
    function shortcut(event: KeyboardEvent) {
      if (event.isComposing || event.altKey || !(event.ctrlKey || event.metaKey) || event.key.toLowerCase() !== 'k') return;
      event.preventDefault();
      if (!event.repeat) setOpen(value => !value);
    }
    window.addEventListener('keydown', shortcut, true);
    return () => window.removeEventListener('keydown', shortcut, true);
  }, []);

  useEffect(() => setOpen(false), [location.key]);

  return (
    <>
      <button type="button" aria-label="搜索实验" aria-haspopup="dialog" aria-expanded={open}
        aria-keyshortcuts="Control+k Meta+k" title="搜索实验 (Ctrl+K / ⌘K)"
        onClick={() => setOpen(true)}
        className="flex cursor-pointer items-center gap-1.5 rounded-full border border-indigo-200 bg-white px-2.5 py-1.5 text-xs font-semibold text-indigo-700 hover:bg-indigo-50">
        <Search className="h-4 w-4" />
        <span className="hidden xl:inline">搜索</span>
        <kbd className="hidden text-[11px] text-slate-500 xl:inline">Ctrl K</kbd>
      </button>
      {open && <SearchDialog close={() => setOpen(false)} />}
    </>
  );
}

function SearchDialog({ close }: { close: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const input = useRef<HTMLInputElement>(null);
  const list = useRef<HTMLUListElement>(null);
  const listId = useId();
  const navigate = useNavigate();
  const [query, setQuery] = useState('');
  const [active, setActive] = useState(0);
  const results = useMemo(() => searchExperiments(query), [query]);

  useLayoutEffect(() => {
    const element = dialog.current!;
    element.showModal();
    input.current?.focus();
    return () => element.close();
  }, []);

  useEffect(() => {
    list.current?.children[active]?.scrollIntoView?.({ block: 'nearest' });
  }, [active, results]);

  function jump(path: string) {
    close();
    navigate(path);
  }

  return (
    <dialog ref={dialog} aria-label="快速跳转实验" onCancel={close}
      onClick={event => { if (event.target === event.currentTarget) close(); }}
      onKeyDown={event => {
        event.stopPropagation();
        if (event.nativeEvent.isComposing || event.keyCode === 229) return;
        if (event.key === 'Escape') {
          event.preventDefault();
          close();
        }
      }}
      className="fixed inset-x-0 top-[10dvh] mx-auto my-0 w-[min(640px,94vw)] overflow-hidden rounded-2xl border border-slate-200 bg-white p-0 text-slate-900 shadow-2xl backdrop:bg-slate-950/30 backdrop:backdrop-blur-sm">
      <div className="flex max-h-[80dvh] flex-col">
        <div className="flex shrink-0 items-center gap-3 border-b border-slate-200 px-4 py-3">
          <Search className="h-5 w-5 shrink-0 text-indigo-600" />
          <input ref={input} role="combobox" aria-label="搜索章节、算法、关键词或公式"
            aria-autocomplete="list" aria-expanded="true" aria-controls={listId}
            aria-activedescendant={results.length ? `${listId}-${active}` : undefined}
            className="min-w-0 flex-1 bg-transparent text-base outline-none placeholder:text-slate-400"
            placeholder="搜索章节、算法、关键词或公式" autoComplete="off"
            value={query} onChange={event => { setQuery(event.target.value); setActive(0); }}
            onKeyDown={event => {
              if (event.nativeEvent.isComposing || event.keyCode === 229 || !results.length) return;
              if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
                event.preventDefault();
                const step = event.key === 'ArrowDown' ? 1 : -1;
                setActive(i => (i + step + results.length) % results.length);
              } else if (event.key === 'Enter') {
                event.preventDefault();
                jump(results[active].path);
              }
            }}
          />
          <button type="button" aria-label="关闭搜索" onClick={close}
            className="cursor-pointer rounded-lg p-1.5 text-slate-500 hover:bg-slate-100">
            <X className="h-4 w-4" />
          </button>
        </div>
        <ul ref={list} role="listbox" id={listId} aria-label="实验结果"
          className="max-h-[52dvh] min-h-0 overflow-y-auto overscroll-contain p-2">
          {results.map(({ path, entry, chapter, hint }, index) => (
            <li key={path} role="option" id={`${listId}-${index}`} aria-selected={index === active}
              onClick={() => jump(path)}
              className={`flex cursor-pointer items-center gap-3 rounded-xl px-3 py-2.5 ${index === active ? 'bg-indigo-50 text-indigo-800' : 'hover:bg-slate-50'}`}>
              <span className="shrink-0 rounded-md border border-slate-200 bg-white px-2 py-1 text-center text-[11px] font-semibold text-slate-600">
                {chapter.code}<br />{chapter.shortTitle}
              </span>
              <div className="min-w-0 flex-1">
                <div className="text-sm font-semibold">{entry.title}</div>
                <div className="mt-0.5 truncate text-xs text-slate-500">{hint}</div>
              </div>
              {index === active && <ArrowRight className="h-4 w-4 shrink-0" />}
            </li>
          ))}
        </ul>
        {!results.length && <p className="px-4 pb-8 pt-4 text-center text-sm text-slate-500">没有匹配的实验，请换个关键词试试。</p>}
        <div className="flex shrink-0 justify-between border-t border-slate-100 bg-slate-50 px-4 py-3 text-xs text-slate-500">
          <span role="status">{results.length} 个实验</span>
          <span>↑ ↓ 选择　Enter 跳转　Esc 关闭</span>
        </div>
      </div>
    </dialog>
  );
}
