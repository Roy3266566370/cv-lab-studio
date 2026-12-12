import { RenderErrorBoundary } from './components/RenderErrorBoundary';
import React, { Suspense, lazy } from 'react';
import { HashRouter, Routes, Route, Navigate, useLocation, useParams, useSearchParams } from 'react-router-dom';
import { Loader2 } from 'lucide-react';
import { TopNav } from './components/layout/TopNav';
import { PrismBackdrop } from './components/layout/PrismBackdrop';
import { resolveLegacyModuleRoute } from './core/registry';

const HomeAtlas = lazy(() => import('./pages/HomeAtlas'));
const ChapterPage = lazy(() => import('./pages/ChapterPage'));

function LegacyModuleRedirect() {
  const { moduleId } = useParams<{ moduleId: string }>();
  const [params] = useSearchParams();
  return <Navigate to={resolveLegacyModuleRoute(moduleId ?? '', params.get('lab'), params.get('view'))} replace />;
}

const AppShell: React.FC = () => {
  const location = useLocation();
  const isHome = location.pathname === '/';

  return (
    <div className="relative min-h-screen">
      {/* 进入具体算法解剖台后自动弱化镀膜光晕，避免干扰图像色彩观察 */}
      <PrismBackdrop dimmed={!isHome} />
      <TopNav />
      <main className="relative z-10 mx-auto max-w-[1360px] px-4 pb-16 pt-5 sm:px-6">
        <RenderErrorBoundary key={location.pathname}>
          <Suspense
            fallback={
              <div className="spectral-card flex min-h-[360px] items-center justify-center gap-2.5 p-8 text-sm">
                <Loader2 className="h-5 w-5 animate-spin" style={{ color: 'var(--accent-primary)' }} />
                <span style={{ color: 'var(--text-secondary)' }}>正在加载视觉工作台…</span>
              </div>
            }
          >
            <Routes>
              <Route path="/" element={<HomeAtlas />} />
              <Route path="/chapter/:chapterId" element={<ChapterPage />} />
              <Route path="/module/:moduleId" element={<LegacyModuleRedirect />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </Suspense>
        </RenderErrorBoundary>
      </main>
    </div>
  );
};

export const App: React.FC = () => {
  return (
    <HashRouter>
      <AppShell />
    </HashRouter>
  );
};

export default App;
