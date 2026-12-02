import { useEffect, useState } from 'react';
import { appHref, stripAppBase } from './api';
import { AppShell } from './shell';
import { useApp } from './store';
import {
  CaseAtlasPage,
  MethodologyPage,
  OverviewPage,
  ResearchPage,
  RobustnessPage,
  UncertaintyPage,
  WorkspacePage,
  pageLabels,
} from './pages';
import type { PageId } from './types';

function pageForPath(pathname: string): PageId {
  if (pathname === '/workspace') return 'workspace';
  if (pathname === '/robustness') return 'robustness';
  if (pathname === '/uncertainty') return 'uncertainty';
  if (pathname === '/research') return 'research';
  if (pathname === '/cases') return 'cases';
  if (pathname === '/methodology') return 'methodology';
  return 'overview';
}

function useLocation() {
  const [location, setLocation] = useState(() => `${stripAppBase(window.location.pathname)}${window.location.search}`);
  useEffect(() => {
    const onPopState = () => setLocation(`${stripAppBase(window.location.pathname)}${window.location.search}`);
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);
  const navigate = (path: string) => {
    window.history.pushState({}, '', appHref(path));
    setLocation(path);
    window.scrollTo({ top: 0, behavior: 'auto' });
  };
  return { location, navigate };
}

function Platform() {
  const { location, navigate } = useLocation();
  const { setSelectedSampleId } = useApp();
  const page = pageForPath(location.split('?')[0]);

  useEffect(() => {
    const sample = new URLSearchParams(window.location.search).get('sample');
    if (sample) setSelectedSampleId(sample);
  }, [location, setSelectedSampleId]);

  const props = { navigate };
  let content: JSX.Element;
  switch (page) {
    case 'workspace': content = <WorkspacePage {...props} />; break;
    case 'robustness': content = <RobustnessPage {...props} />; break;
    case 'uncertainty': content = <UncertaintyPage {...props} />; break;
    case 'research': content = <ResearchPage {...props} />; break;
    case 'cases': content = <CaseAtlasPage {...props} />; break;
    case 'methodology': content = <MethodologyPage />; break;
    default: content = <OverviewPage {...props} />;
  }
  return <AppShell page={page} navigate={navigate}>{content}</AppShell>;
}

export default function App() {
  return <Platform />;
}

export { pageLabels };
