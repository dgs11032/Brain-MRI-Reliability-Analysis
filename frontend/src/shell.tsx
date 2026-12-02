import { useState, type ReactNode } from 'react';
import { Button, Icon, StatusPill } from './components';
import { useApp } from './store';
import type { PageId } from './types';

const navigation: Array<{ id: PageId; label: string; icon: 'overview' | 'scan' | 'flask' | 'uncertainty' | 'chart' | 'layers' | 'book'; path: string }> = [
  { id: 'overview', label: 'Overview', icon: 'overview', path: '/' },
  { id: 'workspace', label: 'MRI Workspace', icon: 'scan', path: '/workspace' },
  { id: 'robustness', label: 'Robustness Lab', icon: 'flask', path: '/robustness' },
  { id: 'uncertainty', label: 'Uncertainty Explorer', icon: 'uncertainty', path: '/uncertainty' },
  { id: 'research', label: 'Research Analytics', icon: 'chart', path: '/research' },
  { id: 'cases', label: 'Case Atlas', icon: 'layers', path: '/cases' },
  { id: 'methodology', label: 'Methodology', icon: 'book', path: '/methodology' },
];

const titles: Record<PageId, { title: string; subtitle: string }> = {
  overview: { title: 'Overview', subtitle: 'Project summary & key findings' },
  workspace: { title: 'MRI Workspace', subtitle: 'Interactive segmentation and analysis' },
  robustness: { title: 'Robustness Lab', subtitle: 'Explore controlled image-quality stress tests' },
  uncertainty: { title: 'Uncertainty Explorer', subtitle: 'Inspect predictive ambiguity and reliability' },
  research: { title: 'Research Analytics', subtitle: 'Evidence from the Phase 12–14 evaluation bundles' },
  cases: { title: 'Case Atlas', subtitle: 'Browse approved Test cases and failure patterns' },
  methodology: { title: 'Methodology', subtitle: 'Protocol, provenance, and research limits' },
};

export function AppShell({ page, navigate, children }: { page: PageId; navigate: (path: string) => void; children: ReactNode }) {
  const [collapsed, setCollapsed] = useState(false);
  const { health, model, selectedSampleId, backendStatus, backendError } = useApp();
  const current = titles[page];
  const connection = backendStatus === 'error' ? 'error' : health?.status === 'ok' ? 'online' : backendStatus === 'loading' ? 'pending' : 'degraded';
  const connectionLabel = connection === 'online' ? 'Backend connected' : connection === 'pending' ? 'Connecting' : connection === 'error' ? 'Backend unavailable' : 'Backend degraded';

  const pathWithSample = (path: string) => {
    if (!selectedSampleId) return path;
    const query = new URLSearchParams({ sample: selectedSampleId });
    return `${path}${path.includes('?') ? '&' : '?'}${query.toString()}`;
  };

  return <div className={`app-shell ${collapsed ? 'sidebar-collapsed' : ''}`}>
    <aside className="sidebar">
      <div className="brand-block"><div className="brand-symbol"><Icon name="brain" size={20} /></div><div className="brand-copy"><strong>NeuroScope AI</strong><span>Research Platform</span></div><button className="collapse-button" type="button" onClick={() => setCollapsed((value) => !value)} aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}><Icon name="chevron" size={13} className={collapsed ? 'chevron-rotated' : ''} /></button></div>
      <nav className="side-nav" aria-label="Primary navigation">{navigation.map((item) => <button type="button" key={item.id} className={`nav-item ${page === item.id ? 'is-active' : ''}`} onClick={() => navigate(pathWithSample(item.path))} title={collapsed ? item.label : undefined}><Icon name={item.icon} size={17} /><span>{item.label}</span></button>)}</nav>
      <div className="sidebar-bottom">
        <div className="model-lock"><div className="lock-row"><Icon name="shield" size={15} /><span>Fixed model</span></div><strong>{model?.model_id || 'S06'}</strong><small>{model?.architecture === 'resnet34_unet' ? 'ResNet34 U-Net' : model?.architecture || 'Artifact status pending'}</small></div>
        <div className="lock-facts"><div><span>Threshold</span><strong className="tabular">{model?.threshold?.toFixed(2) || '0.50'}</strong></div><div><span>Scope</span><strong>Research only</strong></div></div>
        <div className="sidebar-connection"><StatusPill status={connection} label={connectionLabel} />{backendError && <small>{backendError}</small>}</div>
      </div>
    </aside>
    <div className="main-frame">
      <header className="topbar"><div className="breadcrumb"><span>NeuroScope AI</span><Icon name="chevron" size={12} /><strong>{current.title}</strong></div><div className="topbar-meta"><span className="sample-context">{selectedSampleId ? `Sample ${selectedSampleId}` : 'No sample selected'}</span><StatusPill status={connection} label={connectionLabel} /><span className="research-badge">Research use only</span><Button tone="ghost" icon="help" ariaLabel="Research use information" /></div></header>
      <main className="main-content"><div className="page-topline"><div><p className="eyebrow">{page === 'overview' ? 'NEUROSCOPE AI' : 'RESEARCH WORKSPACE'}</p><h1>{current.title}</h1><p>{current.subtitle}</p></div><div className="page-topline-actions">{model && <span className="model-badge"><Icon name="shield" size={14} />{model.model_id} · {model.architecture === 'resnet34_unet' ? 'ResNet34 U-Net' : model.architecture}</span>}</div></div>{children}</main>
      <footer className="app-footer"><span>Research and Educational Use Only</span><span>Predictive entropy is a deterministic ambiguity proxy, not clinical confidence.</span></footer>
    </div>
  </div>;
}

export { navigation, titles };
