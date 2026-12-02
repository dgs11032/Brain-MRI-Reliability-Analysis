import type { ReactNode } from 'react';
import type { InferenceResponse, LayerId, VisualizationAsset } from './types';

export type IconName =
  | 'brain'
  | 'overview'
  | 'scan'
  | 'flask'
  | 'chart'
  | 'uncertainty'
  | 'layers'
  | 'book'
  | 'settings'
  | 'help'
  | 'search'
  | 'upload'
  | 'play'
  | 'arrow'
  | 'info'
  | 'zoom-in'
  | 'zoom-out'
  | 'hand'
  | 'reset'
  | 'fullscreen'
  | 'download'
  | 'filter'
  | 'close'
  | 'external'
  | 'check'
  | 'warning'
  | 'database'
  | 'image'
  | 'refresh'
  | 'clock'
  | 'shield'
  | 'target'
  | 'sliders'
  | 'chevron'
  | 'menu';

const iconPaths: Record<IconName, string> = {
  brain: 'M9.5 3.5C7.6 1.5 4 2.7 4 5.4c-2.3.2-3.3 3.1-1.8 4.7-1.1 2 .4 4.3 2.6 4.3.2 2.7 3.7 3.5 5.2 1.4M14.5 3.5C16.4 1.5 20 2.7 20 5.4c2.3.2 3.3 3.1 1.8 4.7 1.1 2-.4 4.3-2.6 4.3-.2 2.7-3.7 3.5-5.2 1.4M12 3v17M7 7.5c1.3.2 2.1 1 2.3 2.2M17 7.5c-1.3.2-2.1 1-2.3 2.2M7 12.5c1.2-.1 2 .5 2.5 1.5M17 12.5c-1.2-.1-2 .5-2.5 1.5',
  overview: 'M3 11.5 12 4l9 7.5M5.5 10v9h13v-9M9 19v-5h6v5',
  scan: 'M4 4h5M4 4v5M20 4h-5M20 4v5M4 20h5M4 20v-5M20 20h-5M20 20v-5M8 12h8M12 8v8',
  flask: 'M9 3h6M10 3v5.4L4.8 18.1A1.2 1.2 0 0 0 5.8 20h12.4a1.2 1.2 0 0 0 1-1.9L14 8.4V3M7.1 16h9.8',
  chart: 'M4 19V5M4 19h16M8 15v-3M12 15V8M16 15V5',
  uncertainty: 'M4 17v-4M9 17V8M14 17V5M19 17v-7',
  layers: 'm12 3 8 4.5-8 4.5-8-4.5L12 3ZM4 12l8 4.5 8-4.5M4 16.5l8 4.5 8-4.5',
  book: 'M4 5.5A2.5 2.5 0 0 1 6.5 3H20v16H6.5A2.5 2.5 0 0 0 4 21V5.5ZM4 5.5V21M8 7h8M8 11h8',
  settings: 'M12 8.3a3.7 3.7 0 1 0 0 7.4 3.7 3.7 0 0 0 0-7.4ZM19.4 13.5a7.7 7.7 0 0 0 0-3l2-1.5-2-3.4-2.4 1a8 8 0 0 0-2.6-1.5L14.1 2h-4l-.4 3.1a8 8 0 0 0-2.6 1.5l-2.4-1-2 3.4 2 1.5a7.7 7.7 0 0 0 0 3l-2 1.5 2 3.4 2.4-1a8 8 0 0 0 2.6 1.5l.4 3.1h4l.4-3.1a8 8 0 0 0 2.6-1.5l2.4 1 2-3.4-2-1.5Z',
  help: 'M9.5 9a2.8 2.8 0 1 1 4.7 2.1c-1.1.8-2.2 1.3-2.2 3M12 18h.01M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18Z',
  search: 'm20 20-4.5-4.5M10.8 17a6.2 6.2 0 1 0 0-12.4 6.2 6.2 0 0 0 0 12.4Z',
  upload: 'M12 16V4M7 9l5-5 5 5M4 15v4h16v-4',
  play: 'm8 5 10 7-10 7V5Z',
  arrow: 'M4 12h15M14 6l6 6-6 6',
  info: 'M12 17v-5M12 8h.01M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18Z',
  'zoom-in': 'M11 17a6 6 0 1 0 0-12 6 6 0 0 0 0 12ZM16 16l4 4M11 8v6M8 11h6',
  'zoom-out': 'M11 17a6 6 0 1 0 0-12 6 6 0 0 0 0 12ZM16 16l4 4M8 11h6',
  hand: 'M7 11V6a1.5 1.5 0 0 1 3 0v4-6a1.5 1.5 0 0 1 3 0v6-5a1.5 1.5 0 0 1 3 0v6-3a1.5 1.5 0 0 1 3 0v4c0 5-2.8 8-7 8-3.1 0-5.6-1.5-7.4-4.7L5 14.5A2 2 0 0 1 7 11Z',
  reset: 'M4 12a8 8 0 1 0 2.3-5.7L4 8.5M4 4v4.5h4.5',
  fullscreen: 'M5 9V5h4M15 5h4v4M19 15v4h-4M9 19H5v-4',
  download: 'M12 3v12M7 10l5 5 5-5M5 20h14',
  filter: 'M4 5h16M7 12h10M10 19h4',
  close: 'm6 6 12 12M18 6 6 18',
  external: 'M14 4h6v6M20 4l-9 9M18 14v5H5V6h5',
  check: 'm5 12 4 4L19 6',
  warning: 'm12 4 9 16H3L12 4ZM12 10v4M12 17h.01',
  database: 'M4 6c0-1.7 3.6-3 8-3s8 1.3 8 3-3.6 3-8 3-8-1.3-8-3ZM4 6v6c0 1.7 3.6 3 8 3s8-1.3 8-3V6M4 12v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6',
  image: 'M4 5h16v14H4zM7 15l3-3 2 2 2-3 3 4M8 9h.01',
  refresh: 'M20 11a8 8 0 0 0-14.7-3L3 11M3 5v6h6M4 13a8 8 0 0 0 14.7 3L21 13M21 19v-6h-6',
  clock: 'M12 7v5l3 2M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18Z',
  shield: 'M12 3 19 6v5c0 4.5-2.8 8-7 10-4.2-2-7-5.5-7-10V6l7-3Z',
  target: 'M12 3v3M12 18v3M3 12h3M18 12h3M12 7a5 5 0 1 0 0 10 5 5 0 0 0 0-10Z',
  sliders: 'M4 6h16M4 12h16M4 18h16M8 4v4M15 10v4M10 16v4',
  chevron: 'm9 6 6 6-6 6',
  menu: 'M4 6h16M4 12h16M4 18h16',
};

export function Icon({ name, size = 16, strokeWidth = 1.7, className = '' }: { name: IconName; size?: number; strokeWidth?: number; className?: string }) {
  return (
    <svg className={`icon ${className}`} width={size} height={size} viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <path d={iconPaths[name]} stroke="currentColor" strokeWidth={strokeWidth} strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

export function Button({
  children,
  onClick,
  tone = 'secondary',
  icon,
  disabled = false,
  type = 'button',
  className = '',
  ariaLabel,
}: {
  children?: ReactNode;
  onClick?: () => void;
  tone?: 'primary' | 'secondary' | 'ghost' | 'danger';
  icon?: IconName;
  disabled?: boolean;
  type?: 'button' | 'submit';
  className?: string;
  ariaLabel?: string;
}) {
  return (
    <button type={type} className={`button button-${tone} ${className}`} onClick={onClick} disabled={disabled} aria-label={ariaLabel}>
      {icon && <Icon name={icon} size={15} />}
      {children && <span>{children}</span>}
    </button>
  );
}

export function Panel({ children, className = '', as = 'section' }: { children: ReactNode; className?: string; as?: 'section' | 'div' | 'article' }) {
  const Tag = as;
  return <Tag className={`panel ${className}`}>{children}</Tag>;
}

export function SectionHeading({ eyebrow, title, description, action }: { eyebrow?: string; title: string; description?: string; action?: ReactNode }) {
  return (
    <div className="section-heading">
      <div>
        {eyebrow && <p className="eyebrow">{eyebrow}</p>}
        <h2>{title}</h2>
        {description && <p className="section-description">{description}</p>}
      </div>
      {action && <div className="section-action">{action}</div>}
    </div>
  );
}

export function Metric({ label, value, detail, tone = 'neutral', icon }: { label: string; value: ReactNode; detail?: ReactNode; tone?: 'neutral' | 'positive' | 'warning' | 'negative'; icon?: IconName }) {
  return (
    <div className={`metric metric-${tone}`}>
      <div className="metric-label">{icon && <Icon name={icon} size={14} />}{label}</div>
      <div className="metric-value tabular">{value}</div>
      {detail && <div className="metric-detail">{detail}</div>}
    </div>
  );
}

export function StatusPill({ status, label }: { status: 'online' | 'degraded' | 'pending' | 'error' | 'neutral'; label: string }) {
  return <span className={`status-pill status-${status}`}><span className="status-dot" />{label}</span>;
}

export function StateBlock({ title, message, tone = 'neutral', action }: { title: string; message: string; tone?: 'neutral' | 'warning' | 'error'; action?: ReactNode }) {
  return <div className={`state-block state-${tone}`}><div className="state-mark"><Icon name={tone === 'error' ? 'warning' : tone === 'warning' ? 'info' : 'database'} size={17} /></div><div><strong>{title}</strong><p>{message}</p>{action && <div className="state-action">{action}</div>}</div></div>;
}

export function Spinner({ label = 'Loading' }: { label?: string }) {
  return <div className="spinner-wrap"><span className="spinner" />{label}</div>;
}

export function formatNumber(value: number | null | undefined, digits = 4): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return 'N/A';
  return value.toFixed(digits);
}

export function formatPercent(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return 'N/A';
  return `${(value * 100).toFixed(digits)}%`;
}

export function resolveAsset(assets: VisualizationAsset[] | undefined, kind: string): VisualizationAsset | undefined {
  return assets?.find((asset) => asset.kind === kind);
}

const layerDefinitions: Array<{ id: LayerId; label: string; asset: string; icon: IconName; needsGroundTruth?: boolean }> = [
  { id: 'original', label: 'Original', asset: 'original_mri', icon: 'image' },
  { id: 'segmentation', label: 'Segmentation', asset: 'original_segmentation_mask', icon: 'layers' },
  { id: 'overlay', label: 'Overlay', asset: 'original_segmentation_overlay', icon: 'scan' },
  { id: 'probability', label: 'Probability', asset: 'original_probability_map', icon: 'chart' },
  { id: 'uncertainty', label: 'Uncertainty', asset: 'original_uncertainty_map', icon: 'uncertainty' },
  { id: 'ground_truth', label: 'Ground Truth', asset: 'ground_truth_mask', icon: 'target', needsGroundTruth: true },
  { id: 'error_map', label: 'Error Map', asset: 'original_error_map', icon: 'warning', needsGroundTruth: true },
];

export function LayerSelector({ assets, selected, onChange, groundTruthAvailable = false }: { assets?: VisualizationAsset[]; selected: LayerId; onChange: (layer: LayerId) => void; groundTruthAvailable?: boolean }) {
  return <div className="layer-selector">{layerDefinitions.map((layer) => {
    const available = Boolean(resolveAsset(assets, layer.asset)) && (!layer.needsGroundTruth || groundTruthAvailable);
    return <button key={layer.id} type="button" className={`layer-button ${selected === layer.id ? 'is-selected' : ''}`} disabled={!available} onClick={() => onChange(layer.id)} title={!available ? 'This layer is not available for the current input' : layer.label}><Icon name={layer.icon} size={14} /><span>{layer.label}</span></button>;
  })}</div>;
}

function layerAssetName(layer: LayerId): string {
  return layerDefinitions.find((definition) => definition.id === layer)?.asset || 'original_mri';
}

export function LayerViewer({
  assets,
  layer = 'overlay',
  opacity = 1,
  groundTruthAvailable = false,
  className = '',
  showToolbar = true,
  label,
}: {
  assets?: VisualizationAsset[];
  layer?: LayerId;
  opacity?: number;
  groundTruthAvailable?: boolean;
  className?: string;
  showToolbar?: boolean;
  label?: string;
}) {
  const asset = resolveAsset(assets, layerAssetName(layer));
  return <div className={`layer-viewer ${className}`}>
    {showToolbar && <div className="viewer-toolbar"><span className="viewer-context">{label || layerDefinitions.find((item) => item.id === layer)?.label}</span><div className="viewer-tools"><Icon name="zoom-out" size={14} /><Icon name="zoom-in" size={14} /><Icon name="fullscreen" size={14} /></div></div>}
    <div className="viewer-canvas">
      {asset ? <img src={asset.data_url} alt={asset.description} style={{ opacity }} /> : <div className="viewer-empty"><Icon name={groundTruthAvailable ? 'image' : 'database'} size={25} /><span>{groundTruthAvailable ? 'Layer unavailable' : 'Awaiting approved inference'}</span></div>}
    </div>
    {asset?.value_range && <div className="viewer-range"><span>{asset.value_range[0].toFixed(2)}</span><span className="range-gradient" /><span>{asset.value_range[1].toFixed(2)}</span></div>}
  </div>;
}

export function ComparisonViewer({ response, layer, groundTruthAvailable }: { response: InferenceResponse; layer: LayerId; groundTruthAvailable: boolean }) {
  const modified = response.modified;
  const originalAsset = resolveAsset(response.assets, layerAssetName(layer));
  const modifiedAssetName = layerAssetName(layer).replace(/^original_/, 'modified_');
  const modifiedAsset = resolveAsset(response.assets, modifiedAssetName);
  return <div className="comparison-viewer">
    <div className="comparison-cell"><div className="comparison-label"><span>Original MRI</span><small>{response.original.sample_id}</small></div><LayerViewer assets={response.assets} layer={layer} groundTruthAvailable={groundTruthAvailable} showToolbar={false} className="comparison-layer" /></div>
    <div className="comparison-cell"><div className="comparison-label"><span>Modified MRI</span><small>{response.corruption?.display_name || 'Simulation pending'}</small></div><div className="layer-viewer comparison-layer"><div className="viewer-canvas">{modified && modifiedAsset ? <img src={modifiedAsset.data_url} alt={modifiedAsset.description} /> : <div className="viewer-empty"><Icon name="clock" size={24} /><span>Run simulation to compare</span></div>}</div>{modifiedAsset?.value_range && <div className="viewer-range"><span>{modifiedAsset.value_range[0].toFixed(2)}</span><span className="range-gradient" /><span>{modifiedAsset.value_range[1].toFixed(2)}</span></div>}</div></div>
    {!originalAsset && <span className="sr-only">Original visualization asset is not available.</span>}
  </div>;
}

export function Colorbar({ label, colors = 'heat' }: { label: string; colors?: 'heat' | 'entropy' }) {
  return <div className="colorbar"><span>{label}</span><div className={`colorbar-track colorbar-${colors}`} /><div className="colorbar-labels"><span>0.00</span><span>1.00</span></div></div>;
}

export function LineChart({ points, labels, color = '#9295D8', height = 180, min = 0, max = 1, yLabel }: { points: Array<number | null>; labels?: string[]; color?: string; height?: number; min?: number; max?: number; yLabel?: string }) {
  const width = 620;
  const padding = { left: 36, right: 16, top: 16, bottom: 28 };
  const usableWidth = width - padding.left - padding.right;
  const usableHeight = height - padding.top - padding.bottom;
  const valid = points.map((value, index) => ({ value, index })).filter((item): item is { value: number; index: number } => item.value !== null && Number.isFinite(item.value));
  const coordinate = (value: number, index: number) => `${padding.left + (points.length <= 1 ? usableWidth / 2 : (index / (points.length - 1)) * usableWidth)},${padding.top + usableHeight - ((value - min) / Math.max(max - min, 0.0001)) * usableHeight}`;
  const line = valid.map(({ value, index }) => coordinate(value, index)).join(' ');
  return <div className="chart-frame"><svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={yLabel || 'Research chart'} className="line-chart">
    <line x1={padding.left} y1={padding.top} x2={padding.left} y2={height - padding.bottom} className="chart-axis" /><line x1={padding.left} y1={height - padding.bottom} x2={width - padding.right} y2={height - padding.bottom} className="chart-axis" />
    {[0, 0.5, 1].map((fraction) => <g key={fraction}><line x1={padding.left} y1={padding.top + fraction * usableHeight} x2={width - padding.right} y2={padding.top + fraction * usableHeight} className="chart-grid" /><text x={padding.left - 8} y={padding.top + fraction * usableHeight + 4} textAnchor="end" className="chart-tick">{(max - fraction * (max - min)).toFixed(2)}</text></g>)}
    {line && <polyline points={line} fill="none" stroke={color} strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />}
    {valid.map(({ value, index }) => <circle key={`${index}-${value}`} cx={coordinate(value, index).split(',')[0]} cy={coordinate(value, index).split(',')[1]} r="3.5" fill={color}><title>{`${labels?.[index] || `Point ${index + 1}`}: ${value.toFixed(4)}`}</title></circle>)}
    {labels?.map((label, index) => <text key={label} x={padding.left + (points.length <= 1 ? usableWidth / 2 : (index / Math.max(points.length - 1, 1)) * usableWidth)} y={height - 8} textAnchor="middle" className="chart-tick">{label}</text>)}
  </svg></div>;
}

export function BarChart({ items, max = 1, color = '#7299BE', valueLabel = (value: number) => value.toFixed(3) }: { items: Array<{ label: string; value: number | null }>; max?: number; color?: string; valueLabel?: (value: number) => string }) {
  return <div className="bar-chart">{items.map((item) => <div className="bar-row" key={item.label} title={item.value === null ? `${item.label}: unavailable` : `${item.label}: ${valueLabel(item.value)}`}><div className="bar-name">{item.label}</div><div className="bar-track"><div className="bar-fill" style={{ width: item.value === null ? '0%' : `${Math.max(0, Math.min(100, (item.value / max) * 100))}%`, background: color }} /></div><div className="bar-value tabular">{item.value === null ? 'N/A' : valueLabel(item.value)}</div></div>)}</div>;
}

export function DataTable({ columns, rows, empty = 'No rows available.' }: { columns: Array<{ key: string; label: string; format?: (value: string, row: Record<string, string>) => ReactNode }>; rows: Array<Record<string, string>>; empty?: string }) {
  if (rows.length === 0) return <div className="table-empty">{empty}</div>;
  return <div className="data-table-wrap"><table className="data-table"><thead><tr>{columns.map((column) => <th key={column.key}>{column.label}</th>)}</tr></thead><tbody>{rows.map((row, index) => <tr key={`${row.sample_id || row.class_label || row.size_bin || index}-${index}`}>{columns.map((column) => <td key={column.key} className="tabular">{column.format ? column.format(row[column.key] || '', row) : row[column.key] || 'N/A'}</td>)}</tr>)}</tbody></table></div>;
}

export function AssetPreview({ src, alt, label }: { src?: string; alt: string; label: string }) {
  return <div className="asset-preview">{src ? <img src={src} alt={alt} loading="lazy" /> : <div className="asset-preview-empty"><Icon name="image" size={20} /><span>Artifact unavailable</span></div>}<span>{label}</span></div>;
}

export function joinClass(...values: Array<string | false | null | undefined>): string {
  return values.filter(Boolean).join(' ');
}

/** Decorative interface motif only. It is intentionally not an MRI or patient anatomy asset. */
export function EtherealBrain({ className = '' }: { className?: string }) {
  return <div className={`ethereal-brain ${className}`} aria-hidden="true">
    <span className="brain-aura brain-aura-one" />
    <span className="brain-aura brain-aura-two" />
    <svg viewBox="0 0 520 360" role="presentation">
      <defs>
        <linearGradient id="brain-shell" x1="0" x2="1" y1="0" y2="1">
          <stop offset="0" stopColor="#F3F1FC" stopOpacity=".84" />
          <stop offset=".45" stopColor="#C4B5F4" stopOpacity=".8" />
          <stop offset="1" stopColor="#9ED5EF" stopOpacity=".6" />
        </linearGradient>
        <linearGradient id="brain-core" x1="0" x2="1" y1="1" y2="0">
          <stop offset="0" stopColor="#A49AE8" stopOpacity=".18" />
          <stop offset="1" stopColor="#9ED5EF" stopOpacity=".42" />
        </linearGradient>
        <filter id="brain-soft-glow" x="-40%" y="-40%" width="180%" height="180%">
          <feGaussianBlur stdDeviation="7" result="blur" />
          <feMerge><feMergeNode in="blur" /><feMergeNode in="SourceGraphic" /></feMerge>
        </filter>
      </defs>
      <path className="brain-shell" d="M258 37c-29-26-70-24-91 4-34-10-66 14-66 48-34 7-49 47-28 73-25 28-8 70 26 76-5 35 31 60 62 45 17 35 63 34 84 4 23 29 67 27 85-7 32 14 67-11 61-46 33-14 39-57 12-79 15-33-10-70-45-68-15-36-65-43-100-25Z" fill="url(#brain-core)" stroke="url(#brain-shell)" strokeWidth="3" />
      <path className="brain-ridge" d="M190 52c25 14 21 36 2 47s-19 31 5 40 27 29 8 42-20 32 5 43M242 42c-16 20-11 36 10 48s20 32-3 46-20 32 7 44 23 27 2 42M302 49c-21 16-23 37-2 51s19 29-3 43-17 29 6 41 25 31 4 50M147 96c21 5 32 20 20 38s-4 32 22 37M342 95c-25 10-31 27-15 42s4 31-18 39" fill="none" stroke="url(#brain-shell)" strokeOpacity=".82" strokeWidth="3" strokeLinecap="round" filter="url(#brain-soft-glow)" />
      <path className="brain-circuit" d="M116 121h54l24-26h43M350 121h-47l-25-27h-35M125 188h50l22 26h45M347 188h-46l-25 27h-37M232 77v207M194 142h54M274 143h51" fill="none" stroke="#9ED5EF" strokeOpacity=".62" strokeWidth="1.5" strokeDasharray="2 8" />
      <g className="brain-nodes" fill="#F3F1FC">
        <circle cx="116" cy="121" r="4" /><circle cx="350" cy="121" r="4" /><circle cx="125" cy="188" r="4" /><circle cx="347" cy="188" r="4" /><circle cx="232" cy="77" r="4" /><circle cx="232" cy="284" r="4" /><circle cx="248" cy="142" r="3" /><circle cx="274" cy="143" r="3" />
      </g>
    </svg>
    <div className="brain-orbit brain-orbit-one" /><div className="brain-orbit brain-orbit-two" />
  </div>;
}
