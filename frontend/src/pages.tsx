import { useEffect, useMemo, useRef, useState, type ChangeEvent, type DragEvent, type ReactNode } from 'react';
import { apiUrl, getArtifactCsv, getArtifactJson } from './api';
import {
  AssetPreview,
  BarChart,
  Button,
  Colorbar,
  ComparisonViewer,
  DataTable,
  EtherealBrain,
  Icon,
  LayerSelector,
  LayerViewer,
  LineChart,
  Metric,
  Panel,
  SectionHeading,
  Spinner,
  StateBlock,
  formatNumber,
  formatPercent,
  resolveAsset,
} from './components';
import { useApp } from './store';
import type { CsvRow, InferenceResponse, LayerId, PageId, SampleSummary } from './types';

export interface PageProps {
  navigate: (path: string) => void;
}

function asNumber(value: unknown): number | null {
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  if (typeof value === 'string' && value.trim() !== '') {
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  }
  return null;
}

function nestedNumber(payload: unknown, paths: string[]): number | null {
  for (const path of paths) {
    let current: unknown = payload;
    for (const segment of path.split('.')) {
      if (!current || typeof current !== 'object') {
        current = undefined;
        break;
      }
      current = (current as Record<string, unknown>)[segment];
    }
    const value = asNumber(current);
    if (value !== null) return value;
  }
  return null;
}

function rowNumber(row: CsvRow | undefined, keys: string[]): number | null {
  if (!row) return null;
  for (const key of keys) {
    const value = asNumber(row[key]);
    if (value !== null) return value;
  }
  return null;
}

function displayClass(value: string | undefined): string {
  if (!value) return 'Unknown';
  return value.replace(/_tumor$/i, '').replace(/_/g, ' ').replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function artifactAvailable(artifacts: ReturnType<typeof useApp>['artifacts'], id: string): boolean {
  return artifacts.find((artifact) => artifact.artifact_id === id)?.available === true;
}

function ArtifactState({ artifactId, artifacts, loading, error, children }: { artifactId: string; artifacts: ReturnType<typeof useApp>['artifacts']; loading: boolean; error: string | null; children?: ReactNode }) {
  const artifact = artifacts.find((item) => item.artifact_id === artifactId);
  if (loading) return <div className="inline-state"><Spinner label={`Loading ${artifact?.phase || 'research'} artifact`} /></div>;
  if (error) return <StateBlock title="Artifact could not be loaded" message={error} tone="error" />;
  if (!artifact?.available) return <StateBlock title={`${artifact?.phase || 'Research'} artifact unavailable`} message={artifact?.error || 'Mount the validated research bundle to view measured results. No replacement values are generated.'} tone="warning" />;
  return <>{children}</>;
}

function NoInference({ navigate }: PageProps) {
  return <StateBlock title="No inference loaded" message="Select an approved Test sample or upload an image in MRI Workspace. The platform will not display placeholder MRI results." action={<Button tone="primary" icon="scan" onClick={() => navigate('/workspace')}>Open Workspace</Button>} />;
}

function metricValue(value: number | null, digits = 4): string {
  return value === null ? 'N/A' : formatNumber(value, digits);
}

export function OverviewPage({ navigate }: PageProps) {
  const { artifacts, originalInference, health, model } = useApp();
  const [summary, setSummary] = useState<Record<string, unknown> | null>(null);
  const [robustnessSummary, setRobustnessSummary] = useState<Record<string, unknown> | null>(null);
  const [loading, setLoading] = useState(false);
  const [artifactError, setArtifactError] = useState<string | null>(null);

  useEffect(() => {
    if (!artifactAvailable(artifacts, 'final_segmentation') && !artifactAvailable(artifacts, 'robustness')) return;
    let active = true;
    setLoading(true);
    setArtifactError(null);
    Promise.allSettled([
      artifactAvailable(artifacts, 'final_segmentation') ? getArtifactJson<Record<string, unknown>>('final_segmentation', 'final_test_summary.json') : Promise.resolve(null),
      artifactAvailable(artifacts, 'robustness') ? getArtifactJson<Record<string, unknown>>('robustness', 'robustness_summary.json') : Promise.resolve(null),
    ]).then(([finalResult, robustResult]) => {
      if (!active) return;
      if (finalResult.status === 'fulfilled') setSummary(finalResult.value);
      if (robustResult.status === 'fulfilled') setRobustnessSummary(robustResult.value);
      const rejected = [finalResult, robustResult].find((result) => result.status === 'rejected');
      if (rejected?.status === 'rejected') setArtifactError(rejected.reason instanceof Error ? rejected.reason.message : 'A research artifact could not be read.');
      setLoading(false);
    });
    return () => {
      active = false;
    };
  }, [artifacts]);

  const meanDice = nestedNumber(summary, ['overall_metrics.mean_dice', 'mean_dice']);
  const meanIou = nestedNumber(summary, ['overall_metrics.mean_iou', 'mean_iou']);
  const testImages = nestedNumber(summary, ['test_sample_count', 'overall_metrics.sample_count']);
  const robustnessConditions = nestedNumber(robustnessSummary, ['condition_count', 'robustness_conditions', 'total_conditions', 'evaluated_conditions']);
  const directCorruptedEvaluations = nestedNumber(robustnessSummary, ['evaluation_count', 'corrupted_image_evaluations', 'total_evaluations', 'paired_evaluation_count']);
  const corruptedEvaluations = directCorruptedEvaluations ?? (testImages !== null && robustnessConditions !== null ? testImages * robustnessConditions : null);
  const heroAsset = resolveAsset(originalInference?.assets, 'original_segmentation_overlay') || resolveAsset(originalInference?.assets, 'original_mri');
  const workflow: Array<{ title: string; body: string; icon: 'scan' | 'uncertainty' | 'shield'; path: string }> = [
    { title: 'Segmentation', body: 'Inspect the fixed S06 prediction against approved targets.', icon: 'scan', path: '/workspace' },
    { title: 'Uncertainty', body: 'Explore predictive ambiguity without clinical overclaiming.', icon: 'uncertainty', path: '/uncertainty' },
    { title: 'Robustness', body: 'Run deterministic image-quality stress tests and compare behavior.', icon: 'shield', path: '/robustness' },
  ];
  const findings = [
    { title: 'Final segmentation performance', phase: 'Phase 12', detail: meanDice === null ? 'Measured summary unavailable' : `Mean Dice ${formatNumber(meanDice, 4)} from the mounted Test artifact`, path: '/research?tab=performance' },
    { title: 'Predictive uncertainty and errors', phase: 'Phase 13', detail: artifactAvailable(artifacts, 'uncertainty') ? 'Reliability and error-detection bundle available' : 'Reliability bundle unavailable', path: '/research?tab=reliability' },
    { title: 'Gaussian Noise robustness', phase: 'Phase 14', detail: artifactAvailable(artifacts, 'robustness') ? 'Robustness bundle available for inspection' : 'Robustness bundle unavailable', path: '/research?tab=robustness' },
  ];

  return <div className="page-stack">
    <section className="overview-hero panel panel-flat"><div className="hero-copy"><p className="eyebrow">NEUROSCOPE AI</p><h2>Beyond Segmentation.<br /><span>Understanding AI Reliability.</span></h2><p className="hero-lede">Research platform for brain MRI segmentation, uncertainty exploration, and model robustness analysis.</p><div className="hero-actions"><Button tone="primary" icon="play" onClick={() => navigate('/workspace')}>Launch Workspace</Button><Button tone="secondary" icon="chart" onClick={() => navigate('/research')}>Explore Research</Button></div><div className="hero-note"><span className={`status-dot ${health?.status === 'ok' ? 'dot-positive' : 'dot-warning'}`} />{health?.status === 'ok' ? 'Backend is ready for approved inference' : 'Backend or research artifacts are not fully available'}</div></div><div className="hero-visual"><div className="hero-visual-top"><span>Selected research view</span><span>{originalInference ? originalInference.original.sample_id : 'No sample loaded'}</span></div>{heroAsset ? <img src={heroAsset.data_url} alt={heroAsset.description} /> : <div className="hero-visual-empty"><EtherealBrain /><div className="hero-illustration-label"><strong>Neural interface motif</strong><span>Decorative scientific illustration · not a clinical image</span></div></div>}<div className="hero-visual-footer"><div><span>Model</span><strong>{model?.model_id || 'S06'}</strong></div><div><span>Threshold</span><strong className="tabular">{model?.threshold?.toFixed(2) || '0.50'}</strong></div><div><span>Ground truth</span><strong>{originalInference?.original.ground_truth_available ? 'Available' : 'N/A'}</strong></div></div></div></section>

    <section className="metric-grid overview-metrics"><Metric label="Mean Dice" value={metricValue(meanDice)} detail="Phase 12 Test evaluation" tone="positive" icon="target" /><Metric label="Mean IoU" value={metricValue(meanIou)} detail="Phase 12 Test evaluation" icon="layers" /><Metric label="Test Images" value={testImages === null ? 'N/A' : testImages.toFixed(0)} detail="Approved Test split" icon="database" /><Metric label="Robustness Conditions" value={robustnessConditions === null ? 'N/A' : robustnessConditions.toFixed(0)} detail="Phase 14 artifact" tone="warning" icon="flask" /><Metric label="Corrupted Evaluations" value={corruptedEvaluations === null ? 'N/A' : corruptedEvaluations.toLocaleString()} detail="Measured paired evaluations" icon="chart" /></section>
    <ArtifactState artifactId="final_segmentation" artifacts={artifacts} loading={loading} error={artifactError}><div className="artifact-inline-note"><Icon name="check" size={14} /> Metrics above are read from immutable Phase 12–14 bundles. The platform does not recompute or optimize them.</div></ArtifactState>

    <section><SectionHeading eyebrow="RESEARCH FLOW" title="Segmentation → Uncertainty → Robustness" description="Follow the evidence from model output to reliability analysis." /><div className="workflow-grid">{workflow.map((item, index) => <button type="button" className="workflow-step" key={item.title} onClick={() => navigate(item.path)}><div className="workflow-icon"><Icon name={item.icon} size={19} /></div><div><strong>{item.title}</strong><p>{item.body}</p></div>{index < workflow.length - 1 && <Icon name="arrow" size={17} className="workflow-arrow" />}</button>)}</div></section>

    <section><SectionHeading eyebrow="FEATURED FINDINGS" title="Evidence, not decoration" description="Each finding links to the source phase and remains unavailable when its artifact is not mounted." /><div className="finding-grid">{findings.map((finding) => <button type="button" className="finding-row" key={finding.title} onClick={() => navigate(finding.path)}><div className="finding-marker"><Icon name="chart" size={16} /></div><div><span className="finding-phase">{finding.phase}</span><strong>{finding.title}</strong><p>{finding.detail}</p></div><Icon name="arrow" size={16} /></button>)}</div></section>
    <div className="limitations-strip"><Icon name="info" size={15} /><span>{model?.research_scope || 'Research and educational demonstration only; not a clinical diagnostic tool.'}</span></div>
  </div>;
}

function SampleThumb({ sample, selected, onClick }: { sample: SampleSummary; selected: boolean; onClick: () => void }) {
  const [failed, setFailed] = useState(false);
  return <button type="button" className={`sample-row ${selected ? 'is-selected' : ''}`} onClick={onClick}><div className="sample-thumb">{sample.image_available && !failed ? <img src={apiUrl(`/api/samples/${encodeURIComponent(sample.sample_id)}/image`)} alt="" loading="lazy" onError={() => setFailed(true)} /> : <Icon name="image" size={19} />}</div><div className="sample-row-copy"><strong>{sample.sample_id}</strong><div className="sample-row-meta"><span className="sample-class-badge">{displayClass(sample.class_label)}</span><span>{sample.width}×{sample.height}</span></div></div>{selected && <Icon name="check" size={15} className="sample-selected" />}</button>;
}

export function WorkspacePage({ navigate }: PageProps) {
  const { samples, sampleTotal, sampleLimit, samplesStatus, samplesError, loadSamples, selectedSampleId, setSelectedSampleId, setSourceType, uploadFile, setUploadFile, originalInference, inferenceStatus, inferenceError, runInference, selectedLayer, setSelectedLayer, overlayOpacity, setOverlayOpacity, clearResults } = useApp();
  const [sourceTab, setSourceTab] = useState<'dataset' | 'upload'>('dataset');
  const [search, setSearch] = useState('');
  const [classFilter, setClassFilter] = useState('all');
  const fileInput = useRef<HTMLInputElement | null>(null);
  const previewUrl = useMemo(() => uploadFile ? URL.createObjectURL(uploadFile) : '', [uploadFile]);
  useEffect(() => () => { if (previewUrl) URL.revokeObjectURL(previewUrl); }, [previewUrl]);
  useEffect(() => { void loadSamples(); }, [loadSamples]);

  const filteredSamples = useMemo(() => samples.filter((sample) => {
    const matchesSearch = !search || sample.sample_id.toLowerCase().includes(search.toLowerCase());
    const matchesClass = classFilter === 'all' || sample.class_label === classFilter;
    return matchesSearch && matchesClass;
  }), [classFilter, samples, search]);
  const selectedIndex = samples.findIndex((sample) => sample.sample_id === selectedSampleId);
  const currentSample = selectedIndex >= 0 ? samples[selectedIndex] : undefined;
  const groundTruth = originalInference?.original.ground_truth_metrics;

  const selectSample = (sample: SampleSummary) => {
    setSourceTab('dataset');
    setSourceType('dataset');
    setUploadFile(null);
    clearResults();
    setSelectedSampleId(sample.sample_id);
  };
  const chooseUpload = (file: File | undefined) => {
    if (!file) return;
    setSourceTab('upload');
    setUploadFile(file);
  };
  const onDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    chooseUpload(event.dataTransfer.files[0]);
  };
  const onFileChange = (event: ChangeEvent<HTMLInputElement>) => chooseUpload(event.target.files?.[0]);
  const moveSample = (direction: -1 | 1) => {
    if (samples.length === 0) return;
    const nextIndex = selectedIndex < 0 ? 0 : (selectedIndex + direction + samples.length) % samples.length;
    selectSample(samples[nextIndex]);
  };

  return <div className="workspace-layout">
    <aside className="workspace-source panel">
      <div className="panel-heading"><div><p className="eyebrow">IMAGE SOURCE</p><h3>Input</h3></div><span className="panel-count">{sampleTotal !== null ? `${samples.length} / ${sampleTotal}` : '—'}</span></div>
      <div className="source-tabs"><button type="button" className={sourceTab === 'dataset' ? 'is-active' : ''} onClick={() => setSourceTab('dataset')}><Icon name="database" size={14} />Dataset</button><button type="button" className={sourceTab === 'upload' ? 'is-active' : ''} onClick={() => setSourceTab('upload')}><Icon name="upload" size={14} />Upload</button></div>
      {sourceTab === 'dataset' ? <div className="source-dataset"><div className="source-select-line"><span>Test Dataset</span><small>{sampleTotal !== null ? `${samples.length} loaded of ${sampleTotal}` : 'Catalog count unavailable'}{sampleLimit ? ` · page limit ${sampleLimit}` : ''}</small></div><label className="search-field"><Icon name="search" size={14} /><input value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search sample ID" /></label><select className="select-control" value={classFilter} onChange={(event) => setClassFilter(event.target.value)}><option value="all">All tumor classes</option>{Array.from(new Set(samples.map((sample) => sample.class_label))).map((label) => <option key={label} value={label}>{displayClass(label)}</option>)}</select>{samplesStatus === 'loading' && <Spinner label="Loading samples" />}{samplesStatus === 'error' && <StateBlock title="Sample catalog unavailable" message={samplesError || 'The API did not return approved samples.'} tone="warning" action={<Button tone="ghost" icon="refresh" onClick={() => void loadSamples()}>Retry</Button>} />}{samplesStatus === 'success' && filteredSamples.length === 0 && <StateBlock title="No matching samples" message="Adjust the search or filter. The list contains only approved Test samples." />}{samplesStatus === 'success' && <div className="sample-list">{filteredSamples.map((sample) => <SampleThumb key={sample.sample_id} sample={sample} selected={sample.sample_id === selectedSampleId} onClick={() => selectSample(sample)} />)}</div>}<div className="sample-pager"><Button tone="ghost" icon="arrow" ariaLabel="Previous sample" onClick={() => moveSample(-1)} disabled={!samples.length} /><span>{currentSample ? `Loaded ${selectedIndex + 1} / ${samples.length}` : 'No selection'}</span><Button tone="ghost" icon="arrow" className="arrow-next" ariaLabel="Next sample" onClick={() => moveSample(1)} disabled={!samples.length} /></div></div> : <div className="upload-source"><div className="dropzone" onDragOver={(event) => event.preventDefault()} onDrop={onDrop} onClick={() => fileInput.current?.click()}><input ref={fileInput} type="file" accept=".png,.jpg,.jpeg,.tif,.tiff,.bmp,.webp" hidden onChange={onFileChange} /><Icon name="upload" size={22} /><strong>{uploadFile ? uploadFile.name : 'Drop an MRI image here'}</strong><span>{uploadFile ? `${(uploadFile.size / 1024 / 1024).toFixed(2)} MB selected` : 'or choose a file'}</span></div>{uploadFile && <div className="upload-preview"><img src={previewUrl} alt="Selected upload preview" /><div><span>Local preview only</span><strong>Not stored on the server</strong><Button tone="ghost" icon="close" onClick={() => setUploadFile(null)}>Remove</Button></div></div>}<p className="field-help">PNG, JPEG, TIFF, BMP, or WEBP. The backend applies the locked grayscale 256×256 preprocessing.</p></div>}
      <div className="source-run"><Button tone="primary" icon="play" className="run-button" disabled={inferenceStatus === 'loading' || (sourceTab === 'dataset' ? !selectedSampleId : !uploadFile)} onClick={() => void runInference()}>{inferenceStatus === 'loading' ? 'Running S06…' : 'Run Analysis'}</Button>{inferenceError && <p className="inline-error">{inferenceError}</p>}</div>
    </aside>

    <section className="workspace-center"><div className="viewer-panel panel"><div className="viewer-panel-heading"><div><p className="eyebrow">MRI VIEWER</p><h3>{originalInference?.original.sample_id || selectedSampleId || 'No sample selected'}</h3></div><div className="viewer-panel-actions"><Button tone="ghost" icon="download" ariaLabel="Download current layer" disabled={!originalInference} /><Button tone="ghost" icon="fullscreen" ariaLabel="Open fullscreen viewer" disabled={!originalInference} /></div></div><LayerSelector assets={originalInference?.assets} selected={selectedLayer} onChange={setSelectedLayer} groundTruthAvailable={Boolean(originalInference?.original.ground_truth_available)} /><LayerViewer assets={originalInference?.assets} layer={selectedLayer} opacity={overlayOpacity} groundTruthAvailable={Boolean(originalInference?.original.ground_truth_available)} className="workspace-viewer" label={selectedLayer === 'overlay' ? 'Segmentation overlay' : undefined} /><div className="viewer-controls"><div className="viewer-toolset"><button type="button" title="Zoom out"><Icon name="zoom-out" size={15} /></button><button type="button" title="Zoom in"><Icon name="zoom-in" size={15} /></button><button type="button" title="Pan"><Icon name="hand" size={15} /></button><button type="button" title="Reset view"><Icon name="reset" size={15} /></button></div><label className="opacity-control"><span>Overlay opacity</span><input type="range" min="0" max="1" step="0.05" value={overlayOpacity} onChange={(event) => setOverlayOpacity(Number(event.target.value))} /><strong className="tabular">{Math.round(overlayOpacity * 100)}%</strong></label></div></div><div className="comparison-strip panel"><div className="strip-heading"><span>COMPARISON STRIP</span><small>Click a layer to inspect it above</small></div><div className="strip-grid"><button type="button" onClick={() => setSelectedLayer('original')}><AssetPreview src={resolveAsset(originalInference?.assets, 'original_mri')?.data_url} alt="Original MRI" label="Original MRI" /></button><button type="button" onClick={() => setSelectedLayer('ground_truth')} disabled={!originalInference?.original.ground_truth_available}><AssetPreview src={resolveAsset(originalInference?.assets, 'ground_truth_mask')?.data_url} alt="Ground truth mask" label="Ground Truth" /></button><button type="button" onClick={() => setSelectedLayer('segmentation')}><AssetPreview src={resolveAsset(originalInference?.assets, 'original_segmentation_mask')?.data_url} alt="Prediction mask" label="Prediction" /></button><button type="button" onClick={() => setSelectedLayer('overlay')}><AssetPreview src={resolveAsset(originalInference?.assets, 'original_segmentation_overlay')?.data_url} alt="Segmentation overlay" label="Overlay" /></button><button type="button" onClick={() => setSelectedLayer('error_map')} disabled={!originalInference?.original.ground_truth_available}><AssetPreview src={resolveAsset(originalInference?.assets, 'original_error_map')?.data_url} alt="Error map" label="Error Map" /></button></div></div></section>

    <aside className="workspace-analysis panel"><div className="panel-heading"><div><p className="eyebrow">ANALYSIS RESULT</p><h3>{originalInference ? 'S06 prediction' : 'Awaiting inference'}</h3></div><span className={`analysis-state ${inferenceStatus}`}>{inferenceStatus === 'loading' ? 'Pending' : originalInference ? 'Ready' : 'Idle'}</span></div>{inferenceStatus === 'loading' && <div className="analysis-loading"><Spinner label="S06 inference pending" /><p>Previous results are cleared until this request returns.</p></div>}{!originalInference && inferenceStatus !== 'loading' && <div className="analysis-empty"><Icon name="chart" size={22} /><p>Select a source and run the fixed S06 model.</p></div>}{originalInference && <div className="analysis-content"><div className="model-summary"><span>Model</span><strong>S06 · ResNet34 U-Net</strong><small>Threshold {originalInference.threshold.toFixed(2)} · {String(originalInference.preprocessing?.image_resize ? '256×256 input' : 'locked preprocessing')}</small></div><div className="analysis-metrics"><Metric label="Predicted tumor pixels" value={originalInference.original.predicted_tumor_pixel_count.toLocaleString()} detail="pixel count" icon="target" /><Metric label="Predicted area ratio" value={formatPercent(originalInference.original.predicted_tumor_area_ratio)} detail="image area" icon="layers" /><Metric label="Whole-image entropy" value={formatNumber(originalInference.original.whole_image_entropy, 4)} detail="normalized binary entropy" tone="warning" icon="uncertainty" /><Metric label="Foreground entropy" value={originalInference.original.predicted_foreground_uncertainty_defined ? formatNumber(originalInference.original.predicted_foreground_uncertainty, 4) : 'N/A'} detail={originalInference.original.predicted_foreground_uncertainty_defined ? 'predicted region' : 'undefined region'} icon="uncertainty" /><Metric label="Boundary entropy" value={originalInference.original.predicted_boundary_uncertainty_defined ? formatNumber(originalInference.original.predicted_boundary_uncertainty, 4) : 'N/A'} detail={originalInference.original.predicted_boundary_uncertainty_defined ? 'predicted boundary' : 'undefined region'} icon="uncertainty" /><Metric label="Inference latency" value={`${(originalInference.original.inference_latency_seconds * 1000).toFixed(1)} ms`} detail={originalInference.original.device} icon="clock" /></div><div className="analysis-previews"><div><span>Probability</span>{resolveAsset(originalInference.assets, 'original_probability_map') ? <img src={resolveAsset(originalInference.assets, 'original_probability_map')?.data_url} alt="Probability map preview" /> : <small>N/A</small>}</div><div><span>Uncertainty</span>{resolveAsset(originalInference.assets, 'original_uncertainty_map') ? <img src={resolveAsset(originalInference.assets, 'original_uncertainty_map')?.data_url} alt="Predictive entropy preview" /> : <small>N/A</small>}</div></div>{groundTruth ? <div className="ground-truth-block"><div className="subheading"><span>Ground-truth metrics</span><small>Approved Test sample only</small></div><div className="compact-metrics"><Metric label="Dice" value={formatNumber(groundTruth.dice)} tone="positive" /><Metric label="IoU" value={formatNumber(groundTruth.iou)} /><Metric label="Boundary F1" value={formatNumber(groundTruth.boundary_f1)} /><Metric label="TP / FP / FN" value={`${groundTruth.tp_pixels} / ${groundTruth.fp_pixels} / ${groundTruth.fn_pixels}`} /></div></div> : <div className="no-ground-truth"><Icon name="info" size={14} /><span>Ground truth unavailable. Accuracy, Dice, IoU, and Error Map remain N/A for uploads.</span></div>}<div className="analysis-actions"><Button tone="primary" icon="flask" onClick={() => navigate('/robustness')}>Stress Test</Button><Button tone="secondary" icon="uncertainty" onClick={() => navigate('/uncertainty')}>Explore Uncertainty</Button><Button tone="ghost" icon="layers" onClick={() => navigate('/cases')}>View Case Details</Button></div></div>}</aside>
  </div>;
}

function ComparisonMetricsBlock({ response }: { response: InferenceResponse }) {
  const comparison = response.comparison;
  if (!comparison) return <StateBlock title="No comparison yet" message="Run a simulation to compare original and modified inference." />;
  const groundTruth = comparison.ground_truth_metrics;
  return <div className="comparison-metrics-block"><div className="comparison-metric-grid">{groundTruth ? <><Metric label="Dice" value={formatNumber(groundTruth.modified_dice)} detail={`${groundTruth.dice_drop >= 0 ? '↓' : '↑'} ${formatNumber(Math.abs(groundTruth.dice_drop), 4)} vs original`} tone={groundTruth.dice_drop > 0 ? 'negative' : 'positive'} /><Metric label="IoU" value={formatNumber(groundTruth.modified_iou)} detail={`${groundTruth.iou_drop >= 0 ? '↓' : '↑'} ${formatNumber(Math.abs(groundTruth.iou_drop), 4)} vs original`} tone={groundTruth.iou_drop > 0 ? 'negative' : 'positive'} /><Metric label="Boundary F1" value={formatNumber(groundTruth.modified_boundary_f1)} detail={`${groundTruth.boundary_f1_change >= 0 ? '↑' : '↓'} ${formatNumber(Math.abs(groundTruth.boundary_f1_change), 4)}`} tone={groundTruth.boundary_f1_change < 0 ? 'negative' : 'positive'} /></> : <><Metric label="Stability Dice" value={formatNumber(comparison.prediction_mask_dice)} detail="original ↔ modified mask" tone="positive" /><Metric label="Stability IoU" value={formatNumber(comparison.prediction_mask_iou)} detail="original ↔ modified mask" /><Metric label="Changed pixels" value={formatPercent(comparison.changed_pixel_fraction, 3)} detail="prediction difference" tone="warning" /></>}</div><div className="comparison-detail-list"><div><span>Predicted area change</span><strong className="tabular">{formatPercent(comparison.predicted_tumor_area_ratio_change, 3)}</strong></div><div><span>Probability map MAD</span><strong className="tabular">{formatNumber(comparison.probability_map_mean_absolute_difference, 5)}</strong></div><div><span>Entropy change</span><strong className="tabular">{formatNumber(comparison.whole_image_entropy_change, 5)}</strong></div><div><span>Inference latency</span><strong className="tabular">{(comparison.inference_latency_seconds * 1000).toFixed(1)} ms</strong></div></div></div>;
}

export function RobustnessPage({ navigate }: PageProps) {
  const { protocol, selectedSampleId, originalInference, modifiedInference, sourceType, uploadFile, currentCorruption, currentCorruptionValue, setCorruption, runRobustness, robustnessStatus, robustnessError, artifacts } = useApp();
  const definitions = protocol?.corruptions || [];
  const [corruption, setLocalCorruption] = useState(currentCorruption || definitions[0]?.corruption || '');
  const [value, setValue] = useState(currentCorruptionValue ?? definitions[0]?.slider.default ?? 0);
  const [live, setLive] = useState(false);
  const [populationRows, setPopulationRows] = useState<CsvRow[]>([]);
  const [populationStatus, setPopulationStatus] = useState<'idle' | 'loading' | 'success' | 'error'>('idle');
  const [populationError, setPopulationError] = useState<string | null>(null);
  const [compareLayer, setCompareLayer] = useState<LayerId>('overlay');
  const debounceRef = useRef<number | undefined>(undefined);
  const definition = definitions.find((item) => item.corruption === corruption) || definitions[0];

  useEffect(() => {
    if (!corruption && definition) setLocalCorruption(definition.corruption);
  }, [corruption, definition]);
  useEffect(() => {
    if (!definition) return;
    if (currentCorruption === definition.corruption && currentCorruptionValue !== null) setValue(currentCorruptionValue);
  }, [currentCorruption, currentCorruptionValue, definition]);
  useEffect(() => {
    if (!live || !definition || (!selectedSampleId && !uploadFile)) return;
    window.clearTimeout(debounceRef.current);
    debounceRef.current = window.setTimeout(() => { void runRobustness({ corruption, value }); }, 550);
    return () => window.clearTimeout(debounceRef.current);
  }, [corruption, definition, live, runRobustness, selectedSampleId, uploadFile, value]);
  useEffect(() => {
    if (!artifactAvailable(artifacts, 'robustness')) return;
    let active = true;
    setPopulationStatus('loading');
    setPopulationError(null);
    getArtifactCsv('robustness', 'corruption_severity_metrics.csv').then((rows) => { if (active) { setPopulationRows(rows); setPopulationStatus('success'); } }).catch((error) => { if (active) { setPopulationStatus('error'); setPopulationError(error instanceof Error ? error.message : 'Population artifact could not be read.'); } });
    return () => { active = false; };
  }, [artifacts]);

  const response = modifiedInference || originalInference;
  const pickDefinition = (next: string) => {
    const nextDefinition = definitions.find((item) => item.corruption === next);
    if (!nextDefinition) return;
    setLocalCorruption(next);
    setValue(nextDefinition.slider.default);
    setCorruption(next, nextDefinition.slider.default);
  };
  const applyValue = (next: number) => {
    setValue(next);
    setCorruption(corruption, next);
  };
  const run = () => { if (definition) void runRobustness({ corruption: definition.corruption, value }); };
  const populationPoints = definition ? definition.levels.map((level) => {
    const matching = populationRows.find((row) => {
      const name = row.corruption || row.corruption_name || row.condition;
      const severity = row.severity || row.severity_level || row.level;
      return (!name || name === definition.corruption || name === definition.display_name) && Number(severity) === definition.levels.indexOf(level) + 1;
    });
    return rowNumber(matching, ['mean_dice', 'corrupted_mean_dice', 'dice', 'test_mean_dice']);
  }) : [];

  return <div className="page-stack">
    <div className="robustness-context-bar"><div className="context-select"><span>Current sample</span><strong>{selectedSampleId || originalInference?.original.sample_id || (sourceType === 'upload' ? 'Upload' : 'None')}</strong></div><div className="context-select"><span>Severity preset</span><strong>{definition ? `Custom · ${value}` : 'Protocol pending'}</strong></div><div className="context-scope"><Icon name="info" size={14} />Synthetic stress test. It does not reproduce physical MRI acquisition artifacts.</div></div>
    <div className="robustness-layout"><aside className="robustness-controls panel"><SectionHeading eyebrow="CORRUPTION" title="Choose a condition" description="Ranges and study levels come from /api/corruptions." /><div className="corruption-list">{definitions.map((item) => <button type="button" key={item.corruption} className={`corruption-option ${item.corruption === corruption ? 'is-selected' : ''}`} onClick={() => pickDefinition(item.corruption)}><span className="radio-dot" /><span>{item.display_name}</span></button>)}</div>{definition && <div className="corruption-definition"><p>{definition.definition}</p><small>{definition.parameter} · {definition.unit}</small></div>}{definition && <><div className="control-label"><span>Parameter</span><strong className="tabular">{value}</strong></div><input className="range-input" type="range" min={definition.slider.minimum} max={definition.slider.maximum} step={definition.slider.step} value={value} onChange={(event) => applyValue(Number(event.target.value))} /><div className="range-endpoints"><span>{definition.slider.minimum}</span><span>{definition.slider.maximum}</span></div><div className="severity-presets"><span>Study severity</span><div>{definition.levels.map((level, index) => <button type="button" key={`${level}-${index}`} className={value === level ? 'is-active' : ''} onClick={() => applyValue(level)}>L{index + 1}</button>)}</div></div></>}<div className="robustness-control-actions"><label className="toggle-row"><input type="checkbox" checked={live} onChange={(event) => setLive(event.target.checked)} /><span className="toggle-ui" /><span>Live Analysis</span></label><Button tone="primary" icon="play" onClick={run} disabled={!definition || (!selectedSampleId && !uploadFile) || robustnessStatus === 'loading'}>{robustnessStatus === 'loading' ? 'Simulating…' : 'Run Simulation'}</Button><Button tone="ghost" icon="reset" onClick={() => definition && applyValue(definition.slider.default)}>Reset</Button></div>{robustnessError && <p className="inline-error">{robustnessError}</p>}{!selectedSampleId && !uploadFile && <p className="field-help">Choose a sample or upload an image in Workspace before simulating.</p>}</aside>

      <section className="robustness-main"><Panel className="robustness-comparison-panel"><div className="comparison-heading"><div><p className="eyebrow">MAIN COMPARISON</p><h3>{definition ? definition.display_name : 'Protocol unavailable'}</h3></div><span className="pending-tag">{robustnessStatus === 'loading' ? 'Inference pending' : response?.modified ? `Value ${response.corruption?.value}` : 'Awaiting simulation'}</span></div>{response ? <><div className="robustness-layer-tabs">{(['original', 'segmentation', 'overlay', 'probability', 'uncertainty'] as LayerId[]).map((layer) => <button type="button" key={layer} className={compareLayer === layer ? 'is-active' : ''} onClick={() => setCompareLayer(layer)}>{layer === 'original' ? 'MRI' : layer.charAt(0).toUpperCase() + layer.slice(1)}</button>)}<span>{response.corruption?.display_name || 'No modified result'}</span></div><ComparisonViewer response={response} layer={compareLayer} groundTruthAvailable={Boolean(response.original.ground_truth_available)} /><div className="robustness-layer-note"><span>Common layer: segmentation overlay</span><small>Both panels use the same 256×256 coordinate system.</small></div></> : <div className="large-empty"><Icon name="flask" size={32} /><strong>Run a real simulation</strong><span>The backend will apply one protocol-defined transform and run S06 again.</span></div>}</Panel><div className="robustness-bottom-grid"><Panel><div className="panel-heading"><div><p className="eyebrow">PERFORMANCE COMPARISON</p><h3>{response?.comparison?.ground_truth_available ? 'Ground-truth performance' : 'Prediction stability'}</h3></div><Icon name="chart" size={18} /></div>{response ? <ComparisonMetricsBlock response={response} /> : <StateBlock title="Metrics unavailable" message="Simulation results are kept separate from the clean prediction until the backend returns." />}</Panel><Panel><div className="panel-heading"><div><p className="eyebrow">DIFFERENCE ANALYSIS</p><h3>Prediction difference</h3></div><Icon name="warning" size={18} /></div>{response?.modified ? <div className="difference-analysis-grid"><div><img src={resolveAsset(response.assets, 'prediction_difference_map')?.data_url} alt="Prediction difference map" /><span>Prediction difference</span></div><div><div className="mini-map-pair"><img src={resolveAsset(response.assets, 'original_uncertainty_map')?.data_url} alt="Original entropy map" /><img src={resolveAsset(response.assets, 'modified_uncertainty_map')?.data_url} alt="Modified entropy map" /></div><span>Entropy maps</span></div><div><img src={resolveAsset(response.assets, 'boundary_uncertainty_overlay')?.data_url} alt="Boundary uncertainty" /><span>Boundary uncertainty</span></div><strong className="tabular">{formatPercent(response.comparison?.changed_pixel_fraction, 3)} changed</strong></div> : <StateBlock title="No difference map" message="A map appears after two real inference passes." />}</Panel></div><Panel className="population-panel"><SectionHeading eyebrow="POPULATION CONTEXT" title="Phase 14 Test-set evidence" description="This curve uses stored population measurements. Intermediate slider values are not interpolated." action={<Button tone="ghost" icon="external" onClick={() => navigate('/research?tab=robustness')}>View Full Study</Button>} />{populationStatus === 'loading' && <Spinner label="Loading robustness artifact" />}{populationStatus === 'error' && <StateBlock title="Population artifact unavailable" message={populationError || 'The stored robustness curve could not be read.'} tone="warning" />}{populationStatus === 'success' && <LineChart points={populationPoints} labels={definition?.levels.map((_, index) => `L${index + 1}`)} color="#65B8A6" yLabel="Mean Dice by study severity" />}{populationStatus === 'idle' && !artifactAvailable(artifacts, 'robustness') && <StateBlock title="Phase 14 bundle unavailable" message="Population context remains N/A until the validated robustness artifact is mounted." tone="warning" />}</Panel></section>
    </div>
  </div>;
}

export function UncertaintyPage({ navigate }: PageProps) {
  const { originalInference, selectedLayer, setSelectedLayer, overlayOpacity, setOverlayOpacity, artifacts } = useApp();
  const [boundaryHighlight, setBoundaryHighlight] = useState(false);
  const [summary, setSummary] = useState<Record<string, unknown> | null>(null);
  const [calibration, setCalibration] = useState<Record<string, unknown> | null>(null);
  const [riskCoverage, setRiskCoverage] = useState<Record<string, unknown> | null>(null);
  const [status, setStatus] = useState<'idle' | 'loading' | 'success' | 'error'>('idle');
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!artifactAvailable(artifacts, 'uncertainty')) return;
    let active = true;
    setStatus('loading');
    setError(null);
    Promise.allSettled([
      getArtifactJson<Record<string, unknown>>('uncertainty', 'uncertainty_summary.json'),
      getArtifactJson<Record<string, unknown>>('uncertainty', 'web_assets/calibration.json'),
      getArtifactJson<Record<string, unknown>>('uncertainty', 'web_assets/risk_coverage.json'),
    ]).then(([summaryResult, calibrationResult, riskResult]) => {
      if (!active) return;
      if (summaryResult.status === 'fulfilled') setSummary(summaryResult.value);
      if (calibrationResult.status === 'fulfilled') setCalibration(calibrationResult.value);
      if (riskResult.status === 'fulfilled') setRiskCoverage(riskResult.value);
      const rejected = [summaryResult, calibrationResult, riskResult].find((result) => result.status === 'rejected');
      if (rejected?.status === 'rejected') setError(rejected.reason instanceof Error ? rejected.reason.message : 'A reliability artifact could not be read.');
      setStatus(rejected ? 'error' : 'success');
    });
    return () => { active = false; };
  }, [artifacts]);

  const uncertainty = originalInference?.original;
  const boundaryAsset = resolveAsset(originalInference?.assets, 'original_boundary_uncertainty_overlay');
  const calibrationBins = Array.isArray(calibration?.bins) ? calibration.bins as Array<Record<string, unknown>> : [];
  const calibrationPoints = calibrationBins.map((bin) => asNumber(bin.empirical_rate ?? bin.accuracy ?? bin.observed_frequency));
  const riskRows = Array.isArray(riskCoverage?.rows) ? riskCoverage.rows as Array<Record<string, unknown>> : [];
  const riskPoints = riskRows.map((row) => asNumber(row.coverage ?? row.coverage_fraction) === null ? null : asNumber(row.risk ?? row.error_rate));

  return <div className="page-stack">
    <div className="uncertainty-context"><div><p className="eyebrow">CURRENT SAMPLE</p><strong>{uncertainty?.sample_id || 'No sample loaded'}</strong></div><div className="context-note"><Icon name="info" size={14} />Entropy is a normalized binary predictive-ambiguity proxy. It is not Bayesian uncertainty or clinically validated confidence.</div><Button tone="secondary" icon="scan" onClick={() => navigate('/workspace')}>Open Workspace</Button></div>
    {!originalInference ? <NoInference navigate={navigate} /> : <><div className="uncertainty-layout"><Panel className="uncertainty-viewer-panel"><div className="panel-heading"><div><p className="eyebrow">PREDICTIVE MAPS</p><h3>{uncertainty?.sample_id}</h3></div><span className="value-range-badge">Range 0.00–1.00</span></div><LayerSelector assets={originalInference.assets} selected={selectedLayer} onChange={setSelectedLayer} groundTruthAvailable={Boolean(uncertainty?.ground_truth_available)} /><div className="uncertainty-viewer-stack"><LayerViewer assets={originalInference.assets} layer={selectedLayer} opacity={overlayOpacity} groundTruthAvailable={Boolean(uncertainty?.ground_truth_available)} className="uncertainty-viewer" /><div className={`boundary-overlay ${boundaryHighlight && boundaryAsset ? 'is-visible' : ''}`}>{boundaryAsset && <img src={boundaryAsset.data_url} alt="Boundary uncertainty overlay" style={{ opacity: boundaryHighlight ? overlayOpacity : 0 }} />}</div></div><div className="uncertainty-viewer-footer"><Colorbar label={selectedLayer === 'probability' ? 'Foreground probability' : 'Predictive entropy'} colors={selectedLayer === 'uncertainty' ? 'entropy' : 'heat'} /><label className="toggle-row"><input type="checkbox" checked={boundaryHighlight} onChange={(event) => setBoundaryHighlight(event.target.checked)} disabled={!boundaryAsset} /><span className="toggle-ui" /><span>Boundary highlight</span></label><label className="opacity-control"><span>Opacity</span><input type="range" min="0" max="1" step="0.05" value={overlayOpacity} onChange={(event) => setOverlayOpacity(Number(event.target.value))} /><strong className="tabular">{Math.round(overlayOpacity * 100)}%</strong></label></div>{!boundaryAsset && <p className="field-help">Boundary overlay is not present in this response. The backend exposes it only when the approved visualization asset is available.</p>}</Panel><Panel className="uncertainty-analysis-panel"><div className="panel-heading"><div><p className="eyebrow">SAMPLE ANALYSIS</p><h3>Predictive ambiguity</h3></div><Icon name="uncertainty" size={18} /></div><div className="analysis-metrics"><Metric label="Whole-image entropy" value={formatNumber(uncertainty?.whole_image_entropy)} detail="normalized [0,1]" tone="warning" /><Metric label="Foreground entropy" value={uncertainty?.predicted_foreground_uncertainty_defined ? formatNumber(uncertainty.predicted_foreground_uncertainty) : 'N/A'} detail={uncertainty?.predicted_foreground_uncertainty_defined ? 'defined for prediction' : 'empty predicted region'} /><Metric label="Boundary entropy" value={uncertainty?.predicted_boundary_uncertainty_defined ? formatNumber(uncertainty.predicted_boundary_uncertainty) : 'N/A'} detail={uncertainty?.predicted_boundary_uncertainty_defined ? 'defined for boundary' : 'empty boundary region'} /><Metric label="High-uncertainty fraction" value={formatPercent(nestedNumber(summary, ['overall_uncertainty.high_uncertainty_pixel_fraction']))} detail="Phase 13 only when artifact is available" /><Metric label="Ground truth" value={uncertainty?.ground_truth_available ? 'Available' : 'N/A'} detail={uncertainty?.ground_truth_available ? 'approved Test sample' : 'upload or target unavailable'} /></div><div className="uncertainty-interpretation"><Icon name="info" size={15} /><p>Use entropy to locate ambiguous model output. It does not certify clinical confidence, and image-level summaries can be influenced by background pixels.</p></div></Panel></div><section><SectionHeading eyebrow="POPULATION RELIABILITY" title="Phase 13 evidence" description="Population-level calibration and risk-coverage results are separated from the current MRI." /><ArtifactState artifactId="uncertainty" artifacts={artifacts} loading={status === 'loading'} error={error}><div className="research-chart-grid"><Panel><div className="panel-heading"><div><p className="eyebrow">CALIBRATION</p><h3>Reliability diagram</h3></div><span className="chart-source">Phase 13</span></div><LineChart points={calibrationPoints} labels={calibrationBins.map((_, index) => `${index + 1}`)} color="#9295D8" yLabel="Observed frequency" /><div className="chart-caption">Stored calibration bins. No Test calibration fitting or probability correction was performed.</div></Panel><Panel><div className="panel-heading"><div><p className="eyebrow">RISK / COVERAGE</p><h3>Risk-coverage curve</h3></div><span className="chart-source">Phase 13</span></div><LineChart points={riskPoints} labels={riskRows.map((_, index) => `${index + 1}`)} color="#65B8A6" yLabel="Risk" /><div className="chart-caption">Risk is shown only when the validated web asset returns a defined value.</div></Panel></div></ArtifactState></section></>}
  </div>;
}

const researchTabs: Array<{ id: string; label: string; icon: 'target' | 'layers' | 'scan' | 'uncertainty' | 'flask' | 'warning' }> = [
  { id: 'performance', label: 'Performance', icon: 'target' },
  { id: 'experiments', label: 'Model Experiments', icon: 'layers' },
  { id: 'tumor', label: 'Tumor Analysis', icon: 'scan' },
  { id: 'reliability', label: 'Reliability', icon: 'uncertainty' },
  { id: 'robustness', label: 'Robustness', icon: 'flask' },
  { id: 'failures', label: 'Failure Analysis', icon: 'warning' },
];

function ResearchPerformance({ summary, classRows, sizeRows, bootstrapRows }: { summary: Record<string, unknown> | null; classRows: CsvRow[]; sizeRows: CsvRow[]; bootstrapRows: CsvRow[] }) {
  const overall = (summary?.overall_metrics || {}) as Record<string, unknown>;
  const metrics = [
    { label: 'Dice', value: nestedNumber(overall, ['mean_dice']) },
    { label: 'IoU', value: nestedNumber(overall, ['mean_iou']) },
    { label: 'Precision', value: nestedNumber(overall, ['precision', 'mean_precision']) },
    { label: 'Recall', value: nestedNumber(overall, ['recall', 'mean_recall']) },
    { label: 'Boundary F1', value: nestedNumber(overall, ['mean_boundary_f1']) },
  ];
  const classChart = classRows.map((row) => ({ label: displayClass(row.class_label), value: rowNumber(row, ['mean_dice', 'dice']) }));
  const sizeChart = sizeRows.map((row) => ({ label: displayClass(row.size_bin), value: rowNumber(row, ['mean_dice', 'dice']) }));
  return <div className="research-tab-content"><div className="metric-grid research-metrics">{metrics.map((metric) => <Metric key={metric.label} label={metric.label} value={metric.value === null ? 'N/A' : formatNumber(metric.value)} detail="Phase 12 Test artifact" tone={metric.label === 'Dice' ? 'positive' : 'neutral'} />)}</div><div className="research-two-column"><Panel className="large-research-panel"><SectionHeading eyebrow="DISTRIBUTION" title="Class-wise Dice" description="Aggregate values are read from classwise_metrics.csv." /><BarChart items={classChart} /></Panel><Panel className="large-research-panel"><SectionHeading eyebrow="SIZE STRATIFICATION" title="Size-wise Dice" description="Size bins follow the locked Phase 11.9 train-derived definition." /><BarChart items={sizeChart} color="#65B8A6" /></Panel></div><Panel><SectionHeading eyebrow="CONFIDENCE INTERVALS" title="Bootstrap evidence" description="Image-level percentile bootstrap rows from Phase 12. Patient-level independence was not verified." /><DataTable columns={[{ key: 'scope', label: 'Scope' }, { key: 'group', label: 'Group' }, { key: 'metric', label: 'Metric' }, { key: 'observed_mean', label: 'Observed' }, { key: 'ci_lower', label: '95% lower' }, { key: 'ci_upper', label: '95% upper' }, { key: 'bootstrap_unit', label: 'Unit' }]} rows={bootstrapRows.slice(0, 12)} empty="Bootstrap artifact rows are unavailable." /></Panel></div>;
}

function ResearchTumor({ classRows, sizeRows }: { classRows: CsvRow[]; sizeRows: CsvRow[] }) {
  const classChart = classRows.map((row) => ({ label: displayClass(row.class_label), value: rowNumber(row, ['mean_dice', 'dice']) }));
  const sizeChart = sizeRows.map((row) => ({ label: displayClass(row.size_bin), value: rowNumber(row, ['mean_dice', 'dice']) }));
  return <div className="research-tab-content"><div className="research-two-column"><Panel className="large-research-panel"><SectionHeading eyebrow="TUMOR TYPE" title="Class × performance" description="Only classes present in the stored Phase 12 artifact are shown." /><BarChart items={classChart} color="#9295D8" /></Panel><Panel className="large-research-panel"><SectionHeading eyebrow="TUMOR SIZE" title="Small / medium / large" description="Physical area is unavailable. Size categories are manifest-derived bins." /><BarChart items={sizeChart} color="#D6B47A" /></Panel></div><Panel><SectionHeading eyebrow="READING THE TABLE" title="No clinical size claim" description="The platform reports the research size bins and pixel-space metrics exactly as published. It does not convert them to mm² or cm² without spacing metadata." /></Panel></div>;
}

function ResearchReliability({ summary, calibration, riskCoverage }: { summary: Record<string, unknown> | null; calibration: Record<string, unknown> | null; riskCoverage: Record<string, unknown> | null }) {
  const bins = Array.isArray(calibration?.bins) ? calibration.bins as Array<Record<string, unknown>> : [];
  const risks = Array.isArray(riskCoverage?.rows) ? riskCoverage.rows as Array<Record<string, unknown>> : [];
  const correlations = Array.isArray(summary?.uncertainty_performance_correlations) ? summary.uncertainty_performance_correlations as Array<Record<string, unknown>> : [];
  const calibrationPoints = bins.map((row) => asNumber(row.empirical_rate ?? row.accuracy ?? row.observed_frequency));
  const riskPoints = risks.map((row) => asNumber(row.risk ?? row.error_rate));
  return <div className="research-tab-content"><div className="research-two-column"><Panel className="large-research-panel"><SectionHeading eyebrow="RELIABILITY DIAGRAM" title="Calibration" description="Descriptive Test calibration. No calibration fitting was performed." /><LineChart points={calibrationPoints} labels={bins.map((_, index) => String(index + 1))} color="#9295D8" /><div className="chart-caption">The source bundle defines the binning and metrics. Empty values remain N/A.</div></Panel><Panel className="large-research-panel"><SectionHeading eyebrow="RISK / COVERAGE" title="Selective prediction" description="Stored risk-coverage values from Phase 13." /><LineChart points={riskPoints} labels={risks.map((_, index) => String(index + 1))} color="#65B8A6" /><div className="chart-caption">Risk-coverage is retrospective and does not define a deployment threshold.</div></Panel></div><Panel><SectionHeading eyebrow="UNCERTAINTY ASSOCIATION" title="Uncertainty vs Dice" description="Correlations are population research results, not a guarantee for an individual MRI." /><DataTable columns={[{ key: 'scope', label: 'Scope' }, { key: 'metric', label: 'Metric' }, { key: 'correlation', label: 'Correlation' }, { key: 'p_value', label: 'p-value' }, { key: 'defined', label: 'Defined' }]} rows={correlations.map((row) => Object.fromEntries(Object.entries(row).map(([key, value]) => [key, String(value ?? 'N/A')])))} empty="Correlation artifact rows are unavailable." /></Panel></div>;
}

function ResearchRobustness({ rows, summary }: { rows: CsvRow[]; summary: Record<string, unknown> | null }) {
  const corruptionNames = Array.from(new Set(rows.map((row) => row.corruption || row.corruption_name).filter(Boolean)));
  const selectedName = corruptionNames[0];
  const selectedRows = rows.filter((row) => !selectedName || (row.corruption || row.corruption_name) === selectedName);
  const points = selectedRows.slice(0, 5).map((row) => rowNumber(row, ['mean_dice', 'corrupted_mean_dice', 'dice', 'test_mean_dice']));
  return <div className="research-tab-content"><Panel className="large-research-panel"><SectionHeading eyebrow="CORRUPTION PERFORMANCE CURVE" title={selectedName ? displayClass(selectedName) : 'Stored robustness curves'} description="The graph uses measured severity rows. It does not create metrics for unmeasured slider values." /><LineChart points={points} labels={points.map((_, index) => `L${index + 1}`)} color="#D6B47A" /><div className="chart-caption">{summary ? 'Phase 14 robustness summary loaded.' : 'Summary unavailable.'}</div></Panel><div className="research-two-column"><Panel><SectionHeading eyebrow="CONDITION RANKING" title="Robustness rows" /><DataTable columns={[{ key: 'corruption', label: 'Corruption' }, { key: 'severity', label: 'Severity' }, { key: 'mean_dice', label: 'Mean Dice' }, { key: 'prediction_stability_dice', label: 'Stability Dice' }, { key: 'mean_entropy_change', label: 'Entropy Δ' }]} rows={rows.slice(0, 24)} empty="Robustness table is unavailable." /></Panel><Panel><SectionHeading eyebrow="INTERPRETATION" title="Synthetic stress test" description="The Phase 14 conditions are deterministic image-quality perturbations. They are not acquisition simulators or clinical risk estimates." /></Panel></div></div>;
}

export function ResearchPage({ navigate }: PageProps) {
  const { artifacts } = useApp();
  const queryTab = new URLSearchParams(window.location.search).get('tab');
  const [tab, setTab] = useState(queryTab && researchTabs.some((item) => item.id === queryTab) ? queryTab : 'performance');
  useEffect(() => { if (queryTab && researchTabs.some((item) => item.id === queryTab)) setTab(queryTab); }, [queryTab]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [summary, setSummary] = useState<Record<string, unknown> | null>(null);
  const [classRows, setClassRows] = useState<CsvRow[]>([]);
  const [sizeRows, setSizeRows] = useState<CsvRow[]>([]);
  const [bootstrapRows, setBootstrapRows] = useState<CsvRow[]>([]);
  const [uncertaintySummary, setUncertaintySummary] = useState<Record<string, unknown> | null>(null);
  const [calibration, setCalibration] = useState<Record<string, unknown> | null>(null);
  const [riskCoverage, setRiskCoverage] = useState<Record<string, unknown> | null>(null);
  const [robustnessSummary, setRobustnessSummary] = useState<Record<string, unknown> | null>(null);
  const [robustnessRows, setRobustnessRows] = useState<CsvRow[]>([]);
  const [failureRows, setFailureRows] = useState<CsvRow[]>([]);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    const finalAvailable = artifactAvailable(artifacts, 'final_segmentation');
    const uncertaintyAvailable = artifactAvailable(artifacts, 'uncertainty');
    const robustnessAvailable = artifactAvailable(artifacts, 'robustness');
    const requests: Promise<unknown>[] = [];
    if ((tab === 'performance' || tab === 'tumor' || tab === 'failures') && finalAvailable) {
      requests.push(getArtifactJson<Record<string, unknown>>('final_segmentation', 'final_test_summary.json').then(setSummary));
      requests.push(getArtifactCsv('final_segmentation', 'classwise_metrics.csv').then(setClassRows));
      requests.push(getArtifactCsv('final_segmentation', 'sizewise_metrics.csv').then(setSizeRows));
      requests.push(getArtifactCsv('final_segmentation', 'bootstrap_confidence_intervals.csv').then(setBootstrapRows));
      if (tab === 'failures') requests.push(getArtifactCsv('final_segmentation', 'failure_cases.csv').then(setFailureRows));
    }
    if (tab === 'reliability' && uncertaintyAvailable) {
      requests.push(getArtifactJson<Record<string, unknown>>('uncertainty', 'uncertainty_summary.json').then(setUncertaintySummary));
      requests.push(getArtifactJson<Record<string, unknown>>('uncertainty', 'web_assets/calibration.json').then(setCalibration));
      requests.push(getArtifactJson<Record<string, unknown>>('uncertainty', 'web_assets/risk_coverage.json').then(setRiskCoverage));
    }
    if (tab === 'robustness' && robustnessAvailable) {
      requests.push(getArtifactJson<Record<string, unknown>>('robustness', 'robustness_summary.json').then(setRobustnessSummary));
      requests.push(getArtifactCsv('robustness', 'corruption_severity_metrics.csv').then(setRobustnessRows));
    }
    if (requests.length === 0) {
      setLoading(false);
      return () => { active = false; };
    }
    Promise.allSettled(requests).then((results) => {
      if (!active) return;
      const rejected = results.find((result) => result.status === 'rejected');
      if (rejected?.status === 'rejected') setError(rejected.reason instanceof Error ? rejected.reason.message : 'A research resource could not be read.');
      setLoading(false);
    });
    return () => { active = false; };
  }, [artifacts, tab]);

  const artifactForTab = tab === 'reliability' ? 'uncertainty' : tab === 'robustness' ? 'robustness' : 'final_segmentation';
  return <div className="page-stack"><section className="research-intro"><div><p className="eyebrow">RESEARCH ANALYTICS</p><h2>Explore the experimental evidence behind NeuroScope AI.</h2><p>These views are read-only projections of the validated Phase 12–14 bundles. Missing artifacts stay visible as unavailable.</p></div><div className="research-guardrail"><Icon name="shield" size={17} /><span>S06 locked<br /><strong>Threshold 0.50</strong></span></div></section><div className="research-tabs" role="tablist">{researchTabs.map((item) => <button type="button" key={item.id} role="tab" aria-selected={tab === item.id} className={tab === item.id ? 'is-active' : ''} onClick={() => setTab(item.id)}><Icon name={item.icon} size={15} />{item.label}</button>)}</div><ArtifactState artifactId={artifactForTab} artifacts={artifacts} loading={loading} error={error}>{tab === 'performance' && <ResearchPerformance summary={summary} classRows={classRows} sizeRows={sizeRows} bootstrapRows={bootstrapRows} />}{tab === 'tumor' && <ResearchTumor classRows={classRows} sizeRows={sizeRows} />}{tab === 'reliability' && <ResearchReliability summary={uncertaintySummary} calibration={calibration} riskCoverage={riskCoverage} />}{tab === 'robustness' && <ResearchRobustness rows={robustnessRows} summary={robustnessSummary} />}{tab === 'failures' && <div className="research-tab-content"><Panel><SectionHeading eyebrow="FAILURE ANALYSIS" title="Low-Dice and boundary failures" description="Failure rows are from the immutable Phase 12 Test artifact." /><DataTable columns={[{ key: 'sample_id', label: 'Sample' }, { key: 'class_label', label: 'Class', format: (value) => displayClass(value) }, { key: 'size_bin', label: 'Size' }, { key: 'dice', label: 'Dice' }, { key: 'boundary_f1', label: 'Boundary F1' }, { key: 'failure_categories', label: 'Failure categories' }]} rows={failureRows} empty="Failure-case artifact rows are unavailable." /></Panel></div>}{tab === 'experiments' && <div className="research-tab-content"><Panel className="large-research-panel"><SectionHeading eyebrow="MODEL EXPERIMENTS" title="S00–S06 comparison" description="No model-experiment bundle is exposed by the current Phase 12–14 artifact API." /><StateBlock title="No approved experiment artifact" message="The interactive platform will not invent validation or Test metrics for models that were not evaluated in a mounted artifact." tone="warning" action={<Button tone="ghost" icon="book" onClick={() => navigate('/methodology')}>Review methodology</Button>} /></Panel></div>}</ArtifactState></div>;
}

export function CaseAtlasPage({ navigate }: PageProps) {
  const { samples, samplesStatus, samplesError, loadSamples, setSelectedSampleId, setSourceType, clearResults, artifacts } = useApp();
  const [metrics, setMetrics] = useState<CsvRow[]>([]);
  const [galleryRows, setGalleryRows] = useState<CsvRow[]>([]);
  const [uncertaintyRows, setUncertaintyRows] = useState<CsvRow[]>([]);
  const [metricsStatus, setMetricsStatus] = useState<'idle' | 'loading' | 'success' | 'error'>('idle');
  const [query, setQuery] = useState('');
  const [classFilter, setClassFilter] = useState('all');
  const [sizeFilter, setSizeFilter] = useState('all');
  const [performanceFilter, setPerformanceFilter] = useState('all');
  const [page, setPage] = useState(0);
  const pageSize = 24;
  useEffect(() => { void loadSamples(); }, [loadSamples]);
  useEffect(() => {
    if (!artifactAvailable(artifacts, 'final_segmentation')) return;
    let active = true;
    setMetricsStatus('loading');
    Promise.all([getArtifactCsv('final_segmentation', 'per_image_metrics.csv'), getArtifactCsv('final_segmentation', 'galleries/gallery_manifest.csv').catch(() => [])]).then(([rows, galleries]) => { if (active) { setMetrics(rows); setGalleryRows(galleries); setMetricsStatus('success'); } }).catch(() => { if (active) setMetricsStatus('error'); });
    return () => { active = false; };
  }, [artifacts]);
  useEffect(() => {
    if (!artifactAvailable(artifacts, 'uncertainty')) return;
    let active = true;
    getArtifactCsv('uncertainty', 'per_image_uncertainty.csv').then((rows) => { if (active) setUncertaintyRows(rows); }).catch(() => { if (active) setUncertaintyRows([]); });
    return () => { active = false; };
  }, [artifacts]);
  const metricById = useMemo(() => new Map(metrics.map((row) => [row.sample_id, row])), [metrics]);
  const uncertaintyById = useMemo(() => new Map(uncertaintyRows.map((row) => [row.sample_id, row])), [uncertaintyRows]);
  const galleryById = useMemo(() => new Map(galleryRows.filter((row) => row.sample_id && row.figure_path).map((row) => [row.sample_id, row.figure_path])), [galleryRows]);
  const classOptions = Array.from(new Set(samples.map((sample) => sample.class_label)));
  const sizeOptions = Array.from(new Set(metrics.map((row) => row.size_bin).filter(Boolean)));
  const visible = useMemo(() => samples.filter((sample) => {
    const row = metricById.get(sample.sample_id);
    const queryMatch = !query || sample.sample_id.toLowerCase().includes(query.toLowerCase());
    const classMatch = classFilter === 'all' || sample.class_label === classFilter;
    const sizeMatch = sizeFilter === 'all' || row?.size_bin === sizeFilter;
    const dice = rowNumber(row, ['dice', 'mean_dice']);
    const performanceMatch = performanceFilter === 'all' || (performanceFilter === 'high' ? dice !== null && dice >= 0.8 : dice !== null && dice < 0.8);
    return queryMatch && classMatch && sizeMatch && performanceMatch;
  }), [classFilter, metricById, performanceFilter, query, samples, sizeFilter]);
  const pageRows = visible.slice(page * pageSize, (page + 1) * pageSize);
  const openCase = (sample: SampleSummary) => {
    setSourceType('dataset');
    setSelectedSampleId(sample.sample_id);
    clearResults();
    navigate(`/workspace?sample=${encodeURIComponent(sample.sample_id)}`);
  };
  useEffect(() => { setPage(0); }, [classFilter, performanceFilter, query, sizeFilter]);

  return <div className="page-stack"><section className="atlas-intro"><div><p className="eyebrow">CASE ATLAS</p><h2>Approved MRI cases, arranged for review.</h2><p>Cards use the manifest and stored per-image metrics. The atlas never runs inference across the full Test split just to render a gallery.</p></div><div className="atlas-count"><strong>{visible.length}</strong><span>visible cases</span></div></section><Panel className="filter-bar"><div className="filter-field"><Icon name="search" size={14} /><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search sample ID" /></div><label><span>Tumor type</span><select value={classFilter} onChange={(event) => setClassFilter(event.target.value)}><option value="all">All available</option>{classOptions.map((option) => <option value={option} key={option}>{displayClass(option)}</option>)}</select></label><label><span>Size</span><select value={sizeFilter} onChange={(event) => setSizeFilter(event.target.value)} disabled={sizeOptions.length === 0}><option value="all">{sizeOptions.length ? 'All measured' : 'Unavailable'}</option>{sizeOptions.map((option) => <option value={option} key={option}>{displayClass(option)}</option>)}</select></label><label><span>Performance</span><select value={performanceFilter} onChange={(event) => setPerformanceFilter(event.target.value)} disabled={metrics.length === 0}><option value="all">All measured</option><option value="high">Dice ≥ 0.80</option><option value="low">Dice &lt; 0.80</option></select></label><Button tone="ghost" icon="filter" onClick={() => { setQuery(''); setClassFilter('all'); setSizeFilter('all'); setPerformanceFilter('all'); }}>Reset</Button></Panel>{samplesStatus === 'loading' && <Spinner label="Loading approved Test cases" />}{samplesStatus === 'error' && <StateBlock title="Case catalog unavailable" message={samplesError || 'The backend did not return approved cases.'} tone="warning" action={<Button tone="ghost" icon="refresh" onClick={() => void loadSamples()}>Retry</Button>} />}{samplesStatus === 'success' && <>{pageRows.length === 0 ? <StateBlock title="No cases match these filters" message="Only filters backed by returned sample metadata are applied." /> : <><div className="case-grid">{pageRows.map((sample) => { const row = metricById.get(sample.sample_id); const dice = rowNumber(row, ['dice', 'mean_dice']); const entropy = rowNumber(uncertaintyById.get(sample.sample_id), ['whole_image_mean_entropy', 'whole_image_entropy', 'mean_entropy']); return <button type="button" className="case-card" key={sample.sample_id} onClick={() => openCase(sample)}><div className="case-image">{(galleryById.get(sample.sample_id) || sample.image_available) ? <img src={galleryById.get(sample.sample_id) ? apiUrl(`/api/research/artifacts/final_segmentation/resource/${galleryById.get(sample.sample_id)}`) : apiUrl(`/api/samples/${encodeURIComponent(sample.sample_id)}/image`)} alt={`${sample.sample_id} MRI research preview`} loading="lazy" /> : <div><Icon name="image" size={22} /><span>MRI asset unavailable</span></div>}<span className="case-overlay-label">{row?.failure_categories ? 'Failure flagged' : 'Approved Test'}</span></div><div className="case-card-body"><div className="case-card-top"><strong>{sample.sample_id}</strong><Icon name="arrow" size={14} /></div><span>{displayClass(sample.class_label)} · {row?.size_bin ? displayClass(row.size_bin) : 'Size N/A'}</span><div className="case-card-metrics"><div><small>Dice</small><strong className="tabular">{dice === null ? 'N/A' : formatNumber(dice)}</strong></div><div><small>Entropy</small><strong className="tabular">{entropy === null ? 'N/A' : formatNumber(entropy)}</strong></div><div><small>GT</small><strong>{sample.ground_truth_available ? 'Yes' : 'N/A'}</strong></div></div></div></button>; })}</div><div className="pagination"><Button tone="ghost" icon="arrow" ariaLabel="Previous page" className="arrow-back" onClick={() => setPage((current) => Math.max(0, current - 1))} disabled={page === 0} /><span>{page + 1} / {Math.max(1, Math.ceil(visible.length / pageSize))}</span><Button tone="ghost" icon="arrow" ariaLabel="Next page" onClick={() => setPage((current) => Math.min(Math.max(0, Math.ceil(visible.length / pageSize) - 1), current + 1))} disabled={(page + 1) * pageSize >= visible.length} /></div></>}</>}{metricsStatus === 'error' && <div className="artifact-inline-note"><Icon name="info" size={14} />Per-image research metrics are unavailable. Cards retain sample metadata without inventing Dice or entropy.</div>}</div>;
}

const methodologySteps: Array<{ number: string; title: string; objective: string; method: string; result: string; limitation: string }> = [
  { number: '01', title: 'Dataset & Data Integrity', objective: 'Establish the approved image and mask inventory.', method: 'Read-only manifests, duplicate audits, and integrity reports.', result: 'Classification and segmentation data checks are kept as separate scopes.', limitation: 'Patient identifiers and physical spacing metadata are not exposed by this platform.' },
  { number: '02', title: 'Exact / Near Duplicate Detection', objective: 'Identify repeated or near-repeated images before evaluation.', method: 'Hash-based exact checks and component-level near-duplicate review.', result: 'Reports remain immutable inputs to later decisions.', limitation: 'Near-duplicate review does not prove patient-level independence.' },
  { number: '03', title: 'Data Split & Leakage Prevention', objective: 'Define reproducible split membership and leakage checks.', method: 'Approved manifests and leakage review artifacts.', result: 'Interactive API accepts approved Test samples only.', limitation: 'The platform does not claim a patient-level leakage-free split without patient identifiers.' },
  { number: '04', title: 'Exploratory Data Analysis', objective: 'Characterize class and foreground distributions.', method: 'Manifest-derived class labels, foreground fractions, and size bins.', result: 'Case Atlas reuses those metadata fields without running full-dataset inference.', limitation: 'Size categories are pixel/manifests bins, not physical tumor measurements.' },
  { number: '05', title: 'Preprocessing', objective: 'Keep interactive inference aligned with evaluation.', method: 'Grayscale, EXIF-aware, [0,1] input, bilinear antialias resize to 256×256.', result: 'The backend publishes the locked preprocessing contract.', limitation: 'No new augmentation or preprocessing variant is introduced.' },
  { number: '06', title: 'Model Experiments', objective: 'Select the fixed S06 model before Test evaluation.', method: 'Existing model-selection artifacts and final-selection lock.', result: 'The application identifies S06 ResNet34 U-Net and threshold 0.50.', limitation: 'The current API does not provide real-time classification or a live S00–S06 experiment table.' },
  { number: '07', title: 'Final Model Selection', objective: 'Preserve the selected checkpoint and threshold.', method: 'Strict checkpoint fingerprint and final model config validation.', result: 'S06 and threshold 0.50 are not editable in the UI.', limitation: 'No retraining or threshold optimization is triggered by the platform.' },
  { number: '08', title: 'Independent Test Evaluation', objective: 'Measure final segmentation on the approved Test split.', method: 'Phase 12 sequential inference, pixel metrics, boundary metrics, and image-level bootstrap.', result: 'Research Analytics reads the published summary and CSVs.', limitation: 'Bootstrap units are Test images because patient-level groups are unavailable.' },
  { number: '09', title: 'Uncertainty & Calibration', objective: 'Study predictive ambiguity and error association.', method: 'Phase 13 normalized binary entropy, calibration bins, risk-coverage, and error detection.', result: 'Uncertainty Explorer separates sample output from population evidence.', limitation: 'Entropy is not Bayesian uncertainty or clinically validated confidence.' },
  { number: '10', title: 'Robustness Analysis', objective: 'Evaluate sensitivity to controlled image-quality changes.', method: 'Phase 14 six deterministic synthetic corruption protocols and five study levels.', result: 'Robustness Lab reruns one selected condition through the real S06 API.', limitation: 'Transforms are not physical MRI acquisition simulations.' },
  { number: '11', title: 'Interactive Inference Engine', objective: 'Expose approved sample and upload inference safely.', method: 'FastAPI, in-memory uploads, lazy model loading, asset-separated responses.', result: 'Uploads are not persisted and receive no ground-truth metric estimates.', limitation: 'GPU inference is unavailable on the local checkout without the mounted artifacts.' },
  { number: '12', title: 'Research Platform', objective: 'Make the evidence inspectable without modifying it.', method: 'Single-origin React build, read-only artifact boundary, and explicit unavailable states.', result: 'Seven routes share one shell and preserve the selected sample in the URL.', limitation: 'AWS deployment is outside this phase.' },
];

export function MethodologyPage() {
  const { model, artifacts, protocol } = useApp();
  const [open, setOpen] = useState('08');
  return <div className="page-stack"><section className="method-intro"><div><p className="eyebrow">METHODOLOGY</p><h2>A transparent path from data integrity to interactive evidence.</h2><p>The timeline below describes what this platform can prove, what it reuses, and where the research boundary remains explicit.</p></div><div className="method-lock"><Icon name="shield" size={22} /><strong>{model?.model_id || 'S06'}</strong><span>locked model</span><small>Threshold {model?.threshold?.toFixed(2) || '0.50'}</small></div></section><Panel className="protocol-summary"><div><span>Input resolution</span><strong>256 × 256</strong></div><div><span>Corruption protocol</span><strong>{protocol?.corruptions.length || 'N/A'} conditions</strong></div><div><span>Artifact policy</span><strong>Read-only</strong></div><div><span>Clinical scope</span><strong>Not a diagnostic tool</strong></div></Panel><section className="timeline">{methodologySteps.map((step) => <article className={`timeline-step ${open === step.number ? 'is-open' : ''}`} key={step.number}><button type="button" className="timeline-trigger" onClick={() => setOpen(open === step.number ? '' : step.number)}><span className="timeline-number">{step.number}</span><span className="timeline-title">{step.title}</span><Icon name="chevron" size={15} className={open === step.number ? 'chevron-down' : ''} /></button>{open === step.number && <div className="timeline-detail"><div><span>Research objective</span><p>{step.objective}</p></div><div><span>Method</span><p>{step.method}</p></div><div><span>Key result</span><p>{step.result}</p></div><div><span>Limitation</span><p>{step.limitation}</p></div></div>}</article>)}</section><Panel><SectionHeading eyebrow="CURRENT ARTIFACT STATUS" title="What is mounted in this runtime?" description="This status is live from /api/research/artifacts and /api/model/info." /><div className="artifact-status-list">{artifacts.map((artifact) => <div key={artifact.artifact_id}><div><strong>{artifact.phase}</strong><span>{artifact.artifact_id}</span></div><span className={`artifact-status ${artifact.available ? 'available' : 'missing'}`}><span className="status-dot" />{artifact.available ? 'Available' : 'Unavailable'}</span></div>)}</div></Panel></div>;
}

export const pageLabels: Record<PageId, string> = {
  overview: 'Overview',
  workspace: 'MRI Workspace',
  robustness: 'Robustness Lab',
  uncertainty: 'Uncertainty Explorer',
  research: 'Research Analytics',
  cases: 'Case Atlas',
  methodology: 'Methodology',
};
