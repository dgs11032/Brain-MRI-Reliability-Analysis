import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from 'react';
import {
  ApiError,
  getArtifacts,
  getCorruptionProtocol,
  getHealth,
  getModelInfo,
  getSamplePage,
  runInference as requestInference,
  runRobustness as requestRobustness,
} from './api';
import type {
  AppBootstrap,
  CorruptionProtocol,
  InferenceResponse,
  LayerId,
  ModelInfo,
  SampleSummary,
  SourceType,
} from './types';

export type OperationStatus = 'idle' | 'loading' | 'success' | 'error';

interface AppContextValue extends AppBootstrap {
  selectedSampleId: string | null;
  sourceType: SourceType;
  uploadFile: File | null;
  originalInference: InferenceResponse | null;
  modifiedInference: InferenceResponse | null;
  currentCorruption: string | null;
  currentCorruptionValue: number | null;
  selectedLayer: LayerId;
  overlayOpacity: number;
  groundTruthAvailable: boolean | null;
  backendStatus: OperationStatus;
  backendError: string | null;
  samples: SampleSummary[];
  sampleTotal: number | null;
  sampleLimit: number | null;
  samplesStatus: OperationStatus;
  samplesError: string | null;
  inferenceStatus: OperationStatus;
  inferenceError: string | null;
  robustnessStatus: OperationStatus;
  robustnessError: string | null;
  setSelectedSampleId: (sampleId: string | null) => void;
  setSourceType: (source: SourceType) => void;
  setUploadFile: (file: File | null) => void;
  setSelectedLayer: (layer: LayerId) => void;
  setOverlayOpacity: (opacity: number) => void;
  setCorruption: (corruption: string | null, value?: number | null) => void;
  loadSamples: () => Promise<SampleSummary[]>;
  runInference: (input?: { sampleId?: string; file?: File }) => Promise<InferenceResponse | null>;
  runRobustness: (input: { corruption: string; value: number }) => Promise<InferenceResponse | null>;
  clearResults: () => void;
}

const AppContext = createContext<AppContextValue | null>(null);

function publicError(error: unknown): string {
  if (error instanceof ApiError) return error.message;
  return error instanceof Error ? error.message : 'The request could not be completed.';
}

export function AppProvider({ children }: { children: ReactNode }) {
  const [health, setHealth] = useState<AppBootstrap['health']>(null);
  const [model, setModel] = useState<ModelInfo | null>(null);
  const [protocol, setProtocol] = useState<CorruptionProtocol | null>(null);
  const [artifacts, setArtifacts] = useState<AppBootstrap['artifacts']>([]);
  const [backendStatus, setBackendStatus] = useState<OperationStatus>('loading');
  const [backendError, setBackendError] = useState<string | null>(null);

  const [selectedSampleId, setSelectedSampleId] = useState<string | null>(null);
  const [sourceType, setSourceType] = useState<SourceType>('dataset');
  const [uploadFile, setUploadFileState] = useState<File | null>(null);
  const [originalInference, setOriginalInference] = useState<InferenceResponse | null>(null);
  const [modifiedInference, setModifiedInference] = useState<InferenceResponse | null>(null);
  const [currentCorruption, setCurrentCorruption] = useState<string | null>(null);
  const [currentCorruptionValue, setCurrentCorruptionValue] = useState<number | null>(null);
  const [selectedLayer, setSelectedLayer] = useState<LayerId>('overlay');
  const [overlayOpacity, setOverlayOpacity] = useState(0.75);

  const [samples, setSamples] = useState<SampleSummary[]>([]);
  const [sampleTotal, setSampleTotal] = useState<number | null>(null);
  const [sampleLimit, setSampleLimit] = useState<number | null>(null);
  const [samplesStatus, setSamplesStatus] = useState<OperationStatus>('idle');
  const [samplesError, setSamplesError] = useState<string | null>(null);
  const [inferenceStatus, setInferenceStatus] = useState<OperationStatus>('idle');
  const [inferenceError, setInferenceError] = useState<string | null>(null);
  const [robustnessStatus, setRobustnessStatus] = useState<OperationStatus>('idle');
  const [robustnessError, setRobustnessError] = useState<string | null>(null);
  const inferenceRequestId = useRef(0);
  const inferenceCache = useRef(new Map<string, InferenceResponse>());
  const robustnessRequestId = useRef(0);
  const robustnessAbort = useRef<AbortController | null>(null);
  const lastRobustnessKey = useRef<string | null>(null);

  useEffect(() => {
    let active = true;
    setBackendStatus('loading');
    setBackendError(null);
    const load = async () => {
      const [healthResult, modelResult, protocolResult, artifactsResult] = await Promise.allSettled([
        getHealth(),
        getModelInfo(),
        getCorruptionProtocol(),
        getArtifacts(),
      ]);
      if (!active) return;
      const failures = [healthResult, modelResult, protocolResult, artifactsResult].filter(
        (result) => result.status === 'rejected',
      );
      if (healthResult.status === 'fulfilled') setHealth(healthResult.value);
      if (modelResult.status === 'fulfilled') setModel(modelResult.value);
      if (protocolResult.status === 'fulfilled') setProtocol(protocolResult.value);
      if (artifactsResult.status === 'fulfilled') setArtifacts(artifactsResult.value);
      if (failures.length === 0) {
        setBackendStatus('success');
      } else {
        const first = failures[0];
        setBackendStatus('error');
        setBackendError(publicError(first.status === 'rejected' ? first.reason : null));
      }
    };
    void load();
    return () => {
      active = false;
    };
  }, []);

  const setUploadFile = useCallback((file: File | null) => {
    setUploadFileState(file);
    if (file) {
      setSourceType('upload');
      setSelectedSampleId(null);
      setOriginalInference(null);
      setModifiedInference(null);
      setInferenceStatus('idle');
      setRobustnessStatus('idle');
      setInferenceError(null);
      setRobustnessError(null);
      lastRobustnessKey.current = null;
    }
  }, []);

  const loadSamples = useCallback(async () => {
    if (samplesStatus === 'loading' || samplesStatus === 'success') return samples;
    setSamplesStatus('loading');
    setSamplesError(null);
    try {
      const result = await getSamplePage({ split: 'Test', limit: 100 });
      setSamples(result.samples);
      setSampleTotal(result.total);
      setSampleLimit(result.limit);
      setSamplesStatus('success');
      return result.samples;
    } catch (error) {
      setSamplesStatus('error');
      setSamplesError(publicError(error));
      return [];
    }
  }, [samples, samplesStatus]);

  const runInference = useCallback(async (input: { sampleId?: string; file?: File } = {}) => {
    const sampleId = input.sampleId ?? (sourceType === 'dataset' ? selectedSampleId || undefined : undefined);
    const file = input.file ?? (sourceType === 'upload' ? uploadFile || undefined : undefined);
    if (!sampleId && !file) {
      setInferenceStatus('error');
      setInferenceError('Select an approved Test sample or choose an image upload first.');
      return null;
    }
    const cacheKey = file ? `upload:${file.name}:${file.size}:${file.lastModified}` : `sample:${sampleId}`;
    const cached = inferenceCache.current.get(cacheKey);
    if (cached) {
      setOriginalInference(cached);
      setModifiedInference(null);
      setInferenceStatus('success');
      setInferenceError(null);
      return cached;
    }
    const requestId = inferenceRequestId.current + 1;
    inferenceRequestId.current = requestId;
    setInferenceStatus('loading');
    setInferenceError(null);
    setOriginalInference(null);
    setModifiedInference(null);
    try {
      const response = await requestInference({ sampleId, file });
      if (requestId !== inferenceRequestId.current) return null;
      inferenceCache.current.set(cacheKey, response);
      setOriginalInference(response);
      setModifiedInference(null);
      setSelectedSampleId(response.original.source === 'dataset_sample' ? response.original.sample_id : null);
      setSourceType(response.original.source === 'dataset_sample' ? 'dataset' : 'upload');
      setInferenceStatus('success');
      setRobustnessStatus('idle');
      setRobustnessError(null);
      lastRobustnessKey.current = null;
      return response;
    } catch (error) {
      if (requestId !== inferenceRequestId.current) return null;
      setInferenceStatus('error');
      setInferenceError(publicError(error));
      return null;
    }
  }, [selectedSampleId, sourceType, uploadFile]);

  const runRobustness = useCallback(async ({ corruption, value }: { corruption: string; value: number }) => {
    const sampleId = sourceType === 'dataset' ? selectedSampleId || undefined : undefined;
    const file = sourceType === 'upload' ? uploadFile || undefined : undefined;
    if (!sampleId && !file) {
      setRobustnessStatus('error');
      setRobustnessError('Select or analyze an image before running a simulation.');
      return null;
    }
    const sourceKey = file ? `${file.name}:${file.size}:${file.lastModified}` : sampleId || '';
    const key = `${sourceKey}|${corruption}|${value}`;
    if (lastRobustnessKey.current === key && modifiedInference) return modifiedInference;
    lastRobustnessKey.current = key;
    robustnessAbort.current?.abort();
    const controller = new AbortController();
    robustnessAbort.current = controller;
    const requestId = robustnessRequestId.current + 1;
    robustnessRequestId.current = requestId;
    setCurrentCorruption(corruption);
    setCurrentCorruptionValue(value);
    setRobustnessStatus('loading');
    setRobustnessError(null);
    setModifiedInference(null);
    try {
      const response = await requestRobustness({ sampleId, file, corruption, value, signal: controller.signal });
      if (requestId !== robustnessRequestId.current) return null;
      setOriginalInference(response);
      setModifiedInference(response);
      setSelectedSampleId(response.original.source === 'dataset_sample' ? response.original.sample_id : null);
      setSourceType(response.original.source === 'dataset_sample' ? 'dataset' : 'upload');
      setRobustnessStatus('success');
      return response;
    } catch (error) {
      if (requestId !== robustnessRequestId.current) return null;
      if (error instanceof DOMException && error.name === 'AbortError') return null;
      setRobustnessStatus('error');
      setRobustnessError(publicError(error));
      return null;
    }
  }, [modifiedInference, selectedSampleId, sourceType, uploadFile]);

  const setCorruption = useCallback((corruption: string | null, value: number | null = null) => {
    setCurrentCorruption(corruption);
    setCurrentCorruptionValue(value);
    setModifiedInference(null);
    setRobustnessStatus('idle');
    setRobustnessError(null);
    lastRobustnessKey.current = null;
  }, []);

  const clearResults = useCallback(() => {
    setOriginalInference(null);
    setModifiedInference(null);
    setInferenceStatus('idle');
    setRobustnessStatus('idle');
    setInferenceError(null);
    setRobustnessError(null);
    lastRobustnessKey.current = null;
  }, []);

  const value = useMemo<AppContextValue>(() => ({
    health,
    model,
    protocol,
    artifacts,
    selectedSampleId,
    sourceType,
    uploadFile,
    originalInference,
    modifiedInference,
    currentCorruption,
    currentCorruptionValue,
    selectedLayer,
    overlayOpacity,
    groundTruthAvailable: originalInference?.original.ground_truth_available ?? null,
    backendStatus,
    backendError,
    samples,
    sampleTotal,
    sampleLimit,
    samplesStatus,
    samplesError,
    inferenceStatus,
    inferenceError,
    robustnessStatus,
    robustnessError,
    setSelectedSampleId,
    setSourceType,
    setUploadFile,
    setSelectedLayer,
    setOverlayOpacity,
    setCorruption,
    loadSamples,
    runInference,
    runRobustness,
    clearResults,
  }), [
    artifacts,
    backendError,
    backendStatus,
    clearResults,
    currentCorruption,
    currentCorruptionValue,
    health,
    inferenceError,
    inferenceStatus,
    loadSamples,
    model,
    modifiedInference,
    originalInference,
    overlayOpacity,
    protocol,
    robustnessError,
    robustnessStatus,
    runInference,
    runRobustness,
    samples,
    sampleLimit,
    sampleTotal,
    samplesError,
    samplesStatus,
    selectedLayer,
    selectedSampleId,
    setCorruption,
    setUploadFile,
    sourceType,
    uploadFile,
  ]);

  return <AppContext.Provider value={value}>{children}</AppContext.Provider>;
}

export function useApp(): AppContextValue {
  const value = useContext(AppContext);
  if (!value) throw new Error('useApp must be used inside AppProvider');
  return value;
}
