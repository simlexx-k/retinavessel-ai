"use client";

import { useMutation, useQuery } from "@tanstack/react-query";
import { useEffect, useMemo, useState } from "react";
import { toast } from "sonner";

import { AnalysisControls, type OutputMode } from "@/components/analysis-controls";
import { InferenceViewer } from "@/components/inference-viewer";
import { ResultInspector } from "@/components/result-inspector";
import {
  ResizableHandle,
  ResizablePanel,
  ResizablePanelGroup,
} from "@/components/ui/resizable";
import { WorkspaceHeader } from "@/components/workspace-header";
import type { HealthResponse, InferenceMetadata, ModelsResponse } from "@/lib/types";

type InferenceRequest = {
  file: File;
  modelId: string;
  outputMode: OutputMode;
  threshold: number;
  overlayAlpha: number;
};

type InferenceResult = {
  blob: Blob;
  metadata: InferenceMetadata;
  mode: OutputMode;
};

export function SegmentationWorkspace() {
  const [modelId, setModelId] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [sourceUrl, setSourceUrl] = useState<string | null>(null);
  const [resultUrl, setResultUrl] = useState<string | null>(null);
  const [resultMode, setResultMode] = useState<OutputMode | null>(null);
  const [outputMode, setOutputMode] = useState<OutputMode>("overlay");
  const [threshold, setThreshold] = useState(0.5);
  const [overlayAlpha, setOverlayAlpha] = useState(0.45);
  const [metadata, setMetadata] = useState<InferenceMetadata | null>(null);
  const [localError, setLocalError] = useState<string | null>(null);
  const desktopLayout = useDesktopLayout();

  const healthQuery = useQuery({
    queryKey: ["service-health"],
    queryFn: () => fetchJson<HealthResponse>("/api/health"),
    refetchInterval: 30_000,
  });
  const modelsQuery = useQuery({
    queryKey: ["model-registry"],
    queryFn: () => fetchJson<ModelsResponse>("/api/models"),
  });

  useEffect(() => () => { if (sourceUrl) URL.revokeObjectURL(sourceUrl); }, [sourceUrl]);
  useEffect(() => () => { if (resultUrl) URL.revokeObjectURL(resultUrl); }, [resultUrl]);

  const effectiveModelId = useMemo(() => {
    const models = modelsQuery.data?.models ?? [];
    return models.some((model) => model.id === modelId)
      ? modelId
      : modelsQuery.data?.default_model ?? "";
  }, [modelId, modelsQuery.data]);

  const inference = useMutation({
    mutationFn: runInference,
    onSuccess: (result) => {
      setResultUrl(URL.createObjectURL(result.blob));
      setResultMode(result.mode);
      setMetadata(result.metadata);
      toast.success("Segmentation complete", {
        description: result.metadata.inferenceMs === null
          ? "The result is ready for inspection."
          : `Native-resolution inference completed in ${(result.metadata.inferenceMs / 1000).toFixed(2)} seconds.`,
      });
    },
    onError: (caught) => {
      const message = caught instanceof Error ? caught.message : "Segmentation failed";
      setLocalError(message);
      toast.error("Segmentation failed", { description: message });
    },
  });

  const selectedModel = useMemo(
    () => modelsQuery.data?.models.find((model) => model.id === effectiveModelId) ?? null,
    [effectiveModelId, modelsQuery.data],
  );
  const serviceReady = healthQuery.data?.status === "ready";
  const serviceError = healthQuery.error || modelsQuery.error;
  const displayedError = localError || (serviceError instanceof Error ? serviceError.message : null);

  function chooseFile(candidate: File | null, validationError?: string) {
    setLocalError(validationError ?? null);
    setFile(candidate);
    setSourceUrl(candidate ? URL.createObjectURL(candidate) : null);
    setResultUrl(null);
    setResultMode(null);
    setMetadata(null);
    inference.reset();
  }

  function submit() {
    if (!file || !effectiveModelId) {
      setLocalError("Choose a fundus image and registered model before running segmentation.");
      return;
    }
    setLocalError(null);
    setResultUrl(null);
    setResultMode(null);
    setMetadata(null);
    inference.mutate({ file, modelId: effectiveModelId, outputMode, threshold, overlayAlpha });
  }

  const controls = (
    <AnalysisControls
      error={displayedError}
      file={file}
      modelId={effectiveModelId}
      models={modelsQuery.data}
      onFile={chooseFile}
      onModel={setModelId}
      onOutputMode={setOutputMode}
      onOverlayAlpha={setOverlayAlpha}
      onSubmit={submit}
      onThreshold={setThreshold}
      outputMode={outputMode}
      overlayAlpha={overlayAlpha}
      running={inference.isPending}
      serviceReady={serviceReady}
      threshold={threshold}
    />
  );
  const viewer = (
    <InferenceViewer
      key={`${sourceUrl ?? "empty"}:${resultUrl ?? "none"}`}
      onClear={() => chooseFile(null)}
      resultMode={resultMode}
      resultUrl={resultUrl}
      running={inference.isPending}
      sourceName={file?.name ?? null}
      sourceUrl={sourceUrl}
    />
  );
  const inspector = (
    <ResultInspector
      metadata={metadata}
      model={selectedModel}
      resultMode={resultMode}
      resultUrl={resultUrl}
      running={inference.isPending}
      sourceName={file?.name ?? null}
    />
  );

  return (
    <main className="flex min-h-svh flex-col bg-background">
      <WorkspaceHeader health={healthQuery.data} pending={healthQuery.isPending} />

      <div className="min-h-0 flex-1">
        {desktopLayout ? (
          <ResizablePanelGroup className="h-[calc(100svh-6rem)]" orientation="horizontal">
            <ResizablePanel defaultSize={24} maxSize={31} minSize={21}>{controls}</ResizablePanel>
            <ResizableHandle className="bg-border/80" withHandle />
            <ResizablePanel defaultSize={56} minSize={40}>{viewer}</ResizablePanel>
            <ResizableHandle className="bg-border/80" withHandle />
            <ResizablePanel defaultSize={20} maxSize={27} minSize={18}>{inspector}</ResizablePanel>
          </ResizablePanelGroup>
        ) : (
          <div className="grid min-h-0 bg-background">
            <div className="border-b">{controls}</div>
            <div className="min-h-[38rem] border-b">{viewer}</div>
            <div className="min-h-[34rem]">{inspector}</div>
          </div>
        )}
      </div>

      <footer className="flex min-h-8 shrink-0 flex-wrap items-center justify-between gap-x-6 gap-y-1 border-t bg-card px-4 py-1.5 text-[0.68rem] text-muted-foreground">
        <span>RetinaVessel AI · reproducible vessel-segmentation research prototype</span>
        <span>Outputs require expert interpretation and independent validation.</span>
      </footer>
    </main>
  );
}

function useDesktopLayout(): boolean {
  const [desktop, setDesktop] = useState(true);

  useEffect(() => {
    if (typeof window.matchMedia !== "function") return;
    const media = window.matchMedia("(min-width: 1180px)");
    const update = () => setDesktop(media.matches);
    update();
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, []);

  return desktop;
}

async function fetchJson<T>(path: string): Promise<T> {
  const response = await fetch(path, { cache: "no-store" });
  const payload = (await response.json().catch(() => null)) as unknown;
  if (!response.ok) throw new Error(errorDetail(payload, `Service request failed (${response.status})`));
  return payload as T;
}

async function runInference(request: InferenceRequest): Promise<InferenceResult> {
  const body = new FormData();
  body.set("file", request.file, request.file.name);
  const query = new URLSearchParams({
    model_id: request.modelId,
    output: request.outputMode,
    threshold: request.threshold.toFixed(2),
    overlay_alpha: request.overlayAlpha.toFixed(2),
  });
  const response = await fetch(`/api/segment?${query}`, { method: "POST", body });
  if (!response.ok) {
    const payload = (await response.json().catch(() => null)) as unknown;
    throw new Error(errorDetail(payload, `Segmentation failed (${response.status})`));
  }
  return {
    blob: await response.blob(),
    mode: request.outputMode,
    metadata: {
      modelId: response.headers.get("x-model-id") || request.modelId,
      inferenceMs: numberHeader(response.headers.get("x-inference-ms")),
      width: numberHeader(response.headers.get("x-image-width")),
      height: numberHeader(response.headers.get("x-image-height")),
      threshold: numberHeader(response.headers.get("x-threshold")),
    },
  };
}

function errorDetail(payload: unknown, fallback: string): string {
  if (payload && typeof payload === "object" && "detail" in payload) {
    const detail = (payload as { detail?: unknown }).detail;
    if (typeof detail === "string") return detail;
  }
  return fallback;
}

function numberHeader(value: string | null): number | null {
  if (value === null) return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}
