"use client";

import {
  AlertCircle,
  Check,
  FileImage,
  ImageUp,
  Layers3,
  LockKeyhole,
  ScanLine,
  Sparkles,
} from "lucide-react";
import { useDropzone } from "react-dropzone";

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { ScrollArea } from "@/components/ui/scroll-area";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import { Slider } from "@/components/ui/slider";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { cn } from "@/lib/utils";
import type { ModelMetadata, ModelsResponse } from "@/lib/types";

export type OutputMode = "overlay" | "mask";

type AnalysisControlsProps = {
  file: File | null;
  models?: ModelsResponse;
  modelId: string;
  outputMode: OutputMode;
  threshold: number;
  overlayAlpha: number;
  running: boolean;
  serviceReady: boolean;
  error: string | null;
  onFile: (file: File | null, validationError?: string) => void;
  onModel: (modelId: string) => void;
  onOutputMode: (mode: OutputMode) => void;
  onThreshold: (value: number) => void;
  onOverlayAlpha: (value: number) => void;
  onSubmit: () => void;
};

const ACCEPTED_IMAGES = {
  "image/png": [".png"],
  "image/jpeg": [".jpg", ".jpeg"],
  "image/webp": [".webp"],
  "image/tiff": [".tif", ".tiff"],
  "image/bmp": [".bmp"],
};

export function AnalysisControls(props: AnalysisControlsProps) {
  const selectedModel = props.models?.models.find((model) => model.id === props.modelId);
  const { getRootProps, getInputProps, isDragActive, open } = useDropzone({
    accept: ACCEPTED_IMAGES,
    maxFiles: 1,
    maxSize: 25 * 1024 * 1024,
    multiple: false,
    noClick: true,
    onDropAccepted: ([file]) => props.onFile(file ?? null),
    onDropRejected: ([rejection]) => {
      const code = rejection?.errors[0]?.code;
      props.onFile(
        null,
        code === "file-too-large"
          ? "Image exceeds the 25 MB upload limit. Choose a smaller fundus image."
          : "Choose a PNG, JPEG, WebP, TIFF, or BMP fundus image.",
      );
    },
  });

  const readyToRun = Boolean(props.file && props.modelId && props.serviceReady && !props.running);

  return (
    <aside className="flex h-full min-h-0 flex-col bg-sidebar text-sidebar-foreground" aria-label="Analysis controls">
      <div className="border-b px-5 py-5">
        <h1 className="text-lg font-semibold tracking-[-0.025em]">Prepare analysis</h1>
        <p className="mt-1 max-w-[34ch] text-sm leading-5 text-muted-foreground">
          Load a fundus image, confirm the checkpoint, then choose how vessels should be rendered.
        </p>
        <div className="mt-4 grid grid-cols-3 gap-1" aria-label="Analysis setup progress">
          <SetupState active={Boolean(props.file)} label="Image" />
          <SetupState active={Boolean(props.modelId)} label="Model" />
          <SetupState active={Boolean(props.file && props.modelId)} label="Render" />
        </div>
      </div>

      <ScrollArea className="min-h-0 flex-1">
        <div className="space-y-5 px-5 py-5">
          <ControlSection
            title="Fundus image"
            description="One local source photograph"
          >
            <div
              {...getRootProps({
                className: cn(
                  "group flex min-h-36 flex-col justify-between rounded-xl border border-dashed bg-background/40 p-4 transition-colors",
                  isDragActive && "border-primary bg-primary/8",
                  props.file && "min-h-0 border-solid bg-background/70",
                ),
              })}
            >
              <input {...getInputProps()} />
              {props.file ? (
                <div className="flex min-w-0 items-center gap-3">
                  <span className="flex size-10 shrink-0 items-center justify-center rounded-lg bg-primary/10 text-primary">
                    <FileImage aria-hidden="true" className="size-5" />
                  </span>
                  <span className="min-w-0 flex-1">
                    <strong className="block truncate text-sm font-medium">{props.file.name}</strong>
                    <small className="mt-0.5 block text-xs text-muted-foreground">
                      {formatBytes(props.file.size)} · local image
                    </small>
                  </span>
                  <Button onClick={open} size="sm" type="button" variant="outline">Replace</Button>
                </div>
              ) : (
                <>
                  <div className="flex items-start gap-3">
                    <span className="flex size-10 shrink-0 items-center justify-center rounded-lg bg-primary/10 text-primary">
                      <ImageUp aria-hidden="true" className="size-5" />
                    </span>
                    <span>
                      <strong className="block text-sm font-medium">
                        {isDragActive ? "Release to load image" : "Drop a fundus photograph"}
                      </strong>
                      <small className="mt-1 block text-xs leading-5 text-muted-foreground">
                        PNG, JPEG, WebP, TIFF or BMP · 25 MB maximum
                      </small>
                    </span>
                  </div>
                  <Button className="mt-4 w-full" onClick={open} type="button" variant="outline">
                    Browse files
                  </Button>
                </>
              )}
            </div>
          </ControlSection>

          <Separator />

          <ControlSection
            title="Model checkpoint"
            description="Registered inference artifact"
          >
            <Select disabled={!props.models} onValueChange={props.onModel} value={props.modelId}>
              <SelectTrigger aria-label="Model checkpoint" className="h-10 w-full">
                <SelectValue placeholder="Loading model registry…" />
              </SelectTrigger>
              <SelectContent position="popper">
                {props.models?.models.map((model) => (
                  <SelectItem key={model.id} value={model.id}>
                    {model.description || model.id}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            {selectedModel && <ModelSummary model={selectedModel} />}
          </ControlSection>

          <Separator />

          <ControlSection
            title="Result rendering"
            description="Presentation and decision settings"
          >
            <ToggleGroup
              aria-label="Output rendering"
              className="grid w-full grid-cols-2 gap-1 rounded-xl bg-muted p-1"
              onValueChange={(value) => value && props.onOutputMode(value as OutputMode)}
              type="single"
              value={props.outputMode}
              variant="outline"
            >
              <ToggleGroupItem className="w-full border-0" value="overlay">
                <Layers3 aria-hidden="true" /> Overlay
              </ToggleGroupItem>
              <ToggleGroupItem className="w-full border-0" value="mask">
                <ScanLine aria-hidden="true" /> Binary mask
              </ToggleGroupItem>
            </ToggleGroup>

            <RangeControl
              display={props.threshold.toFixed(2)}
              label="Decision threshold"
              onChange={props.onThreshold}
              step={0.01}
              value={props.threshold}
            />
            {props.outputMode === "overlay" && (
              <RangeControl
                display={`${Math.round(props.overlayAlpha * 100)}%`}
                label="Overlay opacity"
                onChange={props.onOverlayAlpha}
                step={0.05}
                value={props.overlayAlpha}
              />
            )}
          </ControlSection>
        </div>
      </ScrollArea>

      <div className="space-y-3 border-t bg-sidebar px-5 py-4">
        {props.error && (
          <Alert variant="destructive">
            <AlertCircle aria-hidden="true" />
            <AlertTitle>Analysis unavailable</AlertTitle>
            <AlertDescription>{props.error}</AlertDescription>
          </Alert>
        )}
        <Button
          className="h-11 w-full justify-start px-4"
          disabled={!readyToRun}
          onClick={props.onSubmit}
          type="button"
        >
          {props.running ? (
            <><span className="analysis-spinner" /> Processing native resolution</>
          ) : (
            <><Sparkles aria-hidden="true" /> Run segmentation</>
          )}
        </Button>
        <p className="flex items-center justify-center gap-1.5 text-[0.7rem] text-muted-foreground">
          <LockKeyhole aria-hidden="true" className="size-3" /> Sent only to your configured inference server
        </p>
      </div>
    </aside>
  );
}

function ControlSection({
  title,
  description,
  children,
}: {
  title: string;
  description: string;
  children: React.ReactNode;
}) {
  return (
    <section>
      <div className="mb-3">
        <h2 className="text-sm font-semibold">{title}</h2>
        <p className="mt-0.5 text-xs text-muted-foreground">{description}</p>
      </div>
      {children}
    </section>
  );
}

function SetupState({ active, label }: { active: boolean; label: string }) {
  return (
    <span className="flex items-center gap-1.5 text-[0.68rem] font-medium text-muted-foreground">
      <span className={cn("size-1.5 rounded-full bg-border", active && "bg-ready")} />
      {label}
    </span>
  );
}

function ModelSummary({ model }: { model: ModelMetadata }) {
  return (
    <div className="mt-3 rounded-xl bg-muted/55 p-3.5">
      <div className="flex items-center justify-between gap-2">
        <span className="flex items-center gap-1.5 text-xs font-medium text-ready">
          <Check aria-hidden="true" className="size-3.5" /> Registered artifact
        </span>
        <Badge variant="secondary">{model.architecture.replace("_", "-")}</Badge>
      </div>
      <dl className="mt-3 grid grid-cols-2 gap-x-4 gap-y-3">
        <ModelFact label="Parameters" value={formatParameters(model.parameters)} />
        <ModelFact label="Validation Dice" value={model.validation_dice?.toFixed(4) ?? "—"} />
        <ModelFact label="Tile / overlap" value={`${model.tile} / ${model.overlap}px`} />
        <ModelFact label="Checkpoint" value={`${model.checkpoint_sha256.slice(0, 8)}…`} />
      </dl>
    </div>
  );
}

function ModelFact({ label, value }: { label: string; value: string }) {
  return (
    <div className="min-w-0">
      <dt className="text-[0.65rem] text-muted-foreground">{label}</dt>
      <dd className="mt-0.5 truncate font-mono text-xs tabular-nums" title={value}>{value}</dd>
    </div>
  );
}

function RangeControl({
  label,
  value,
  display,
  step,
  onChange,
}: {
  label: string;
  value: number;
  display: string;
  step: number;
  onChange: (value: number) => void;
}) {
  return (
    <div className="mt-4">
      <div className="mb-2 flex items-center justify-between gap-3 text-xs">
        <span className="text-muted-foreground">{label}</span>
        <output className="font-mono font-medium tabular-nums text-foreground">{display}</output>
      </div>
      <Slider
        aria-label={label}
        max={1}
        min={0}
        onValueChange={([next]) => onChange(next)}
        step={step}
        value={[value]}
      />
    </div>
  );
}

function formatParameters(value: number): string {
  return new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 2 }).format(value);
}

function formatBytes(value: number): string {
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KB`;
  return `${(value / 1024 / 1024).toFixed(2)} MB`;
}
