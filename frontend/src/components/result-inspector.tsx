"use client";

import {
  CheckCircle2,
  Clock3,
  Download,
  FileOutput,
  Gauge,
  Ruler,
  ShieldAlert,
  type LucideIcon,
} from "lucide-react";

import type { OutputMode } from "@/components/analysis-controls";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Separator } from "@/components/ui/separator";
import type { InferenceMetadata, ModelMetadata } from "@/lib/types";

type ResultInspectorProps = {
  resultUrl: string | null;
  resultMode: OutputMode | null;
  sourceName: string | null;
  metadata: InferenceMetadata | null;
  model: ModelMetadata | null;
  running: boolean;
};

export function ResultInspector(props: ResultInspectorProps) {
  const resultLabel = props.resultMode === "mask" ? "Binary mask" : "Vessel overlay";
  const downloadName = `${stripExtension(props.sourceName || "retina")}_${props.resultMode || "segmentation"}.png`;

  return (
    <aside className="flex h-full min-h-0 flex-col bg-card" aria-label="Inference result details">
      <div className="border-b px-5 py-5">
        <div className="flex items-center justify-between gap-3">
          <h2 className="text-base font-semibold tracking-[-0.02em]">Run summary</h2>
          <Badge className={props.resultUrl ? "border-ready/25 bg-ready/10 text-ready" : ""} variant="outline">
            {props.running ? "Processing" : props.resultUrl ? "Complete" : "Waiting"}
          </Badge>
        </div>
        <p className="mt-1 text-xs leading-5 text-muted-foreground">
          Returned facts from the configured inference service.
        </p>
      </div>

      <ScrollArea className="min-h-0 flex-1">
        <div className="space-y-5 px-5 py-5">
          {props.resultUrl ? (
            <>
              <div className="rounded-xl bg-ready/8 p-4">
                <CheckCircle2 aria-hidden="true" className="size-5 text-ready" />
                <h3 className="mt-3 text-sm font-semibold">Segmentation ready</h3>
                <p className="mt-1 text-xs leading-5 text-muted-foreground">
                  Inspect the aligned result before exporting it for research use.
                </p>
              </div>
              <Button asChild className="h-10 w-full">
                <a download={downloadName} href={props.resultUrl}>
                  <Download aria-hidden="true" /> Download PNG
                </a>
              </Button>
            </>
          ) : (
            <div className="rounded-xl bg-muted/45 p-4">
              <FileOutput aria-hidden="true" className="size-5 text-muted-foreground" />
              <h3 className="mt-3 text-sm font-semibold">No result yet</h3>
              <p className="mt-1 text-xs leading-5 text-muted-foreground">
                Complete setup and run segmentation. Resolution, latency, threshold, and model identity will appear here.
              </p>
            </div>
          )}

          <Separator />

          <section aria-labelledby="inference-facts-heading">
            <h3 id="inference-facts-heading" className="text-sm font-semibold">Inference facts</h3>
            <dl className="mt-3 space-y-1">
              <ResultFact icon={Ruler} label="Resolution" value={formatResolution(props.metadata)} />
              <ResultFact icon={Clock3} label="Inference time" value={formatInference(props.metadata)} />
              <ResultFact icon={Gauge} label="Threshold" value={props.metadata?.threshold?.toFixed(2) ?? "—"} />
              <ResultFact icon={FileOutput} label="Output" value={props.resultUrl ? resultLabel : "—"} />
            </dl>
          </section>

          <Separator />

          <section aria-labelledby="active-model-heading">
            <h3 id="active-model-heading" className="text-sm font-semibold">Active model</h3>
            <dl className="mt-3 space-y-3">
              <TextFact label="Model ID" value={props.metadata?.modelId || props.model?.id || "—"} />
              <TextFact label="Architecture" value={props.model?.architecture.replace("_", "-") || "—"} />
              <TextFact label="Parameters" value={props.model ? props.model.parameters.toLocaleString() : "—"} />
              <TextFact label="Validation Dice" value={props.model?.validation_dice?.toFixed(4) ?? "—"} />
            </dl>
          </section>

          <Alert>
            <ShieldAlert aria-hidden="true" />
            <AlertTitle>Interpretation boundary</AlertTitle>
            <AlertDescription>
              Vessel pixels are research output, not a diagnosis, screening result, or clinical measurement.
            </AlertDescription>
          </Alert>
        </div>
      </ScrollArea>
    </aside>
  );
}

function ResultFact({
  icon: Icon,
  label,
  value,
}: {
  icon: LucideIcon;
  label: string;
  value: string;
}) {
  return (
    <div className="flex items-center gap-3 rounded-lg px-2 py-2">
      <Icon aria-hidden="true" className="size-4 text-muted-foreground" />
      <dt className="flex-1 text-xs text-muted-foreground">{label}</dt>
      <dd className="max-w-[9rem] truncate font-mono text-xs font-medium tabular-nums" title={value}>{value}</dd>
    </div>
  );
}

function TextFact({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <dt className="text-[0.68rem] text-muted-foreground">{label}</dt>
      <dd className="mt-1 break-words font-mono text-xs tabular-nums" title={value}>{value}</dd>
    </div>
  );
}

function formatResolution(metadata: InferenceMetadata | null): string {
  return metadata?.width && metadata.height ? `${metadata.width} × ${metadata.height}` : "—";
}

function formatInference(metadata: InferenceMetadata | null): string {
  return metadata?.inferenceMs === null || metadata?.inferenceMs === undefined
    ? "—"
    : `${(metadata.inferenceMs / 1000).toFixed(2)} s`;
}

function stripExtension(filename: string): string {
  return filename.replace(/\.[^.]+$/, "");
}
