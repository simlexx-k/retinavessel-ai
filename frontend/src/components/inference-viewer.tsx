"use client";
/* eslint-disable @next/next/no-img-element -- local object URLs cannot use next/image */

import {
  Columns2,
  ImageIcon,
  Maximize2,
  RotateCcw,
  ScanLine,
  Trash2,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import {
  ReactCompareSlider,
  ReactCompareSliderHandle,
  ReactCompareSliderImage,
} from "react-compare-slider";
import { useState } from "react";

import type { OutputMode } from "@/components/analysis-controls";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";

type ViewerMode = "compare" | "source" | "result";

type InferenceViewerProps = {
  sourceUrl: string | null;
  resultUrl: string | null;
  sourceName: string | null;
  resultMode: OutputMode | null;
  running: boolean;
  onClear: () => void;
};

export function InferenceViewer(props: InferenceViewerProps) {
  const [view, setView] = useState<ViewerMode>(props.resultUrl ? "compare" : "source");
  const [zoom, setZoom] = useState(1);
  const resultLabel = props.resultMode === "mask" ? "Binary mask" : "Vessel overlay";

  return (
    <section className="flex h-full min-h-[36rem] flex-col overflow-hidden bg-card" aria-label="Image inspection workspace">
      <div className="flex flex-col gap-3 border-b px-3 py-3 sm:px-4 lg:flex-row lg:items-center lg:justify-between">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <h2 className="truncate text-sm font-semibold">{props.sourceName || "Inspection viewport"}</h2>
            {props.sourceUrl && <Badge variant="secondary">Local source</Badge>}
          </div>
          <p className="mt-0.5 text-xs text-muted-foreground">
            {props.sourceUrl ? "Aligned native-resolution image review" : "Load a fundus image to begin"}
          </p>
        </div>

        <div className="flex items-center justify-between gap-2">
          <Tabs onValueChange={(value) => setView(value as ViewerMode)} value={view}>
            <TabsList aria-label="Viewport display" className="h-9">
              <TabsTrigger value="source"><ImageIcon aria-hidden="true" /> Original</TabsTrigger>
              <TabsTrigger disabled={!props.resultUrl} value="compare"><Columns2 aria-hidden="true" /> Compare</TabsTrigger>
              <TabsTrigger disabled={!props.resultUrl} value="result"><ScanLine aria-hidden="true" /> Result</TabsTrigger>
            </TabsList>
          </Tabs>

          <div className="hidden items-center gap-0.5 border-l pl-2 sm:flex" aria-label="Viewport controls">
            <ToolButton
              disabled={zoom <= 0.75}
              label="Zoom out"
              onClick={() => setZoom((value) => Math.max(0.75, value - 0.25))}
            ><ZoomOut /></ToolButton>
            <span className="w-10 text-center font-mono text-[0.68rem] tabular-nums text-muted-foreground">
              {Math.round(zoom * 100)}%
            </span>
            <ToolButton
              disabled={zoom >= 2}
              label="Zoom in"
              onClick={() => setZoom((value) => Math.min(2, value + 0.25))}
            ><ZoomIn /></ToolButton>
            <ToolButton label="Fit image" onClick={() => setZoom(1)}><Maximize2 /></ToolButton>
            <ToolButton
              label="Reset viewport"
              onClick={() => {
                setZoom(1);
                setView(props.resultUrl ? "compare" : "source");
              }}
            ><RotateCcw /></ToolButton>
            {props.sourceUrl && (
              <ToolButton label="Remove image" onClick={props.onClear}><Trash2 /></ToolButton>
            )}
          </div>
        </div>
      </div>

      <div className="viewer-canvas relative flex min-h-0 flex-1 items-center justify-center overflow-hidden">
        {!props.sourceUrl ? (
          <EmptyViewport />
        ) : (
          <motion.div
            animate={{ scale: zoom }}
            className="flex h-[calc(100%-3rem)] w-[calc(100%-3rem)] items-center justify-center"
            transition={{ type: "spring", stiffness: 260, damping: 28 }}
          >
            {view === "source" && (
              <img className="h-full w-full object-contain" src={props.sourceUrl} alt="Original fundus photograph" />
            )}
            {view === "result" && props.resultUrl && (
              <img className="h-full w-full object-contain" src={props.resultUrl} alt={`${resultLabel} result`} />
            )}
            {view === "compare" && props.resultUrl && (
              <ReactCompareSlider
                className="h-full w-full"
                defaultPosition={50}
                handle={(
                  <ReactCompareSliderHandle
                    buttonStyle={{
                      backdropFilter: "none",
                      background: "var(--viewer-handle)",
                      border: "1px solid var(--viewer-handle-border)",
                      boxShadow: "0 8px 28px rgba(0,0,0,.28)",
                    }}
                  />
                )}
                itemOne={<ReactCompareSliderImage src={props.sourceUrl} alt="Original fundus photograph" style={{ objectFit: "contain" }} />}
                itemTwo={<ReactCompareSliderImage src={props.resultUrl} alt={`${resultLabel} result`} style={{ objectFit: "contain" }} />}
              />
            )}
          </motion.div>
        )}

        <AnimatePresence>
          {props.running && (
            <motion.div
              animate={{ opacity: 1 }}
              className="absolute inset-0 z-20 flex items-center justify-center bg-background/94"
              exit={{ opacity: 0 }}
              initial={{ opacity: 0 }}
            >
              <div className="w-[min(22rem,calc(100%-3rem))]">
                <span className="vascular-progress-mark" aria-hidden="true"><ScanLine /></span>
                <h3 className="mt-5 text-center text-base font-semibold">Tracing the vascular network</h3>
                <p className="mt-1.5 text-center text-sm text-muted-foreground">
                  Processing overlapping native-resolution tiles
                </p>
                <Progress className="analysis-progress is-indeterminate mt-5" value={null} />
              </div>
            </motion.div>
          )}
        </AnimatePresence>

        {props.sourceUrl && view !== "result" && (
          <Badge className="absolute bottom-4 left-4 bg-black/70 text-white" variant="secondary">Source</Badge>
        )}
        {props.resultUrl && view !== "source" && (
          <Badge className="absolute right-4 bottom-4 bg-vessel text-white">{resultLabel}</Badge>
        )}
      </div>

      <div className="flex min-h-10 items-center justify-between gap-3 border-t px-4 text-xs text-muted-foreground">
        <span>{props.resultUrl ? "Drag the divider to inspect vessel alignment." : "The image remains local until you run segmentation."}</span>
        <span className="hidden font-mono tabular-nums sm:block">Zoom {Math.round(zoom * 100)}%</span>
      </div>
    </section>
  );
}

function EmptyViewport() {
  return (
    <div className="flex max-w-sm flex-col items-center px-8 text-center">
      <div className="empty-vessel-mark" aria-hidden="true"><ScanLine /></div>
      <h3 className="mt-6 text-base font-semibold">Your image review starts here</h3>
      <p className="mt-2 text-sm leading-6 text-muted-foreground">
        Load a colour fundus photograph from the setup panel. The source and segmentation result will remain aligned in this viewport.
      </p>
      <span className="mt-5 font-mono text-[0.68rem] tracking-wide text-muted-foreground">
        PNG · JPEG · WEBP · TIFF · BMP
      </span>
    </div>
  );
}

function ToolButton({
  label,
  children,
  ...props
}: React.ButtonHTMLAttributes<HTMLButtonElement> & { label: string }) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Button aria-label={label} size="icon-sm" type="button" variant="ghost" {...props}>
          {children}
        </Button>
      </TooltipTrigger>
      <TooltipContent sideOffset={7}>{label}</TooltipContent>
    </Tooltip>
  );
}
