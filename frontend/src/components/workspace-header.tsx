import { Activity, CircleHelp, FlaskConical, ShieldCheck } from "lucide-react";

import { RetinaMark } from "@/components/retina-mark";
import { ThemeSwitch } from "@/components/theme-switch";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import type { HealthResponse } from "@/lib/types";

export function WorkspaceHeader({ health, pending }: { health?: HealthResponse; pending: boolean }) {
  const ready = health?.status === "ready";

  return (
    <header className="flex h-16 shrink-0 items-center justify-between border-b bg-card px-3 sm:px-5">
      <div className="flex min-w-0 items-center gap-3">
        <span className="brand-mark" aria-hidden="true">
          <RetinaMark />
        </span>
        <div className="min-w-0 leading-tight">
          <div className="flex items-center gap-2">
            <strong className="truncate text-[0.95rem] tracking-[-0.02em]">RetinaVessel AI</strong>
            <Badge className="hidden border-primary/20 bg-primary/10 text-primary sm:inline-flex" variant="outline">
              Research
            </Badge>
          </div>
          <span className="hidden text-xs text-muted-foreground sm:block">Vessel segmentation workspace</span>
        </div>
      </div>

      <div className="flex items-center gap-1.5 sm:gap-2">
        <div className="hidden items-center gap-2 border-r pr-3 text-xs text-muted-foreground lg:flex">
          <ShieldCheck aria-hidden="true" className="size-4 text-warning" />
          <span>Research use only · not a medical device</span>
        </div>

        <div
          className="flex items-center gap-2 rounded-lg border bg-background/70 px-2.5 py-1.5"
          role="status"
        >
          <span className={`status-dot ${ready ? "is-ready" : ""}`} aria-hidden="true" />
          <Activity aria-hidden="true" className="hidden size-4 text-muted-foreground sm:block" />
          <span className="flex flex-col leading-none">
            <strong className="text-xs font-medium">
              {ready ? "Inference ready" : pending ? "Connecting" : "Unavailable"}
            </strong>
            <small className="mt-1 hidden text-[0.65rem] text-muted-foreground md:block">
              {ready
                ? `${health.device.toUpperCase()} · ${health.model_count} model${health.model_count === 1 ? "" : "s"}`
                : "FastAPI service"}
            </small>
          </span>
        </div>

        <ThemeSwitch />
        <Tooltip>
          <TooltipTrigger asChild>
            <Button aria-label="About this workspace" className="text-muted-foreground" size="icon" variant="ghost">
              <CircleHelp aria-hidden="true" />
            </Button>
          </TooltipTrigger>
          <TooltipContent className="max-w-72" sideOffset={8}>
            <span className="mb-1 flex items-center gap-1.5 font-medium">
              <FlaskConical className="size-3.5" /> Research prototype
            </span>
            This workspace segments retinal vessels. It does not diagnose eye disease or support clinical decisions.
          </TooltipContent>
        </Tooltip>
      </div>
    </header>
  );
}
