"use client";

import { Check, Monitor, Moon, Sun } from "lucide-react";
import { useTheme } from "next-themes";
import { useSyncExternalStore } from "react";

import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";

const themeOptions = [
  { value: "dark", label: "Dark", description: "Dim viewing environment", icon: Moon },
  { value: "light", label: "Light", description: "Bright viewing environment", icon: Sun },
  { value: "system", label: "System", description: "Follow this device", icon: Monitor },
] as const;

const subscribe = () => () => undefined;

export function ThemeSwitch() {
  const mounted = useSyncExternalStore(subscribe, () => true, () => false);
  const { theme, setTheme } = useTheme();
  const activeTheme = mounted ? theme ?? "dark" : "dark";
  const ActiveIcon = themeOptions.find((option) => option.value === activeTheme)?.icon ?? Moon;

  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button
          aria-label={`Color theme: ${activeTheme}`}
          className="text-muted-foreground"
          size="icon"
          variant="ghost"
        >
          <ActiveIcon aria-hidden="true" />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-64">
        <DropdownMenuLabel>Viewing theme</DropdownMenuLabel>
        <DropdownMenuSeparator />
        {themeOptions.map(({ value, label, description, icon: Icon }) => (
          <DropdownMenuItem
            className="items-start gap-3 py-2.5"
            key={value}
            onSelect={() => setTheme(value)}
          >
            <Icon aria-hidden="true" className="mt-0.5 text-muted-foreground" />
            <span className="flex min-w-0 flex-1 flex-col">
              <span>{label}</span>
              <span className="text-xs font-normal text-muted-foreground">{description}</span>
            </span>
            {activeTheme === value && <Check aria-hidden="true" className="mt-0.5 text-primary" />}
          </DropdownMenuItem>
        ))}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
