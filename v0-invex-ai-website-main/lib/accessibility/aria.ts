const idCounters: Record<string, number> = {};

export function generateId(prefix: string = "invex"): string {
  const counter = (idCounters[prefix] = (idCounters[prefix] || 0) + 1);
  return `${prefix}-${counter}`;
}

export function generateDescribedById(prefix: string = "invex"): string {
  return `${generateId(prefix)}-description`;
}

export function generateLabelledById(prefix: string = "invex"): string {
  return `${generateId(prefix)}-label`;
}

export function useAriaId(prefix?: string): string {
  const idRef = useRef<string>();
  if (!idRef.current) {
    idRef.current = generateId(prefix);
  }
  return idRef.current;
}

import { useRef } from "react";

export function useAriaIds(...prefixes: string[]): string[] {
  return prefixes.map((prefix) => {
    const idRef = useRef<string>();
    if (!idRef.current) {
      idRef.current = generateId(prefix);
    }
    return idRef.current;
  });
}

export function createLiveRegion(assertive = false) {
  const id = generateId("live-region");
  const region = document.createElement("div");
  region.id = id;
  region.setAttribute("role", assertive ? "alert" : "status");
  region.setAttribute("aria-live", assertive ? "assertive" : "polite");
  region.setAttribute("aria-atomic", "true");
  region.className = "sr-only";
  document.body.appendChild(region);
  return { id, element: region };
}

export function announce(message: string, assertive = false) {
  const { element } = createLiveRegion(assertive);
  element.textContent = message;
  setTimeout(() => element.remove(), 1000);
}

export const srOnly = "sr-only";

export function visuallyHidden(): React.CSSProperties {
  return {
    position: "absolute",
    width: "1px",
    height: "1px",
    padding: "0",
    margin: "-1px",
    overflow: "hidden",
    clip: "rect(0, 0, 0, 0)",
    whiteSpace: "nowrap",
    border: "0",
  };
}