import { useEffect, useRef, useCallback } from "react";

export function useReducedMotion(): boolean {
  const [prefersReduced, setPrefersReduced] = useState(false);

  useEffect(() => {
    const mediaQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
    setPrefersReduced(mediaQuery.matches);

    const handler = (event: MediaQueryListEvent) => {
      setPrefersReduced(event.matches);
    };

    mediaQuery.addEventListener("change", handler);
    return () => mediaQuery.removeEventListener("change", handler);
  }, []);

  return prefersReduced;
}

import { useState } from "react";

export function getMotionProps(prefersReducedMotion: boolean) {
  if (prefersReducedMotion) {
    return { initial: false, animate: false, exit: false, transition: { duration: 0 } };
  }
  return {};
}

export function createFocusTrap(containerRef: React.RefObject<HTMLElement>) {
  const handleKeyDown = (event: KeyboardEvent) => {
    if (event.key !== "Tab") return;

    const container = containerRef.current;
    if (!container) return;

    const focusableElements = container.querySelectorAll<HTMLElement>(
      'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])'
    );

    const firstElement = focusableElements[0];
    const lastElement = focusableElements[focusableElements.length - 1];

    if (event.shiftKey) {
      if (document.activeElement === firstElement) {
        event.preventDefault();
        lastElement?.focus();
      }
    } else {
      if (document.activeElement === lastElement) {
        event.preventDefault();
        firstElement?.focus();
      }
    }
  };

  return handleKeyDown;
}

export function useFocusTrap(isActive: boolean, containerRef: React.RefObject<HTMLElement>) {
  const handleKeyDown = useCallback(
    (event: KeyboardEvent) => {
      if (!isActive || event.key !== "Tab") return;

      const container = containerRef.current;
      if (!container) return;

      const focusableElements = container.querySelectorAll<HTMLElement>(
        'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])'
      );

      const firstElement = focusableElements[0];
      const lastElement = focusableElements[focusableElements.length - 1];

      if (event.shiftKey) {
        if (document.activeElement === firstElement) {
          event.preventDefault();
          lastElement?.focus();
        }
      } else {
        if (document.activeElement === lastElement) {
          event.preventDefault();
          firstElement?.focus();
        }
      }
    },
    [isActive, containerRef]
  );

  useEffect(() => {
    if (isActive) {
      document.addEventListener("keydown", handleKeyDown);
      const container = containerRef.current;
      const firstFocusable = container?.querySelector<HTMLElement>(
        'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])'
      );
      firstFocusable?.focus();
    }
    return () => document.removeEventListener("keydown", handleKeyDown);
  }, [isActive, handleKeyDown, containerRef]);
}

let focusStack: HTMLElement[] = [];

export function saveFocus(element?: HTMLElement) {
  const active = element || (document.activeElement as HTMLElement);
  if (active && active !== document.body) {
    focusStack.push(active);
  }
}

export function restoreFocus() {
  const previous = focusStack.pop();
  if (previous && document.body.contains(previous)) {
    previous.focus();
  }
}

export function clearFocusStack() {
  focusStack = [];
}