"use client";

import { useReducedMotion } from "./use-reduced-motion";
import { animationTokens, motionVariants } from "@/lib/animations";

export function useAnimation() {
  const prefersReducedMotion = useReducedMotion();

  const getTransition = (durationKey: keyof typeof animationTokens.duration = "normal") => {
    if (prefersReducedMotion) return { duration: 0 };
    return { duration: animationTokens.duration[durationKey], ease: animationTokens.easing.standard };
  };

  const getStaggerTransition = (delay: number = animationTokens.stagger.item) => {
    if (prefersReducedMotion) return { delay: 0 };
    return { delay };
  };

  return {
    prefersReducedMotion,
    tokens: animationTokens,
    variants: motionVariants,
    getTransition,
    getStaggerTransition,
    motionProps: prefersReducedMotion
      ? { initial: false, animate: false, exit: false, transition: { duration: 0 } }
      : {},
  };
}

export function useStaggeredAnimation(index: number, baseDelay = 0.5, staggerDelay = 0.1) {
  const prefersReducedMotion = useReducedMotion();

  if (prefersReducedMotion) {
    return { initial: false, animate: false, transition: { duration: 0 } };
  }

  return {
    initial: { opacity: 0, y: 20 },
    animate: { opacity: 1, y: 0 },
    transition: { delay: baseDelay + index * staggerDelay },
  };
}

export function useInViewAnimation(options = {}) {
  const prefersReducedMotion = useReducedMotion();

  if (prefersReducedMotion) {
    return { initial: false, animate: false, viewport: { once: true, margin: "-100px" } };
  }

  return {
    initial: { opacity: 0, y: 20 },
    animate: { opacity: 1, y: 0 },
    transition: { duration: 0.6, ease: [0.4, 0, 0.2, 1] },
    viewport: { once: true, margin: "-100px", ...options },
  };
}