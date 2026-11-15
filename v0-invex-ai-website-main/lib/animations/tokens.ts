export const animationTokens = {
  duration: {
    instant: 0.05,
    fast: 0.15,
    normal: 0.25,
    slow: 0.4,
    slower: 0.6,
    slowest: 0.8,
  },

  easing: {
    standard: [0.4, 0, 0.2, 1] as const,
    expressive: [0.4, 0, 0.6, 1] as const,
    easeOut: [0, 0, 0.2, 1] as const,
    spring: { type: "spring", stiffness: 300, damping: 30 } as const,
    springGentle: { type: "spring", stiffness: 200, damping: 20 } as const,
  },

  stagger: {
    item: 0.08,
    group: 0.15,
    section: 0.2,
  },

  inView: {
    margin: "-100px",
    once: true,
  },
} as const;

export type AnimationDuration = keyof typeof animationTokens.duration;
export type AnimationEasing = keyof typeof animationTokens.easing;
export type AnimationStagger = keyof typeof animationTokens.stagger;