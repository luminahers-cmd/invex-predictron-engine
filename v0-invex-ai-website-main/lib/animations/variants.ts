import { animationTokens } from "./tokens";

export const motionVariants = {
  section: {
    initial: { opacity: 0, y: 20 },
    animate: { opacity: 1, y: 0 },
    transition: {
      duration: animationTokens.duration.slow,
      ease: animationTokens.easing.standard,
    },
  },

  staggerContainer: {
    animate: {
      transition: { staggerChildren: animationTokens.stagger.item },
    },
  },

  staggerItem: {
    initial: { opacity: 0, y: 16 },
    animate: { opacity: 1, y: 0 },
    transition: {
      duration: animationTokens.duration.normal,
      ease: animationTokens.easing.easeOut,
    },
  },

  cardHover: {
    scale: 1.02,
    transition: {
      duration: animationTokens.duration.fast,
      ease: animationTokens.easing.easeOut,
    },
  },

  modalBackdrop: {
    initial: { opacity: 0 },
    animate: { opacity: 1 },
    exit: { opacity: 0 },
    transition: { duration: animationTokens.duration.fast },
  },

  modalContent: {
    initial: { opacity: 0, scale: 0.95, y: 20 },
    animate: { opacity: 1, scale: 1, y: 0 },
    exit: { opacity: 0, scale: 0.95, y: 20 },
    transition: {
      duration: animationTokens.duration.normal,
      ease: animationTokens.easing.standard,
    },
  },

  successIcon: {
    initial: { scale: 0 },
    animate: { scale: 1 },
    transition: { type: "spring", stiffness: 200, damping: 15, delay: 0.1 },
  },

  fadeIn: {
    initial: { opacity: 0 },
    animate: { opacity: 1 },
    exit: { opacity: 0 },
    transition: { duration: animationTokens.duration.normal },
  },

  slideUp: {
    initial: { opacity: 0, y: 20 },
    animate: { opacity: 1, y: 0 },
    exit: { opacity: 0, y: -20 },
    transition: { duration: animationTokens.duration.normal, ease: animationTokens.easing.easeOut },
  },

  scaleIn: {
    initial: { opacity: 0, scale: 0.95 },
    animate: { opacity: 1, scale: 1 },
    exit: { opacity: 0, scale: 0.95 },
    transition: { duration: animationTokens.duration.fast, ease: animationTokens.easing.easeOut },
  },
} as const;

export type MotionVariantKey = keyof typeof motionVariants;