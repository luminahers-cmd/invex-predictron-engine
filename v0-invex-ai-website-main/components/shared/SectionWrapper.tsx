import { cn } from "@/lib/utils";
import { motion, HTMLMotionProps } from "framer-motion";
import { animationTokens, motionVariants } from "@/lib/animations";

interface SectionWrapperProps extends Omit<HTMLMotionProps<"section">, "children"> {
  id?: string;
  "aria-labelledby"?: string;
  className?: string;
  children: React.ReactNode;
  variant?: "default" | "gradient-top" | "gradient-center" | "gradient-bottom" | "gradient-top-right" | "gradient-bottom-left";
  containerClassName?: string;
  animate?: boolean;
}

const gradientVariants = {
  default: "",
  "gradient-top": "bg-[radial-gradient(ellipse_at_top,_var(--tw-gradient-stops))] from-primary/5 via-transparent to-transparent",
  "gradient-center": "bg-[radial-gradient(ellipse_at_center,_var(--tw-gradient-stops))] from-primary/3 via-transparent to-transparent",
  "gradient-bottom": "bg-[radial-gradient(ellipse_at_bottom,_var(--tw-gradient-stops))] from-primary/5 via-transparent to-transparent",
  "gradient-top-right": "bg-[radial-gradient(ellipse_at_top_right,_var(--tw-gradient-stops))] from-accent/5 via-transparent to-transparent",
  "gradient-bottom-left": "bg-[radial-gradient(ellipse_at_bottom_left,_var(--tw-gradient-stops))] from-accent/5 via-transparent to-transparent",
};

export function SectionWrapper({
  id,
  "aria-labelledby": ariaLabelledBy,
  className,
  children,
  variant = "default",
  containerClassName,
  animate = true,
  ...props
}: SectionWrapperProps) {
  const gradientClass = gradientVariants[variant];

  return (
    <motion.section
      id={id}
      aria-labelledby={ariaLabelledBy}
      className={cn("relative py-24 px-4 overflow-hidden", gradientClass, className)}
      variants={motionVariants.section}
      initial={animate ? "initial" : false}
      animate={animate ? "animate" : false}
      viewport={animationTokens.inView}
      {...props}
    >
      {gradientClass && <div className="absolute inset-0" aria-hidden="true" />}
      <div className={cn("max-w-7xl mx-auto relative", containerClassName)}>
        {children}
      </div>
    </motion.section>
  );
}

export function SectionHeader({
  label,
  title,
  subtitle,
  className,
}: {
  label?: string;
  title: string;
  subtitle?: string;
  className?: string;
}) {
  return (
    <motion.div
      className={cn("text-center mb-16", className)}
      variants={motionVariants.staggerContainer}
    >
      {label && (
        <motion.span
          className="inline-block px-4 py-1.5 text-xs font-medium tracking-wider uppercase text-primary bg-primary/10 rounded-full mb-4"
          variants={motionVariants.staggerItem}
        >
          {label}
        </motion.span>
      )}
      <motion.h2
        className="text-3xl sm:text-4xl lg:text-5xl font-semibold tracking-tight text-balance"
        variants={motionVariants.staggerItem}
      >
        {title}
        {subtitle && <br />}
        {subtitle && <span className="text-muted-foreground">{subtitle}</span>}
      </motion.h2>
      {subtitle && (
        <motion.p
          className="mt-4 text-lg text-muted-foreground max-w-2xl mx-auto text-pretty"
          variants={motionVariants.staggerItem}
        >
          {subtitle}
        </motion.p>
      )}
    </motion.div>
  );
}