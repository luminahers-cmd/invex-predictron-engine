import { cn } from "@/lib/utils";
import { LucideIcon } from "lucide-react";

interface IconBadgeProps {
  icon: LucideIcon;
  size?: "sm" | "md" | "lg" | "xl";
  variant?: "primary" | "emerald" | "amber" | "red" | "blue" | "purple" | "muted";
  className?: string;
  "aria-label"?: string;
}

const sizeClasses = {
  sm: "w-6 h-6",
  md: "w-8 h-8",
  lg: "w-10 h-10",
  xl: "w-12 h-12",
};

const iconSizeClasses = {
  sm: "w-3 h-3",
  md: "w-4 h-4",
  lg: "w-5 h-5",
  xl: "w-6 h-6",
};

const variantClasses = {
  primary: "bg-primary/10 text-primary border-primary/20",
  emerald: "bg-emerald-500/10 text-emerald-500 border-emerald-500/20",
  amber: "bg-amber-500/10 text-amber-500 border-amber-500/20",
  red: "bg-red-500/10 text-red-500 border-red-500/20",
  blue: "bg-blue-500/10 text-blue-500 border-blue-500/20",
  purple: "bg-purple-500/10 text-purple-500 border-purple-500/20",
  muted: "bg-white/5 text-muted-foreground border-white/10",
};

export function IconBadge({
  icon: Icon,
  size = "md",
  variant = "primary",
  className,
  "aria-label": ariaLabel,
}: IconBadgeProps) {
  return (
    <div
      className={cn(
        "flex items-center justify-center rounded-lg border",
        sizeClasses[size],
        variantClasses[variant],
        className
      )}
      role="img"
      aria-label={ariaLabel}
    >
      <Icon className={cn(iconSizeClasses[size], "shrink-0")} aria-hidden="true" />
    </div>
  );
}

export function IconBadgeCircle({
  icon: Icon,
  size = "md",
  variant = "primary",
  className,
  "aria-label": ariaLabel,
}: IconBadgeProps) {
  const circleSizeClasses = {
    sm: "w-6 h-6",
    md: "w-8 h-8",
    lg: "w-10 h-10",
    xl: "w-12 h-12",
  };

  return (
    <div
      className={cn(
        "flex items-center justify-center rounded-full border",
        circleSizeClasses[size],
        variantClasses[variant],
        className
      )}
      role="img"
      aria-label={ariaLabel}
    >
      <Icon className={cn(iconSizeClasses[size], "shrink-0")} aria-hidden="true" />
    </div>
  );
}