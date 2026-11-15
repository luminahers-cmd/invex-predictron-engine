import { cn } from "@/lib/utils";

interface GlassCardProps extends React.HTMLAttributes<HTMLDivElement> {
  variant?: "default" | "strong";
  padding?: "none" | "sm" | "md" | "lg" | "xl";
  radius?: "none" | "sm" | "md" | "lg" | "xl" | "full";
}

const paddingClasses = {
  none: "",
  sm: "p-3",
  md: "p-4",
  lg: "p-6",
  xl: "p-8",
};

const radiusClasses = {
  none: "",
  sm: "rounded-lg",
  md: "rounded-xl",
  lg: "rounded-2xl",
  xl: "rounded-3xl",
  full: "rounded-full",
};

export function GlassCard({
  variant = "default",
  padding = "md",
  radius = "md",
  className,
  children,
  ...props
}: GlassCardProps) {
  return (
    <div
      className={cn(
        variant === "strong" ? "glass-strong" : "glass",
        paddingClasses[padding],
        radiusClasses[radius],
        className
      )}
      {...props}
    >
      {children}
    </div>
  );
}

export function GlassCardStrong({ padding = "lg", radius = "lg", className, children, ...props }: Omit<GlassCardProps, "variant">) {
  return (
    <GlassCard variant="strong" padding={padding} radius={radius} className={className} {...props}>
      {children}
    </GlassCard>
  );
}