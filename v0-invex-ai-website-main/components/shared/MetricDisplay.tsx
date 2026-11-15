import { cn } from "@/lib/utils";
import { TrendIndicator } from "./TrendIndicator";

interface MetricDisplayProps {
  label: string;
  value: string | number;
  change?: string;
  trend?: "up" | "down" | "neutral";
  icon?: React.ReactNode;
  className?: string;
  valueClassName?: string;
  labelClassName?: string;
}

export function MetricDisplay({
  label,
  value,
  change,
  trend,
  icon,
  className,
  valueClassName,
  labelClassName,
}: MetricDisplayProps) {
  return (
    <div className={cn("glass rounded-xl p-4 overflow-hidden", className)}>
      <div className="flex items-center justify-between gap-2 mb-2">
        <p className={cn("text-xs text-muted-foreground truncate", labelClassName)}>{label}</p>
        {icon && <span className="shrink-0 text-primary">{icon}</span>}
      </div>
      <div className="flex items-end justify-between gap-2">
        <span className={cn("text-xl sm:text-2xl font-semibold truncate", valueClassName)}>
          {value}
        </span>
        {change && (
          <TrendIndicator trend={trend || "neutral"} value={change} showIcon={true} />
        )}
      </div>
    </div>
  );
}

interface KPICardProps extends MetricDisplayProps {
  index?: number;
  staggerDelay?: number;
}

export function KPICard({
  label,
  value,
  change,
  trend,
  icon,
  index = 0,
  staggerDelay = 0.1,
  className,
  ...props
}: KPICardProps) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay: 0.5 + index * staggerDelay }}
      className={cn("glass rounded-xl p-4 overflow-hidden", className)}
    >
      <div className="flex items-center justify-between gap-2 mb-2">
        <p className="text-xs text-muted-foreground truncate">{label}</p>
        {icon && <span className="shrink-0 text-primary">{icon}</span>}
      </div>
      <div className="flex items-end justify-between gap-2">
        <span className="text-xl sm:text-2xl font-semibold truncate">{value}</span>
        {change && <TrendIndicator trend={trend || "neutral"} value={change} showIcon={true} />}
      </div>
    </motion.div>
  );
}

import { motion } from "framer-motion";