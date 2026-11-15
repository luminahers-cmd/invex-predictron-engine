import { cn } from "@/lib/utils";
import { TrendingUp, TrendingDown } from "lucide-react";

interface TrendIndicatorProps {
  trend: "up" | "down" | "neutral";
  value: string;
  showIcon?: boolean;
  className?: string;
  "aria-label"?: string;
}

export function TrendIndicator({
  trend,
  value,
  showIcon = true,
  className,
  "aria-label": ariaLabel,
}: TrendIndicatorProps) {
  const trendStyles = {
    up: "text-emerald-400",
    down: "text-red-400",
    neutral: "text-muted-foreground",
  };

  const trendLabels = {
    up: "increasing",
    down: "decreasing",
    neutral: "unchanged",
  };

  const ariaLabelText = ariaLabel || `${value}, ${trendLabels[trend]}`;

  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 text-xs font-medium shrink-0",
        trendStyles[trend],
        className
      )}
      aria-label={ariaLabelText}
    >
      {showIcon && trend !== "neutral" && (
        <span aria-hidden="true">
          {trend === "up" ? <TrendingUp className="w-3 h-3" /> : <TrendingDown className="w-3 h-3" />}
        </span>
      )}
      {showIcon && trend === "neutral" && <span aria-hidden="true">—</span>}
      <span>{value}</span>
    </span>
  );
}

interface TrendBadgeProps {
  trend: "up" | "down" | "neutral";
  label: string;
  className?: string;
}

export function TrendBadge({ trend, label, className }: TrendBadgeProps) {
  const trendStyles = {
    up: "bg-emerald-500/10 text-emerald-400 border-emerald-500/20",
    down: "bg-red-500/10 text-red-400 border-red-500/20",
    neutral: "bg-white/5 text-muted-foreground border-white/10",
  };

  const trendIcons = {
    up: <TrendingUp className="w-3 h-3" />,
    down: <TrendingDown className="w-3 h-3" />,
    neutral: <span>—</span>,
  };

  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 px-2 py-1 rounded-full text-xs font-medium border",
        trendStyles[trend],
        className
      )}
    >
      {trendIcons[trend]}
      {label}
    </span>
  );
}