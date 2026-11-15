import { cn } from "@/lib/utils";

interface RiskBarProps {
  label: string;
  value: number;
  max?: number;
  thresholds?: Array<{ max: number; color: string; label: string }>;
  showValue?: boolean;
  className?: string;
}

const defaultThresholds = [
  { max: 40, color: "bg-emerald-500", label: "Low" },
  { max: 60, color: "bg-amber-500", label: "Medium" },
  { max: 100, color: "bg-red-500", label: "High" },
];

export function RiskBar({
  label,
  value,
  max = 100,
  thresholds = defaultThresholds,
  showValue = true,
  className,
}: RiskBarProps) {
  const percentage = Math.min(100, (value / max) * 100);
  const activeThreshold = thresholds.find((t) => percentage <= t.max) || thresholds[thresholds.length - 1];

  return (
    <div className={cn(className)}>
      <div className="flex justify-between text-sm mb-1 gap-2">
        <span className="text-muted-foreground truncate">{label}</span>
        {showValue && <span className="shrink-0">{value}%</span>}
      </div>
      <div className="h-2 bg-white/5 rounded-full overflow-hidden" role="progressbar" aria-valuenow={value} aria-valuemin={0} aria-valuemax={max} aria-label={`${label} risk level: ${activeThreshold.label}`}>
        <div
          className={cn("h-full rounded-full transition-all duration-500", activeThreshold.color)}
          style={{ width: `${percentage}%` }}
        />
      </div>
    </div>
  );
}

interface RiskBarsProps {
  items: Array<{
    label: string;
    value: number;
    max?: number;
  }>;
  className?: string;
}

export function RiskBars({ items, className }: RiskBarsProps) {
  return (
    <div className={cn("glass rounded-xl p-4 overflow-hidden", className)}>
      <h3 className="font-medium mb-4">Risk Analysis</h3>
      <div className="space-y-3">
        {items.map((item) => (
          <RiskBar key={item.label} label={item.label} value={item.value} max={item.max} />
        ))}
      </div>
    </div>
  );
}