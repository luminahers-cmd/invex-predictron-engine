import { cn } from "@/lib/utils";

interface AlertItemProps {
  type: "warning" | "info" | "success" | "error" | "high" | "medium" | "low";
  message: string;
  time: string;
  title?: string;
  className?: string;
  onClick?: () => void;
}

const typeStyles = {
  warning: "bg-amber-500",
  info: "bg-primary",
  success: "bg-emerald-500",
  error: "bg-red-500",
  high: "bg-red-500",
  medium: "bg-amber-500",
  low: "bg-emerald-500",
};

const typeLabels = {
  warning: "Warning",
  info: "Information",
  success: "Success",
  error: "Error",
  high: "High priority",
  medium: "Medium priority",
  low: "Low priority",
};

export function AlertItem({
  type,
  message,
  time,
  title,
  className,
  onClick,
}: AlertItemProps) {
  const isInteractive = typeof onClick === "function";

  return (
    <div
      className={cn(
        "flex items-start gap-3 p-2 rounded-lg hover:bg-white/5 transition-colors",
        isInteractive && "cursor-pointer",
        className
      )}
      onClick={onClick}
      role={isInteractive ? "button" : undefined}
      tabIndex={isInteractive ? 0 : undefined}
      onKeyDown={isInteractive ? (e) => (e.key === "Enter" || e.key === " ") && onClick() : undefined}
    >
      <div
        className={cn("w-2 h-2 rounded-full mt-1.5 shrink-0", typeStyles[type])}
        aria-hidden="true"
      />
      <div className="flex-1 min-w-0">
        {title && <p className="text-xs font-medium mb-0.5">{title}</p>}
        <p className="text-sm line-clamp-2">{message}</p>
        <p className="text-xs text-muted-foreground">{time}</p>
      </div>
    </div>
  );
}

interface AlertListProps {
  alerts: Array<{
    type: AlertItemProps["type"];
    message: string;
    time: string;
    title?: string;
  }>;
  newCount?: number;
  title: string;
  className?: string;
  onAlertClick?: (alert: AlertItemProps) => void;
}

export function AlertList({
  alerts,
  newCount,
  title,
  className,
  onAlertClick,
}: AlertListProps) {
  return (
    <div className={cn("glass rounded-xl p-4 overflow-hidden", className)}>
      <div className="flex items-center justify-between mb-4 gap-2">
        <h3 className="font-medium truncate">{title}</h3>
        {newCount && newCount > 0 && (
          <span className="px-2 py-0.5 text-xs rounded-full bg-primary/20 text-primary shrink-0">
            {newCount} new
          </span>
        )}
      </div>
      <div className="space-y-2" role="list" aria-label={`${title} alerts`}>
        {alerts.map((alert, i) => (
          <AlertItem
            key={i}
            type={alert.type}
            message={alert.message}
            time={alert.time}
            title={alert.title}
            onClick={onAlertClick ? () => onAlertClick(alert) : undefined}
          />
        ))}
      </div>
    </div>
  );
}