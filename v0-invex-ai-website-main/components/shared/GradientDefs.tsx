import { cn } from "@/lib/utils";

interface GradientDefProps {
  id: string;
  from: string;
  to?: string;
  fromOpacity?: number;
  toOpacity?: number;
  x1?: string;
  y1?: string;
  x2?: string;
  y2?: string;
}

export function GradientDef({
  id,
  from,
  to = from,
  fromOpacity = 0.3,
  toOpacity = 0,
  x1 = "0",
  y1 = "0",
  x2 = "0",
  y2 = "1",
}: GradientDefProps) {
  return (
    <defs>
      <linearGradient id={id} x1={x1} y1={y1} x2={x2} y2={y2}>
        <stop offset="5%" stopColor={from} stopOpacity={fromOpacity} />
        <stop offset="95%" stopColor={to} stopOpacity={toOpacity} />
      </linearGradient>
    </defs>
  );
}

export function GradientDefs({ gradients }: { gradients: GradientDefProps[] }) {
  return (
    <defs>
      {gradients.map((g) => (
        <linearGradient key={g.id} id={g.id} x1={g.x1 ?? "0"} y1={g.y1 ?? "0"} x2={g.x2 ?? "0"} y2={g.y2 ?? "1"}>
          <stop offset="5%" stopColor={g.from} stopOpacity={g.fromOpacity ?? 0.3} />
          <stop offset="95%" stopColor={g.to ?? g.from} stopOpacity={g.toOpacity ?? 0} />
        </linearGradient>
      ))}
    </defs>
  );
}

export const commonGradients = {
  primary: { id: "colorPrimary", from: "hsl(220, 70%, 60%)" },
  emerald: { id: "colorEmerald", from: "#34d399" },
  amber: { id: "colorAmber", from: "#fbbf24" },
  red: { id: "colorRed", from: "#ef4444" },
  blue: { id: "colorBlue", from: "#3b82f6" },
  purple: { id: "colorPurple", from: "#a855f7" },
} as const;

export function createGradientId(name: string): string {
  return `color-${name}`;
}

export function getGradientUrl(id: string): string {
  return `url(#${id})`;
}