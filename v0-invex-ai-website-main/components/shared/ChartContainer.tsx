import { cn } from "@/lib/utils";
import {
  ResponsiveContainer,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  ResponsiveContainerProps,
  CartesianGridProps,
  XAxisProps,
  YAxisProps,
  TooltipProps,
  LegendProps,
} from "recharts";

interface ChartContainerProps {
  children: React.ReactNode;
  className?: string;
  height?: number | string;
  width?: number | string;
  gridProps?: CartesianGridProps;
  xAxisProps?: XAxisProps;
  yAxisProps?: YAxisProps;
  tooltipProps?: TooltipProps;
  legendProps?: LegendProps;
  responsiveContainerProps?: ResponsiveContainerProps;
}

export function ChartContainer({
  children,
  className,
  height = 200,
  width = "100%",
  gridProps,
  xAxisProps,
  yAxisProps,
  tooltipProps,
  legendProps,
  responsiveContainerProps,
}: ChartContainerProps) {
  return (
    <div className={cn("w-full", className)}>
      <ResponsiveContainer width={width} height={height} {...responsiveContainerProps}>
        {React.Children.map(children, (child) => {
          if (!React.isValidElement(child)) return child;
          return React.cloneElement(child, {
            children: [
              ...(React.isValidElement(child.props.children) ? [child.props.children] : child.props.children || []),
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" {...gridProps} />,
              <XAxis
                tick={{ fill: "#6b7280", fontSize: 11 }}
                axisLine={false}
                tickLine={false}
                {...xAxisProps}
              />,
              <YAxis
                tick={{ fill: "#6b7280", fontSize: 11 }}
                axisLine={false}
                tickLine={false}
                {...yAxisProps}
              />,
              <Tooltip
                contentStyle={{
                  backgroundColor: "rgba(0,0,0,0.8)",
                  border: "1px solid rgba(255,255,255,0.1)",
                  borderRadius: "8px",
                  fontSize: "12px",
                }}
                {...tooltipProps}
              />,
              legendProps && <Legend {...legendProps} />,
            ],
          });
        })}
      </ResponsiveContainer>
    </div>
  );
}

import React from "react";

export function ChartCard({
  title,
  subtitle,
  legend,
  children,
  className,
  padding = "md",
}: {
  title: string;
  subtitle?: string;
  legend?: Array<{ color: string; label: string }>;
  children: React.ReactNode;
  className?: string;
  padding?: "sm" | "md" | "lg";
}) {
  const paddingClasses = { sm: "p-3", md: "p-4", lg: "p-6" };

  return (
    <div className={cn("glass rounded-xl", paddingClasses[padding], className)}>
      <div className="flex items-center justify-between mb-4">
        <div>
          <h3 className="font-medium">{title}</h3>
          {subtitle && <p className="text-xs text-muted-foreground">{subtitle}</p>}
        </div>
        {legend && (
          <div className="flex items-center gap-4 text-xs">
            {legend.map((item, i) => (
              <div key={i} className="flex items-center gap-2">
                <div className="w-2 h-2 rounded-full" style={{ backgroundColor: item.color }} />
                <span className="text-muted-foreground">{item.label}</span>
              </div>
            ))}
          </div>
        )}
      </div>
      <div className="h-48">{children}</div>
    </div>
  );
}