export interface AnomalyDataPoint {
  time: string;
  value: number;
  baseline: number;
  anomaly?: boolean;
}

export interface TrendDataPoint {
  month: string;
  revenue: number;
  cost: number;
  profit: number;
}

export interface CapabilityData {
  icon: React.ComponentType<{ className?: string }>;
  title: string;
  description: string;
  color: string;
}

export const anomalyData: AnomalyDataPoint[] = [
  { time: "00:00", value: 45, baseline: 45 },
  { time: "04:00", value: 48, baseline: 46 },
  { time: "08:00", value: 52, baseline: 48 },
  { time: "12:00", value: 85, baseline: 50, anomaly: true },
  { time: "16:00", value: 55, baseline: 52 },
  { time: "20:00", value: 50, baseline: 50 },
  { time: "24:00", value: 48, baseline: 48 },
];

export const trendData: TrendDataPoint[] = [
  { month: "Q1", revenue: 2.1, cost: 1.4, profit: 0.7 },
  { month: "Q2", revenue: 2.4, cost: 1.5, profit: 0.9 },
  { month: "Q3", revenue: 2.8, cost: 1.6, profit: 1.2 },
  { month: "Q4", revenue: 3.2, cost: 1.7, profit: 1.5 },
  { month: "Q1'26", revenue: 3.6, cost: 1.8, profit: 1.8 },
];

export const capabilities: CapabilityData[] = [
  {
    icon: (() => null) as any,
    title: "Revenue Forecasting",
    description: "Multi-variable predictive models that account for market conditions, seasonality, and business cycles.",
    color: "text-emerald-400",
  },
  {
    icon: (() => null) as any,
    title: "Anomaly Detection",
    description: "Real-time monitoring that identifies statistical outliers and potential issues before they escalate.",
    color: "text-amber-400",
  },
  {
    icon: (() => null) as any,
    title: "Operational Predictions",
    description: "Forecast demand, capacity needs, and resource allocation with high-precision AI models.",
    color: "text-blue-400",
  },
  {
    icon: (() => null) as any,
    title: "Trend Analysis",
    description: "Identify emerging patterns in financial data and market behavior to inform strategic planning.",
    color: "text-primary",
  },
  {
    icon: (() => null) as any,
    title: "AI Recommendations",
    description: "Actionable suggestions powered by machine learning that optimize for your business objectives.",
    color: "text-purple-400",
  },
];

import React from "react";