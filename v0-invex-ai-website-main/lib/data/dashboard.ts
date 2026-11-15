export interface KPIData {
  label: string;
  value: string;
  change: string;
  trend: "up" | "down" | "neutral";
  icon?: React.ReactNode;
}

export interface ForecastPoint {
  month: string;
  actual?: number;
  predicted?: number;
}

export interface RiskData {
  name: string;
  value: number;
}

export interface AlertData {
  type: "warning" | "info" | "success" | "error";
  message: string;
  time: string;
  title?: string;
}

export interface InsightData {
  type: "prediction" | "alert" | "opportunity" | "insight";
  message: string;
}

export interface QuickActionData {
  icon: React.ComponentType<{ className?: string }>;
  label: string;
}

export interface MarketDataPoint {
  period: string;
  tam: number;
}

export interface CompetitiveData {
  name: string;
  value: number;
  color: string;
}

export interface FundingTimelinePoint {
  stage: string;
  readiness: number;
  target: number;
}

export interface TrendDataPoint {
  month: string;
  revenue: number;
  cost: number;
  profit: number;
}

export interface AnomalyDataPoint {
  time: string;
  value: number;
  baseline: number;
  anomaly?: boolean;
}

export const dashboardKPIs: KPIData[] = [
  { label: "Revenue Forecast", value: "$2.4M", change: "+12.5%", trend: "up" },
  { label: "Risk Score", value: "23", change: "-8.3%", trend: "down" },
  { label: "Efficiency Index", value: "94.2%", change: "+3.1%", trend: "up" },
  { label: "AI Confidence", value: "97.8%", change: "+1.2%", trend: "up" },
];

export const forecastData: ForecastPoint[] = [
  { month: "Jan", actual: 42, predicted: 40 },
  { month: "Feb", actual: 45, predicted: 44 },
  { month: "Mar", actual: 48, predicted: 49 },
  { month: "Apr", actual: 51, predicted: 52 },
  { month: "May", actual: 55, predicted: 56 },
  { month: "Jun", actual: 58, predicted: 59 },
  { month: "Jul", predicted: 63 },
  { month: "Aug", predicted: 67 },
  { month: "Sep", predicted: 71 },
];

export const riskData: RiskData[] = [
  { name: "Supply Chain", value: 75 },
  { name: "Market", value: 62 },
  { name: "Operational", value: 45 },
  { name: "Compliance", value: 28 },
];

export const alerts: AlertData[] = [
  { type: "warning", message: "Anomaly detected in Q3 projections", time: "2m ago" },
  { type: "info", message: "New forecasting model available", time: "15m ago" },
  { type: "success", message: "Risk assessment complete", time: "1h ago" },
];

export const aiInsights: InsightData[] = [
  { type: "insight", message: "Q3 revenue is trending 12% above projections. Consider increasing inventory." },
  { type: "alert", message: "Supply chain risk elevated in APAC region." },
];

export const quickActions: QuickActionData[] = [
  { icon: (() => null) as any, label: "Generate Report" }, // Will be replaced with actual icon
  { icon: (() => null) as any, label: "Run Analysis" },
  { icon: (() => null) as any, label: "Ask AI" },
  { icon: (() => null) as any, label: "Export Data" },
];

export const platformKPIs = [
  { icon: (() => null) as any, label: "Venture Score", value: "8.2/10", change: "+0.3", positive: true },
  { icon: (() => null) as any, label: "Founder Experience", value: "Strong", change: "Pre-Series B", positive: true },
  { icon: (() => null) as any, label: "Market TAM", value: "$2.4B", change: "+18%", positive: true },
  { icon: (() => null) as any, label: "Growth Rate", value: "142% YoY", change: "+12%", positive: true },
];

export const marketData: MarketDataPoint[] = [
  { period: "Q1", tam: 28 },
  { period: "Q2", tam: 42 },
  { period: "Q3", tam: 58 },
  { period: "Q4", tam: 72 },
  { period: "Q5", tam: 89 },
  { period: "Q6", tam: 104 },
];

export const competitiveData: CompetitiveData[] = [
  { name: "Market Position", value: 8.2, color: "#34d399" },
  { name: "Product Fit", value: 7.8, color: "hsl(220, 70%, 60%)" },
  { name: "Team Quality", value: 8.5, color: "#fbbf24" },
];

export const fundingTimeline: FundingTimelinePoint[] = [
  { stage: "Seed", readiness: 85, target: 90 },
  { stage: "Series A", readiness: 78, target: 90 },
  { stage: "Series B", readiness: 62, target: 90 },
  { stage: "Series C", readiness: 45, target: 90 },
  { stage: "Growth", readiness: 28, target: 90 },
  { stage: "Late", readiness: 15, target: 90 },
];

export const platformAiInsights = [
  { type: "prediction", message: "Strong market timing for Series A round based on traction and competitive landscape analysis." },
  { type: "alert", message: "Competitive threat: 2 similar startups entering market. Recommend accelerated go-to-market." },
  { type: "opportunity", message: "Adjacent market expansion shows 3.2x revenue potential. Consider strategic pivot." },
];

export const platformAlerts = [
  { priority: "high", message: "Cash flow projection indicates potential shortfall in Q4", time: "5m" },
  { priority: "medium", message: "Inventory levels approaching reorder threshold", time: "1h" },
  { priority: "low", message: "Customer churn rate trending below average", time: "3h" },
];

import React from "react";