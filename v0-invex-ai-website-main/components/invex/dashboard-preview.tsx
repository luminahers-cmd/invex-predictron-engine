"use client"

import { motion } from "framer-motion"
import { 
  TrendingUp, TrendingDown, AlertTriangle, 
  Activity, Brain, BarChart3, ArrowUpRight,
  Bell, Settings, Search, Sparkles
} from "lucide-react"
import {
  LineChart, Line, AreaChart, Area, BarChart, Bar,
  XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer
} from "recharts"

const forecastData = [
  { month: "Jan", actual: 42, predicted: 40 },
  { month: "Feb", actual: 45, predicted: 44 },
  { month: "Mar", actual: 48, predicted: 49 },
  { month: "Apr", actual: 51, predicted: 52 },
  { month: "May", actual: 55, predicted: 56 },
  { month: "Jun", actual: 58, predicted: 59 },
  { month: "Jul", predicted: 63 },
  { month: "Aug", predicted: 67 },
  { month: "Sep", predicted: 71 },
]

const riskData = [
  { name: "Supply Chain", value: 75 },
  { name: "Market", value: 62 },
  { name: "Operational", value: 45 },
  { name: "Compliance", value: 28 },
]

const kpiData = [
  { label: "Revenue Forecast", value: "$2.4M", change: "+12.5%", trend: "up" },
  { label: "Risk Score", value: "23", change: "-8.3%", trend: "down" },
  { label: "Efficiency Index", value: "94.2%", change: "+3.1%", trend: "up" },
  { label: "AI Confidence", value: "97.8%", change: "+1.2%", trend: "up" },
]

const alerts = [
  { type: "warning", message: "Anomaly detected in Q3 projections", time: "2m ago" },
  { type: "info", message: "New forecasting model available", time: "15m ago" },
  { type: "success", message: "Risk assessment complete", time: "1h ago" },
]

interface DashboardPreviewProps {
  onOpenEarlyAccess?: () => void
}

export function DashboardPreview({ onOpenEarlyAccess = () => {} }: DashboardPreviewProps) {
  return (
    <div className="relative glass-strong rounded-2xl border border-white/10 overflow-hidden">
      {/* Top Bar */}
      <div className="flex items-center justify-between px-6 py-4 border-b border-white/10">
        <div className="flex items-center gap-4">
          <div className="flex items-center gap-2">
            <div className="w-3 h-3 rounded-full bg-red-500/80" />
            <div className="w-3 h-3 rounded-full bg-yellow-500/80" />
            <div className="w-3 h-3 rounded-full bg-green-500/80" />
          </div>
          <button
            onClick={onOpenEarlyAccess}
            className="hidden sm:flex items-center gap-2 px-3 py-1.5 rounded-lg bg-white/5 hover:bg-white/10 transition-colors text-sm text-muted-foreground hover:text-foreground cursor-pointer"
          >
            <Search className="w-4 h-4" />
            <span>Search insights...</span>
            <kbd className="ml-8 px-1.5 py-0.5 text-xs rounded bg-white/10 pointer-events-none">⌘K</kbd>
          </button>
        </div>
        <div className="flex items-center gap-3">
          <Bell className="w-5 h-5 text-muted-foreground" />
          <Settings className="w-5 h-5 text-muted-foreground" />
          <div className="w-8 h-8 rounded-full bg-primary/20 border border-primary/30" />
        </div>
      </div>

      <div className="p-6 grid grid-cols-12 gap-4">
        {/* KPI Cards */}
        <div className="col-span-12 grid grid-cols-2 lg:grid-cols-4 gap-4">
          {kpiData.map((kpi, i) => (
            <motion.div
              key={kpi.label}
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 0.5 + i * 0.1 }}
              className="glass rounded-xl p-4 overflow-hidden"
            >
              <p className="text-xs text-muted-foreground truncate">{kpi.label}</p>
              <div className="flex items-end justify-between mt-2 gap-2">
                <span className="text-xl sm:text-2xl font-semibold truncate">{kpi.value}</span>
                <span className={`flex items-center text-xs shrink-0 ${kpi.trend === "up" ? "text-emerald-400" : "text-red-400"}`}>
                  {kpi.trend === "up" ? <TrendingUp className="w-3 h-3 mr-1" /> : <TrendingDown className="w-3 h-3 mr-1" />}
                  {kpi.change}
                </span>
              </div>
            </motion.div>
          ))}
        </div>

        {/* Main Chart */}
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: 0.8 }}
          className="col-span-12 lg:col-span-8 glass rounded-xl p-4"
        >
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="font-medium">Revenue Forecasting</h3>
              <p className="text-xs text-muted-foreground">Actual vs AI Predicted</p>
            </div>
            <div className="flex items-center gap-4 text-xs">
              <div className="flex items-center gap-2">
                <div className="w-2 h-2 rounded-full bg-primary" />
                <span className="text-muted-foreground">Actual</span>
              </div>
              <div className="flex items-center gap-2">
                <div className="w-2 h-2 rounded-full bg-emerald-400" />
                <span className="text-muted-foreground">Predicted</span>
              </div>
            </div>
          </div>
          <div className="h-48">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={forecastData}>
                <defs>
                  <linearGradient id="colorActual" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="hsl(220, 70%, 60%)" stopOpacity={0.3}/>
                    <stop offset="95%" stopColor="hsl(220, 70%, 60%)" stopOpacity={0}/>
                  </linearGradient>
                  <linearGradient id="colorPredicted" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#34d399" stopOpacity={0.3}/>
                    <stop offset="95%" stopColor="#34d399" stopOpacity={0}/>
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                <XAxis dataKey="month" tick={{ fill: '#6b7280', fontSize: 12 }} axisLine={false} tickLine={false} />
                <YAxis tick={{ fill: '#6b7280', fontSize: 12 }} axisLine={false} tickLine={false} />
                <Tooltip 
                  contentStyle={{ 
                    backgroundColor: 'rgba(0,0,0,0.8)', 
                    border: '1px solid rgba(255,255,255,0.1)',
                    borderRadius: '8px',
                    fontSize: '12px'
                  }} 
                />
                <Area type="monotone" dataKey="actual" stroke="hsl(220, 70%, 60%)" fillOpacity={1} fill="url(#colorActual)" strokeWidth={2} />
                <Area type="monotone" dataKey="predicted" stroke="#34d399" fillOpacity={1} fill="url(#colorPredicted)" strokeWidth={2} strokeDasharray="5 5" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </motion.div>

        {/* AI Assistant */}
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: 0.9 }}
          className="col-span-12 lg:col-span-4 glass rounded-xl p-4 overflow-hidden"
        >
          <div className="flex items-center gap-2 mb-4">
            <div className="w-8 h-8 rounded-lg bg-primary/20 flex items-center justify-center shrink-0">
              <Brain className="w-4 h-4 text-primary" />
            </div>
            <div className="min-w-0">
              <h3 className="font-medium text-sm truncate">AI Assistant</h3>
              <p className="text-xs text-muted-foreground truncate">Real-time insights</p>
            </div>
          </div>
          <div className="space-y-3">
            <div className="p-3 rounded-lg bg-white/5 text-sm">
              <div className="flex items-start gap-2">
                <Sparkles className="w-4 h-4 text-primary mt-0.5 shrink-0" />
                <p className="text-muted-foreground text-xs sm:text-sm leading-relaxed">
                  <span className="text-foreground font-medium">Insight:</span> Q3 revenue is trending 12% above projections. Consider increasing inventory.
                </p>
              </div>
            </div>
            <div className="p-3 rounded-lg bg-white/5 text-sm">
              <div className="flex items-start gap-2">
                <AlertTriangle className="w-4 h-4 text-amber-400 mt-0.5 shrink-0" />
                <p className="text-muted-foreground text-xs sm:text-sm leading-relaxed">
                  <span className="text-foreground font-medium">Alert:</span> Supply chain risk elevated in APAC region.
                </p>
              </div>
            </div>
          </div>
        </motion.div>

        {/* Risk Metrics */}
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: 1 }}
          className="col-span-12 lg:col-span-4 glass rounded-xl p-4 overflow-hidden"
        >
          <h3 className="font-medium mb-4">Risk Analysis</h3>
          <div className="space-y-3">
            {riskData.map((risk) => (
              <div key={risk.name}>
                <div className="flex justify-between text-sm mb-1 gap-2">
                  <span className="text-muted-foreground truncate">{risk.name}</span>
                  <span className="shrink-0">{risk.value}%</span>
                </div>
                <div className="h-2 bg-white/5 rounded-full overflow-hidden">
                  <div 
                    className={`h-full rounded-full transition-all ${
                      risk.value > 60 ? 'bg-red-500' : risk.value > 40 ? 'bg-amber-500' : 'bg-emerald-500'
                    }`}
                    style={{ width: `${risk.value}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </motion.div>

        {/* Alerts */}
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: 1.1 }}
          className="col-span-12 lg:col-span-4 glass rounded-xl p-4 overflow-hidden"
        >
          <div className="flex items-center justify-between mb-4 gap-2">
            <h3 className="font-medium truncate">Operational Alerts</h3>
            <span className="px-2 py-0.5 text-xs rounded-full bg-primary/20 text-primary shrink-0">3 new</span>
          </div>
          <div className="space-y-2">
            {alerts.map((alert, i) => (
              <div key={i} className="flex items-start gap-3 p-2 rounded-lg hover:bg-white/5 transition-colors">
                <div className={`w-2 h-2 rounded-full mt-1.5 shrink-0 ${
                  alert.type === 'warning' ? 'bg-amber-500' : alert.type === 'success' ? 'bg-emerald-500' : 'bg-primary'
                }`} />
                <div className="flex-1 min-w-0">
                  <p className="text-sm line-clamp-2">{alert.message}</p>
                  <p className="text-xs text-muted-foreground">{alert.time}</p>
                </div>
              </div>
            ))}
          </div>
        </motion.div>

        {/* Quick Actions */}
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: 1.2 }}
          className="col-span-12 lg:col-span-4 glass rounded-xl p-4"
        >
          <h3 className="font-medium mb-4">Quick Actions</h3>
          <div className="grid grid-cols-2 gap-2">
            {[
              { icon: BarChart3, label: "Generate Report" },
              { icon: Activity, label: "Run Analysis" },
              { icon: Brain, label: "Ask AI" },
              { icon: ArrowUpRight, label: "Export Data" },
            ].map((action) => (
              <button
                key={action.label}
                onClick={onOpenEarlyAccess}
                className="flex items-center gap-2 p-3 rounded-lg bg-white/5 hover:bg-white/10 transition-colors text-sm text-muted-foreground hover:text-foreground cursor-pointer"
              >
                <action.icon className="w-4 h-4 text-primary" />
                {action.label}
              </button>
            ))}
          </div>
        </motion.div>
      </div>
    </div>
  )
}
