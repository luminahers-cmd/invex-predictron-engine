"use client"

import { motion, useInView } from "framer-motion"
import { useRef } from "react"
import { TrendingUp, AlertTriangle, Activity, BarChart3, Sparkles } from "lucide-react"
import {
  LineChart, Line, AreaChart, Area,
  XAxis, YAxis, CartesianGrid, ResponsiveContainer
} from "recharts"

const anomalyData = [
  { time: "00:00", value: 45, baseline: 45 },
  { time: "04:00", value: 48, baseline: 46 },
  { time: "08:00", value: 52, baseline: 48 },
  { time: "12:00", value: 85, baseline: 50, anomaly: true },
  { time: "16:00", value: 55, baseline: 52 },
  { time: "20:00", value: 50, baseline: 50 },
  { time: "24:00", value: 48, baseline: 48 },
]

const trendData = [
  { month: "Q1", revenue: 2.1, cost: 1.4, profit: 0.7 },
  { month: "Q2", revenue: 2.4, cost: 1.5, profit: 0.9 },
  { month: "Q3", revenue: 2.8, cost: 1.6, profit: 1.2 },
  { month: "Q4", revenue: 3.2, cost: 1.7, profit: 1.5 },
  { month: "Q1'26", revenue: 3.6, cost: 1.8, profit: 1.8 },
]

const capabilities = [
  {
    icon: TrendingUp,
    title: "Revenue Forecasting",
    description: "Multi-variable predictive models that account for market conditions, seasonality, and business cycles.",
    color: "text-emerald-400"
  },
  {
    icon: AlertTriangle,
    title: "Anomaly Detection",
    description: "Real-time monitoring that identifies statistical outliers and potential issues before they escalate.",
    color: "text-amber-400"
  },
  {
    icon: Activity,
    title: "Operational Predictions",
    description: "Forecast demand, capacity needs, and resource allocation with high-precision AI models.",
    color: "text-blue-400"
  },
  {
    icon: BarChart3,
    title: "Trend Analysis",
    description: "Identify emerging patterns in financial data and market behavior to inform strategic planning.",
    color: "text-primary"
  },
  {
    icon: Sparkles,
    title: "AI Recommendations",
    description: "Actionable suggestions powered by machine learning that optimize for your business objectives.",
    color: "text-purple-400"
  }
]

export function PredictiveAnalytics() {
  const ref = useRef(null)
  const isInView = useInView(ref, { once: true, margin: "-100px" })

  return (
    <section id="solutions" className="py-24 px-4 relative overflow-hidden">
      <div className="absolute inset-0 bg-[radial-gradient(ellipse_at_top_right,_var(--tw-gradient-stops))] from-accent/5 via-transparent to-transparent" />
      
      <div className="max-w-7xl mx-auto relative" ref={ref}>
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={isInView ? { opacity: 1, y: 0 } : {}}
          transition={{ duration: 0.6 }}
          className="text-center mb-16"
        >
          <span className="inline-block px-4 py-1.5 text-xs font-medium tracking-wider uppercase text-primary bg-primary/10 rounded-full mb-4">
            Predictive Analytics Engine
          </span>
          <h2 className="text-3xl sm:text-4xl lg:text-5xl font-semibold tracking-tight text-balance">
            See The Future,
            <br />
            <span className="text-muted-foreground">Act With Confidence</span>
          </h2>
        </motion.div>

        <div className="grid lg:grid-cols-2 gap-12 items-start">
          {/* Charts */}
          <motion.div
            initial={{ opacity: 0, x: -20 }}
            animate={isInView ? { opacity: 1, x: 0 } : {}}
            transition={{ duration: 0.6, delay: 0.2 }}
            className="space-y-6"
          >
            {/* Anomaly Detection Chart */}
            <div className="glass rounded-2xl p-6">
              <div className="flex items-center justify-between mb-4">
                <div>
                  <h3 className="font-semibold">Anomaly Detection</h3>
                  <p className="text-sm text-muted-foreground">Real-time operational monitoring</p>
                </div>
                <div className="flex items-center gap-2 px-3 py-1 rounded-full bg-amber-500/10 text-amber-400 text-xs">
                  <AlertTriangle className="w-3 h-3" />
                  Anomaly Detected
                </div>
              </div>
              <div className="h-48">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={anomalyData}>
                    <defs>
                      <linearGradient id="colorValue" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="hsl(220, 70%, 60%)" stopOpacity={0.3}/>
                        <stop offset="95%" stopColor="hsl(220, 70%, 60%)" stopOpacity={0}/>
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                    <XAxis dataKey="time" tick={{ fill: '#6b7280', fontSize: 11 }} axisLine={false} tickLine={false} />
                    <YAxis tick={{ fill: '#6b7280', fontSize: 11 }} axisLine={false} tickLine={false} />
                    <Area type="monotone" dataKey="value" stroke="hsl(220, 70%, 60%)" fillOpacity={1} fill="url(#colorValue)" strokeWidth={2} />
                    <Line type="monotone" dataKey="baseline" stroke="#6b7280" strokeDasharray="5 5" dot={false} />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Trend Analysis Chart */}
            <div className="glass rounded-2xl p-6">
              <div className="flex items-center justify-between mb-4">
                <div>
                  <h3 className="font-semibold">Financial Trend Analysis</h3>
                  <p className="text-sm text-muted-foreground">Quarterly performance metrics</p>
                </div>
              </div>
              <div className="h-48">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={trendData}>
                    <defs>
                      <linearGradient id="colorRevenue" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="#34d399" stopOpacity={0.3}/>
                        <stop offset="95%" stopColor="#34d399" stopOpacity={0}/>
                      </linearGradient>
                      <linearGradient id="colorProfit" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="hsl(220, 70%, 60%)" stopOpacity={0.3}/>
                        <stop offset="95%" stopColor="hsl(220, 70%, 60%)" stopOpacity={0}/>
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                    <XAxis dataKey="month" tick={{ fill: '#6b7280', fontSize: 11 }} axisLine={false} tickLine={false} />
                    <YAxis tick={{ fill: '#6b7280', fontSize: 11 }} axisLine={false} tickLine={false} tickFormatter={(v) => `$${v}M`} />
                    <Area type="monotone" dataKey="revenue" stroke="#34d399" fillOpacity={1} fill="url(#colorRevenue)" strokeWidth={2} />
                    <Area type="monotone" dataKey="profit" stroke="hsl(220, 70%, 60%)" fillOpacity={1} fill="url(#colorProfit)" strokeWidth={2} />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
              <div className="flex items-center justify-center gap-6 mt-4 text-xs">
                <div className="flex items-center gap-2">
                  <div className="w-3 h-3 rounded-full bg-emerald-400" />
                  <span className="text-muted-foreground">Revenue</span>
                </div>
                <div className="flex items-center gap-2">
                  <div className="w-3 h-3 rounded-full bg-primary" />
                  <span className="text-muted-foreground">Profit</span>
                </div>
              </div>
            </div>
          </motion.div>

          {/* Capabilities List */}
          <motion.div
            initial={{ opacity: 0, x: 20 }}
            animate={isInView ? { opacity: 1, x: 0 } : {}}
            transition={{ duration: 0.6, delay: 0.3 }}
            className="space-y-4"
          >
            {capabilities.map((cap, i) => (
              <motion.div
                key={cap.title}
                initial={{ opacity: 0, x: 20 }}
                animate={isInView ? { opacity: 1, x: 0 } : {}}
                transition={{ duration: 0.4, delay: 0.4 + i * 0.1 }}
                className="group glass rounded-xl p-5 hover:bg-white/[0.08] transition-all"
              >
                <div className="flex items-start gap-4">
                  <div className="w-10 h-10 rounded-lg bg-white/5 flex items-center justify-center shrink-0 group-hover:scale-110 transition-transform">
                    <cap.icon className={`w-5 h-5 ${cap.color}`} />
                  </div>
                  <div>
                    <h4 className="font-semibold mb-1">{cap.title}</h4>
                    <p className="text-sm text-muted-foreground leading-relaxed">{cap.description}</p>
                  </div>
                </div>
              </motion.div>
            ))}
          </motion.div>
        </div>
      </div>
    </section>
  )
}
