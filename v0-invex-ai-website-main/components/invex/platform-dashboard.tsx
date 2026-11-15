"use client"

import { motion, useInView } from "framer-motion"
import { useRef, useState } from "react"
import { 
  TrendingUp, Bell, Brain, BarChart3, 
  Gauge, AlertTriangle, Activity, ArrowUpRight,
  Users, DollarSign, Package, Clock
} from "lucide-react"
import {
  AreaChart, Area, LineChart, Line, BarChart, Bar,
  XAxis, YAxis, CartesianGrid, ResponsiveContainer, PieChart, Pie, Cell
} from "recharts"
import { WaitlistModal } from "@/components/waitlist"
import { usePathname } from "next/navigation"

const marketData = [
  { period: "Q1", tam: 28 },
  { period: "Q2", tam: 42 },
  { period: "Q3", tam: 58 },
  { period: "Q4", tam: 72 },
  { period: "Q5", tam: 89 },
  { period: "Q6", tam: 104 },
]

const competitiveData = [
  { name: "Market Position", value: 8.2, color: "#34d399" },
  { name: "Product Fit", value: 7.8, color: "hsl(220, 70%, 60%)" },
  { name: "Team Quality", value: 8.5, color: "#fbbf24" },
]

const fundingTimeline = [
  { stage: "Seed", readiness: 85, target: 90 },
  { stage: "Series A", readiness: 78, target: 90 },
  { stage: "Series B", readiness: 62, target: 90 },
  { stage: "Series C", readiness: 45, target: 90 },
  { stage: "Growth", readiness: 28, target: 90 },
  { stage: "Late", readiness: 15, target: 90 },
]

const kpis = [
  { icon: TrendingUp, label: "Venture Score", value: "8.2/10", change: "+0.3", positive: true },
  { icon: Users, label: "Founder Experience", value: "Strong", change: "Pre-Series B", positive: true },
  { icon: DollarSign, label: "Market TAM", value: "$2.4B", change: "+18%", positive: true },
  { icon: TrendingUp, label: "Growth Rate", value: "142% YoY", change: "+12%", positive: true },
]

const aiInsights = [
  { type: "prediction", message: "Strong market timing for Series A round based on traction and competitive landscape analysis." },
  { type: "alert", message: "Competitive threat: 2 similar startups entering market. Recommend accelerated go-to-market." },
  { type: "opportunity", message: "Adjacent market expansion shows 3.2x revenue potential. Consider strategic pivot." },
]

export function PlatformDashboard() {
  const ref = useRef(null)
  const isInView = useInView(ref, { once: true, margin: "-100px" })
  const [isModalOpen, setIsModalOpen] = useState(false)
  const pathname = usePathname()

  return (
    <>
      <section className="py-24 px-4 relative overflow-hidden">
      <div className="absolute inset-0 bg-[radial-gradient(ellipse_at_top,_var(--tw-gradient-stops))] from-primary/5 via-transparent to-transparent" />
      
      <div className="max-w-7xl mx-auto relative" ref={ref}>
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={isInView ? { opacity: 1, y: 0 } : {}}
          transition={{ duration: 0.6 }}
          className="text-center mb-16"
        >
          <span className="inline-block px-4 py-1.5 text-xs font-medium tracking-wider uppercase text-primary bg-primary/10 rounded-full mb-4">
            SAMPLE ANALYSIS
          </span>
          <h2 className="text-3xl sm:text-4xl lg:text-5xl font-semibold tracking-tight text-balance">
            Venture Intelligence Report
            <br />
            <span className="text-muted-foreground">Structured Startup Analysis</span>
          </h2>
        </motion.div>

        <motion.div
          initial={{ opacity: 0, y: 40 }}
          animate={isInView ? { opacity: 1, y: 0 } : {}}
          transition={{ duration: 0.8, delay: 0.2 }}
          className="relative"
        >
          <div className="absolute -inset-4 bg-primary/5 rounded-3xl blur-xl" />
          <div className="relative glass-strong rounded-2xl border border-white/10 overflow-hidden">
            {/* Dashboard Header */}
            <div className="flex items-center justify-between px-6 py-4 border-b border-white/10">
              <div className="flex items-center gap-4">
                <div className="w-8 h-8 rounded-lg bg-primary/20 flex items-center justify-center">
                  <Gauge className="w-4 h-4 text-primary" />
                </div>
                <div>
                  <h3 className="font-semibold">Venture Intelligence Report</h3>
                  <p className="text-xs text-muted-foreground">Sample Analysis Data</p>
                </div>
              </div>
              <div className="flex items-center gap-2">
                <span className="px-2 py-1 rounded-full bg-emerald-500/20 text-emerald-400 text-xs">Live</span>
              </div>
            </div>

            <div className="p-6 grid grid-cols-12 gap-4">
              {/* KPI Row */}
              <div className="col-span-12 grid grid-cols-2 lg:grid-cols-4 gap-4">
                {kpis.map((kpi, i) => (
                  <motion.div
                    key={kpi.label}
                    initial={{ opacity: 0, scale: 0.95 }}
                    animate={isInView ? { opacity: 1, scale: 1 } : {}}
                    transition={{ delay: 0.4 + i * 0.1 }}
                    className="glass rounded-xl p-4 overflow-hidden"
                  >
                    <div className="flex items-center gap-2 mb-2">
                      <kpi.icon className="w-4 h-4 text-muted-foreground shrink-0" />
                      <span className="text-xs text-muted-foreground truncate">{kpi.label}</span>
                    </div>
                    <div className="flex items-end justify-between gap-2">
                      <span className="text-xl sm:text-2xl font-semibold truncate">{kpi.value}</span>
                      <span className={`text-xs shrink-0 ${kpi.positive ? "text-emerald-400" : "text-red-400"}`}>
                        {kpi.change}
                      </span>
                    </div>
                  </motion.div>
                ))}
              </div>

              {/* Revenue Chart */}
              <motion.div
                initial={{ opacity: 0 }}
                animate={isInView ? { opacity: 1 } : {}}
                transition={{ delay: 0.6 }}
                className="col-span-12 lg:col-span-5 glass rounded-xl p-4"
              >
                <div className="flex items-center justify-between mb-4">
                  <div>
                    <h4 className="font-medium">Market Opportunity</h4>
                    <p className="text-xs text-muted-foreground">Total Addressable Market (TAM)</p>
                  </div>
                  <TrendingUp className="w-5 h-5 text-emerald-400" />
                </div>
                <div className="h-40">
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={marketData}>
                      <defs>
                        <linearGradient id="tamGradient" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="5%" stopColor="#34d399" stopOpacity={0.3}/>
                          <stop offset="95%" stopColor="#34d399" stopOpacity={0}/>
                        </linearGradient>
                      </defs>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                      <XAxis dataKey="period" tick={{ fill: '#6b7280', fontSize: 10 }} axisLine={false} tickLine={false} />
                      <YAxis tick={{ fill: '#6b7280', fontSize: 10 }} axisLine={false} tickLine={false} />
                      <Area type="monotone" dataKey="tam" stroke="#34d399" fill="url(#tamGradient)" strokeWidth={2} />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </motion.div>

              {/* Performance Chart */}
              <motion.div
                initial={{ opacity: 0 }}
                animate={isInView ? { opacity: 1 } : {}}
                transition={{ delay: 0.7 }}
                className="col-span-12 lg:col-span-4 glass rounded-xl p-4"
              >
                <div className="flex items-center justify-between mb-4">
                  <div>
                    <h4 className="font-medium">Funding Readiness</h4>
                    <p className="text-xs text-muted-foreground">By stage vs. threshold</p>
                  </div>
                  <Activity className="w-5 h-5 text-primary" />
                </div>
                <div className="h-40">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={fundingTimeline}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                      <XAxis dataKey="stage" tick={{ fill: '#6b7280', fontSize: 10 }} axisLine={false} tickLine={false} />
                      <YAxis tick={{ fill: '#6b7280', fontSize: 10 }} axisLine={false} tickLine={false} />
                      <Bar dataKey="readiness" fill="hsl(220, 70%, 60%)" radius={[4, 4, 0, 0]} />
                      <Line type="monotone" dataKey="target" stroke="#6b7280" strokeDasharray="5 5" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </motion.div>

              {/* AI Insights Panel */}
              <motion.div
                initial={{ opacity: 0 }}
                animate={isInView ? { opacity: 1 } : {}}
                transition={{ delay: 0.8 }}
                className="col-span-12 lg:col-span-3 glass rounded-xl p-4 overflow-hidden"
              >
                <div className="flex items-center gap-2 mb-4">
                  <Brain className="w-5 h-5 text-primary shrink-0" />
                  <h4 className="font-medium truncate">AI Insights</h4>
                </div>
                <div className="space-y-3">
                  {aiInsights.map((insight, i) => (
                    <div key={i} className="p-3 rounded-lg bg-white/5 text-xs">
                      <div className="flex items-center gap-2 mb-1">
                        {insight.type === "prediction" && <TrendingUp className="w-3 h-3 text-emerald-400 shrink-0" />}
                        {insight.type === "alert" && <AlertTriangle className="w-3 h-3 text-amber-400 shrink-0" />}
                        {insight.type === "opportunity" && <ArrowUpRight className="w-3 h-3 text-primary shrink-0" />}
                        <span className="capitalize text-muted-foreground">{insight.type}</span>
                      </div>
                      <p className="text-foreground/80 leading-relaxed line-clamp-3">{insight.message}</p>
                    </div>
                  ))}
                </div>
              </motion.div>

              {/* Operations Status */}
              <motion.div
                initial={{ opacity: 0 }}
                animate={isInView ? { opacity: 1 } : {}}
                transition={{ delay: 0.9 }}
                className="col-span-12 lg:col-span-4 glass rounded-xl p-4 overflow-hidden"
              >
                <div className="flex items-center justify-between mb-4 gap-2">
                  <div className="min-w-0">
                    <h4 className="font-medium truncate">Competitive Analysis</h4>
                    <p className="text-xs text-muted-foreground truncate">Strength ratings</p>
                  </div>
                </div>
                <div className="flex items-center gap-4 sm:gap-6 flex-wrap sm:flex-nowrap">
                  <div className="w-20 h-20 sm:w-24 sm:h-24 shrink-0">
                    <ResponsiveContainer width="100%" height="100%">
                      <PieChart>
                        <Pie
                          data={competitiveData}
                          cx="50%"
                          cy="50%"
                          innerRadius={20}
                          outerRadius={35}
                          paddingAngle={2}
                          dataKey="value"
                        >
                          {competitiveData.map((entry, index) => (
                            <Cell key={`cell-${index}`} fill={entry.color} />
                          ))}
                        </Pie>
                      </PieChart>
                    </ResponsiveContainer>
                  </div>
                  <div className="space-y-2 min-w-0 flex-1">
                    {competitiveData.map((item) => (
                      <div key={item.name} className="flex items-center gap-2 text-xs">
                        <div className="w-2 h-2 rounded-full shrink-0" style={{ backgroundColor: item.color }} />
                        <span className="text-muted-foreground truncate">{item.name}</span>
                        <span className="font-medium shrink-0">{item.value}/10</span>
                      </div>
                    ))}
                  </div>
                </div>
              </motion.div>

              {/* Alerts */}
              <motion.div
                initial={{ opacity: 0 }}
                animate={isInView ? { opacity: 1 } : {}}
                transition={{ delay: 1 }}
                className="col-span-12 lg:col-span-5 glass rounded-xl p-4 overflow-hidden"
              >
                <div className="flex items-center justify-between mb-4 gap-2">
                  <div className="flex items-center gap-2 min-w-0">
                    <Bell className="w-5 h-5 text-primary shrink-0" />
                    <h4 className="font-medium truncate">Predictive Alerts</h4>
                  </div>
                  <span className="px-2 py-0.5 rounded-full bg-amber-500/20 text-amber-400 text-xs shrink-0">2 new</span>
                </div>
                <div className="space-y-2">
                  {[
                    { priority: "high", message: "Cash flow projection indicates potential shortfall in Q4", time: "5m" },
                    { priority: "medium", message: "Inventory levels approaching reorder threshold", time: "1h" },
                    { priority: "low", message: "Customer churn rate trending below average", time: "3h" },
                  ].map((alert, i) => (
                    <div key={i} className="flex items-center gap-3 p-2 rounded-lg hover:bg-white/5 transition-colors">
                      <div className={`w-2 h-2 rounded-full shrink-0 ${
                        alert.priority === "high" ? "bg-red-500" : 
                        alert.priority === "medium" ? "bg-amber-500" : "bg-emerald-500"
                      }`} />
                      <p className="text-xs flex-1 min-w-0 line-clamp-2">{alert.message}</p>
                      <span className="text-xs text-muted-foreground shrink-0">{alert.time}</span>
                    </div>
                  ))}
                </div>
              </motion.div>
            </div>
          </div>
        </motion.div>
      </div>
    </section>

    <WaitlistModal
      isOpen={isModalOpen}
      onClose={() => setIsModalOpen(false)}
      sourcePage={pathname}
    />
    </>
  )
}
