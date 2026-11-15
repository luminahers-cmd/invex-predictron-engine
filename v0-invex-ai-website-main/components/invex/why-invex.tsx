"use client"

import { motion, useInView } from "framer-motion"
import { useRef } from "react"
import { Zap, Shield, LineChart, Activity, Layers, ArrowRight } from "lucide-react"

const benefits = [
  {
    icon: Zap,
    title: "Faster Decisions",
    description: "Reduce decision latency from days to minutes with real-time AI-powered insights.",
    metric: "10x",
    metricLabel: "Faster analysis"
  },
  {
    icon: Shield,
    title: "Predictive Risk Analysis",
    description: "Identify and mitigate risks before they impact your operations or bottom line.",
    metric: "85%",
    metricLabel: "Risk reduction"
  },
  {
    icon: LineChart,
    title: "AI-Powered Forecasting",
    description: "Achieve unprecedented accuracy in financial and operational forecasting.",
    metric: "94%",
    metricLabel: "Forecast accuracy"
  },
  {
    icon: Activity,
    title: "Real-Time Intelligence",
    description: "Continuous monitoring and alerting keeps you informed of critical changes.",
    metric: "<1s",
    metricLabel: "Alert latency"
  },
  {
    icon: Layers,
    title: "Scalable Workflows",
    description: "Enterprise-grade infrastructure that scales with your business needs.",
    metric: "∞",
    metricLabel: "Scale capacity"
  }
]

export function WhyInvex() {
  const ref = useRef(null)
  const isInView = useInView(ref, { once: true, margin: "-100px" })

  return (
    <section id="about" className="py-24 px-4 relative overflow-hidden">
      <div className="absolute inset-0 bg-[radial-gradient(ellipse_at_bottom_left,_var(--tw-gradient-stops))] from-accent/5 via-transparent to-transparent" />
      
      <div className="max-w-7xl mx-auto relative" ref={ref}>
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={isInView ? { opacity: 1, y: 0 } : {}}
          transition={{ duration: 0.6 }}
          className="text-center mb-16"
        >
          <span className="inline-block px-4 py-1.5 text-xs font-medium tracking-wider uppercase text-primary bg-primary/10 rounded-full mb-4">
            Why InveX
          </span>
          <h2 className="text-3xl sm:text-4xl lg:text-5xl font-semibold tracking-tight text-balance">
            The Competitive Edge
            <br />
            <span className="text-muted-foreground">Your Business Needs</span>
          </h2>
        </motion.div>

        <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-6">
          {benefits.map((benefit, i) => (
            <motion.div
              key={benefit.title}
              initial={{ opacity: 0, y: 20 }}
              animate={isInView ? { opacity: 1, y: 0 } : {}}
              transition={{ duration: 0.5, delay: 0.1 * i }}
              className={`glass rounded-2xl p-5 sm:p-6 hover:bg-white/[0.08] transition-all group overflow-hidden ${
                i === 4 ? "lg:col-span-1 md:col-span-2 lg:col-start-2" : ""
              }`}
            >
              <div className="flex items-start justify-between mb-4 sm:mb-6 gap-3">
                <div className="w-10 h-10 sm:w-12 sm:h-12 rounded-xl bg-primary/10 flex items-center justify-center group-hover:scale-110 transition-transform shrink-0">
                  <benefit.icon className="w-5 h-5 sm:w-6 sm:h-6 text-primary" />
                </div>
                <div className="text-right shrink-0">
                  <div className="text-xl sm:text-2xl font-bold text-primary">{benefit.metric}</div>
                  <div className="text-xs text-muted-foreground">{benefit.metricLabel}</div>
                </div>
              </div>
              <h3 className="text-lg sm:text-xl font-semibold mb-2">{benefit.title}</h3>
              <p className="text-sm text-muted-foreground">{benefit.description}</p>
            </motion.div>
          ))}
        </div>
      </div>
    </section>
  )
}
