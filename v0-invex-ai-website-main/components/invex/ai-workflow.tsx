"use client"

import { motion, useInView } from "framer-motion"
import { useRef } from "react"
import { Database, Cpu, ArrowRight, Layers, Cog, Zap } from "lucide-react"

const steps = [
  {
    icon: Database,
    title: "Enter Startup URL",
    description: "Paste a startup website or provide company information for analysis."
  },
  {
    icon: Cpu,
    title: "AI Analysis",
    description: "Our models process public data, filings, and market signals to generate insights."
  },
  {
    icon: Zap,
    title: "Venture Report",
    description: "Receive a structured report with scoring, risks, and strategic recommendations."
  }
]

export function AIWorkflow() {
  const ref = useRef(null)
  const isInView = useInView(ref, { once: true, margin: "-100px" })

  return (
    <section className="py-24 px-4 relative overflow-hidden">
      <div className="absolute inset-0 bg-[radial-gradient(ellipse_at_left,_var(--tw-gradient-stops))] from-primary/5 via-transparent to-transparent" />
      
      <div className="max-w-7xl mx-auto relative" ref={ref}>
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={isInView ? { opacity: 1, y: 0 } : {}}
          transition={{ duration: 0.6 }}
          className="text-center mb-16"
        >
          <span className="inline-block px-4 py-1.5 text-xs font-medium tracking-wider uppercase text-primary bg-primary/10 rounded-full mb-4">
            Analysis Workflow
          </span>
          <h2 className="text-3xl sm:text-4xl lg:text-5xl font-semibold tracking-tight text-balance">
            Startup to Intelligence
            <br />
            <span className="text-muted-foreground">In Three Steps</span>
          </h2>
          <p className="mt-4 text-lg text-muted-foreground max-w-2xl mx-auto">
            Submit startup information and receive a comprehensive venture intelligence report analyzing market opportunity, team, competitive positioning, and funding readiness.
          </p>
        </motion.div>

        {/* Workflow Steps */}
        <div className="relative">
          {/* Connection Lines */}
          <div className="hidden lg:block absolute top-1/2 left-1/4 right-1/4 h-px bg-gradient-to-r from-transparent via-primary/30 to-transparent" />
          
          <div className="grid md:grid-cols-3 gap-8">
            {steps.map((step, i) => (
              <motion.div
                key={step.title}
                initial={{ opacity: 0, y: 30 }}
                animate={isInView ? { opacity: 1, y: 0 } : {}}
                transition={{ duration: 0.6, delay: 0.2 + i * 0.15 }}
                className="relative"
              >
                <div className="glass rounded-2xl p-8 text-center h-full">
                  <div className="w-16 h-16 rounded-2xl bg-primary/10 flex items-center justify-center mx-auto mb-6 relative">
                    <step.icon className="w-8 h-8 text-primary" />
                    <div className="absolute -top-2 -right-2 w-6 h-6 rounded-full bg-background border border-primary/30 flex items-center justify-center text-xs font-medium text-primary">
                      {i + 1}
                    </div>
                  </div>
                  <h3 className="text-xl font-semibold mb-3">{step.title}</h3>
                  <p className="text-muted-foreground">{step.description}</p>
                </div>
                {i < steps.length - 1 && (
                  <div className="hidden md:flex absolute top-1/2 -right-4 transform -translate-y-1/2 z-10">
                    <ArrowRight className="w-8 h-8 text-primary/30" />
                  </div>
                )}
              </motion.div>
            ))}
          </div>
        </div>

        {/* Integration Grid */}
        <motion.div
          initial={{ opacity: 0, y: 30 }}
          animate={isInView ? { opacity: 1, y: 0 } : {}}
          transition={{ duration: 0.6, delay: 0.6 }}
          className="mt-16 glass rounded-2xl p-8"
        >
          <div className="grid md:grid-cols-2 gap-8 items-center">
            <div>
              <h3 className="text-2xl font-semibold mb-4">Enterprise-Grade Integrations</h3>
              <p className="text-muted-foreground mb-6">
                Connect to your existing technology stack with pre-built integrations for major enterprise platforms, or use our flexible API for custom implementations.
              </p>
              <div className="flex flex-wrap gap-3">
                {["SAP", "Salesforce", "Oracle", "Snowflake", "AWS", "Azure"].map((name) => (
                  <span key={name} className="px-4 py-2 rounded-lg bg-white/5 text-sm text-muted-foreground">
                    {name}
                  </span>
                ))}
              </div>
            </div>
            <div className="grid grid-cols-2 gap-4">
              {[
                { icon: Layers, label: "Data Pipelines" },
                { icon: Cog, label: "Auto Processing" },
                { icon: Zap, label: "Real-time Sync" },
                { icon: Database, label: "Secure Storage" },
              ].map((item) => (
                <div key={item.label} className="flex items-center gap-3 p-4 rounded-xl bg-white/5">
                  <item.icon className="w-5 h-5 text-primary" />
                  <span className="text-sm">{item.label}</span>
                </div>
              ))}
            </div>
          </div>
        </motion.div>
      </div>
    </section>
  )
}
