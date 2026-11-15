"use client"

import { motion } from "framer-motion"
import { useInView } from "framer-motion"
import { useRef } from "react"
import { 
  Brain, LineChart, Workflow, Shield, 
  Zap, Target, BarChart3, Network 
} from "lucide-react"

const features = [
  {
    icon: Brain,
    title: "AI-Powered Decisioning",
    description: "Transform raw business data into actionable intelligence. Our proprietary models analyze millions of data points to surface the insights that matter most."
  },
  {
    icon: LineChart,
    title: "Financial Forecasting",
    description: "Predict revenue, cash flow, and market conditions with unprecedented accuracy. Stay ahead of financial risks before they impact your bottom line."
  },
  {
    icon: Workflow,
    title: "Operational Intelligence",
    description: "Identify operational inefficiencies across your organization. Optimize workflows, reduce waste, and drive continuous improvement."
  },
  {
    icon: Shield,
    title: "Risk Assessment",
    description: "Comprehensive risk scoring across supply chain, market, compliance, and operational dimensions. Know your exposure before it becomes a problem."
  }
]

export function EnterpriseIntelligence() {
  const ref = useRef(null)
  const isInView = useInView(ref, { once: true, margin: "-100px" })

  return (
    <section id="product" className="py-24 px-4 relative">
      <div className="absolute inset-0 bg-[radial-gradient(ellipse_at_bottom,_var(--tw-gradient-stops))] from-primary/5 via-transparent to-transparent" />
      
      <div className="max-w-7xl mx-auto relative" ref={ref}>
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={isInView ? { opacity: 1, y: 0 } : {}}
          transition={{ duration: 0.6 }}
          className="text-center mb-16"
        >
          <span className="inline-block px-4 py-1.5 text-xs font-medium tracking-wider uppercase text-primary bg-primary/10 rounded-full mb-4">
            Enterprise Intelligence
          </span>
          <h2 className="text-3xl sm:text-4xl lg:text-5xl font-semibold tracking-tight text-balance">
            Smarter Decisions,
            <br />
            <span className="text-muted-foreground">Powered by Intelligence</span>
          </h2>
          <p className="mt-4 text-lg text-muted-foreground max-w-2xl mx-auto">
            InveX transforms how enterprises make operational and financial decisions by turning complex data into clear, actionable intelligence.
          </p>
        </motion.div>

        <div className="grid md:grid-cols-2 gap-6">
          {features.map((feature, i) => (
            <motion.div
              key={feature.title}
              initial={{ opacity: 0, y: 20 }}
              animate={isInView ? { opacity: 1, y: 0 } : {}}
              transition={{ duration: 0.6, delay: 0.1 * i }}
              className="group relative glass rounded-2xl p-8 hover:bg-white/[0.08] transition-all duration-300"
            >
              <div className="absolute inset-0 rounded-2xl bg-gradient-to-br from-primary/10 via-transparent to-transparent opacity-0 group-hover:opacity-100 transition-opacity" />
              <div className="relative">
                <div className="w-12 h-12 rounded-xl bg-primary/10 flex items-center justify-center mb-6 group-hover:scale-110 transition-transform">
                  <feature.icon className="w-6 h-6 text-primary" />
                </div>
                <h3 className="text-xl font-semibold mb-3">{feature.title}</h3>
                <p className="text-muted-foreground leading-relaxed">{feature.description}</p>
              </div>
            </motion.div>
          ))}
        </div>
      </div>
    </section>
  )
}
