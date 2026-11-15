"use client"

import { motion, useInView } from "framer-motion"
import { useRef } from "react"
import { Shield, Lock, Server, Eye, CheckCircle2, FileCheck } from "lucide-react"

const securityFeatures = [
  {
    icon: Shield,
    title: "Data Privacy First",
    description: "Built with privacy at the core—user data is never sold or used for model training."
  },
  {
    icon: Lock,
    title: "Encrypted Communication",
    description: "Industry-standard encryption for data in transit and at rest."
  },
  {
    icon: Server,
    title: "Secure Infrastructure",
    description: "Built on trusted cloud infrastructure with security best practices."
  },
  {
    icon: Eye,
    title: "Privacy-Conscious Design",
    description: "Transparent about data handling and user control over their information."
  },
  {
    icon: FileCheck,
    title: "Activity Tracking",
    description: "Audit trails for user actions and system events."
  },
  {
    icon: CheckCircle2,
    title: "Reliability Focused",
    description: "Designed for uptime and stability as we grow."
  }
]

export function SecurityTrust() {
  const ref = useRef(null)
  const isInView = useInView(ref, { once: true, margin: "-100px" })

  return (
    <section id="enterprise" className="py-24 px-4 relative">
      <div className="absolute inset-0 bg-[radial-gradient(ellipse_at_center,_var(--tw-gradient-stops))] from-primary/3 via-transparent to-transparent" />
      
      <div className="max-w-7xl mx-auto relative" ref={ref}>
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={isInView ? { opacity: 1, y: 0 } : {}}
          transition={{ duration: 0.6 }}
          className="text-center mb-16"
        >
          <span className="inline-block px-4 py-1.5 text-xs font-medium tracking-wider uppercase text-primary bg-primary/10 rounded-full mb-4">
            Security & Trust
          </span>
          <h2 className="text-3xl sm:text-4xl lg:text-5xl font-semibold tracking-tight text-balance">
            Privacy & Security
            <br />
            <span className="text-muted-foreground">By Design</span>
          </h2>
          <p className="mt-4 text-lg text-muted-foreground max-w-2xl mx-auto">
            We take data privacy seriously. Built with user control and transparency at the core, using industry-standard security practices.
          </p>
        </motion.div>

        <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-6">
          {securityFeatures.map((feature, i) => (
            <motion.div
              key={feature.title}
              initial={{ opacity: 0, y: 20 }}
              animate={isInView ? { opacity: 1, y: 0 } : {}}
              transition={{ duration: 0.5, delay: 0.1 * i }}
              className="glass rounded-xl p-6 hover:bg-white/[0.08] transition-all group"
            >
              <div className="w-12 h-12 rounded-xl bg-primary/10 flex items-center justify-center mb-4 group-hover:scale-110 transition-transform">
                <feature.icon className="w-6 h-6 text-primary" />
              </div>
              <h3 className="font-semibold mb-2">{feature.title}</h3>
              <p className="text-sm text-muted-foreground">{feature.description}</p>
            </motion.div>
          ))}
        </div>

        {/* Core Values */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={isInView ? { opacity: 1, y: 0 } : {}}
          transition={{ duration: 0.6, delay: 0.5 }}
          className="mt-16 flex flex-wrap justify-center items-center gap-8"
        >
          {["User Privacy", "Data Security", "Transparency", "Reliability"].map((value) => (
            <div key={value} className="px-6 py-3 rounded-lg border border-white/10 text-sm font-medium text-muted-foreground">
              {value}
            </div>
          ))}
        </motion.div>
      </div>
    </section>
  )
}
