"use client"

import { motion, useInView } from "framer-motion"
import { useRef } from "react"
import { Quote } from "lucide-react"

export function FounderVision() {
  const ref = useRef(null)
  const isInView = useInView(ref, { once: true, margin: "-100px" })

  return (
    <section className="py-24 px-4 relative">
      <div className="max-w-4xl mx-auto relative" ref={ref}>
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={isInView ? { opacity: 1, y: 0 } : {}}
          transition={{ duration: 0.6 }}
          className="text-center"
        >
          <Quote className="w-12 h-12 text-primary/30 mx-auto mb-8" />
          <blockquote className="text-2xl sm:text-3xl lg:text-4xl font-medium leading-relaxed text-balance">
            &ldquo;We&apos;re building the future of operational and financial intelligence systems. The organizations that harness predictive AI today will define the competitive landscape of tomorrow.&rdquo;
          </blockquote>
          <div className="mt-8">
            <div className="w-16 h-16 rounded-full bg-primary/20 mx-auto mb-4 flex items-center justify-center">
              <span className="text-2xl font-semibold text-primary">P</span>
            </div>
            <p className="font-semibold">Predictron Labs</p>
            <p className="text-sm text-muted-foreground">Founders</p>
          </div>
        </motion.div>
      </div>
    </section>
  )
}
