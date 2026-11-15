"use client"

import Link from "next/link"
import { motion, useInView } from "framer-motion"
import { useRef, useState } from "react"
import { ArrowRight } from "lucide-react"
import { Button } from "@/components/ui/button"
import { WaitlistModal } from "@/components/waitlist"
import { usePathname } from "next/navigation"

export function FinalCTA() {
  const ref = useRef(null)
  const isInView = useInView(ref, { once: true, margin: "-100px" })
  const [isModalOpen, setIsModalOpen] = useState(false)
  const pathname = usePathname()

  return (
    <>
      <section id="contact" className="py-24 px-4 relative overflow-hidden">
      {/* Background Effects */}
      <div className="absolute inset-0">
        <div className="absolute inset-0 bg-gradient-to-t from-primary/10 via-transparent to-transparent" />
        <div className="absolute bottom-0 left-1/2 -translate-x-1/2 w-[800px] h-[400px] bg-primary/20 rounded-full blur-3xl" />
      </div>
      
      <div className="max-w-4xl mx-auto relative" ref={ref}>
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={isInView ? { opacity: 1, y: 0 } : {}}
          transition={{ duration: 0.6 }}
          className="text-center"
        >
          <span className="inline-block px-4 py-1.5 text-xs font-medium tracking-wider uppercase text-primary bg-primary/10 rounded-full mb-6">
            Get Started
          </span>
          <h2 className="text-3xl sm:text-4xl lg:text-5xl font-semibold tracking-tight text-balance mb-6">
            Start Making Smarter
            <br />
            <span className="text-gradient">Investment Decisions</span>
          </h2>
          <p className="text-lg text-muted-foreground max-w-xl mx-auto mb-10">
            We&apos;re building venture intelligence in public. Join the beta and help shape the product with your feedback.
          </p>
          <div className="flex flex-col sm:flex-row items-center justify-center gap-4">
            <Button 
              size="lg" 
              className="bg-primary hover:bg-primary/90 text-primary-foreground glow px-8 h-14 text-lg"
              onClick={() => setIsModalOpen(true)}
            >
              Request Early Access
              <ArrowRight className="ml-2 h-5 w-5" />
            </Button>
            <Button size="lg" variant="outline" className="h-14 px-8 text-lg glass border-white/10 hover:bg-white/10" asChild>
              <Link href="/report">
                View Sample Report
              </Link>
            </Button>
          </div>
          <p className="mt-8 text-xs text-muted-foreground">
            Beta access · No credit card required · Direct feedback to product team
          </p>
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
