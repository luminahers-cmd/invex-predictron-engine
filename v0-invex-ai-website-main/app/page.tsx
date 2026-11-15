"use client"

import { Navbar } from "@/components/invex/navbar"
import { Hero } from "@/components/invex/hero"
import { AIWorkflow } from "@/components/invex/ai-workflow"
import { SecurityTrust } from "@/components/invex/security-trust"
import { PlatformDashboard } from "@/components/invex/platform-dashboard"
import { FinalCTA } from "@/components/invex/final-cta"
import { Footer } from "@/components/invex/footer"

export default function Home() {
  return (
    <main className="min-h-screen bg-background text-foreground overflow-x-hidden">
      <Navbar />
      <Hero />
      <PlatformDashboard />
      <AIWorkflow />
      <SecurityTrust />
      <FinalCTA />
      <Footer />
    </main>
  )
}