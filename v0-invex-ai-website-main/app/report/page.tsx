"use client"

import { useState } from "react"
import { Navbar } from "@/components/invex/navbar"
import { SampleReport } from "@/components/invex/sample-report"
import { Footer } from "@/components/invex/footer"
import { EarlyAccessModal } from "@/components/invex/early-access-modal"

export default function ReportPage() {
  const [isModalOpen, setIsModalOpen] = useState(false)
  const openEarlyAccess = () => setIsModalOpen(true)

  return (
    <main className="min-h-screen bg-background text-foreground overflow-x-hidden">
      <Navbar onOpenEarlyAccess={openEarlyAccess} />
      <SampleReport onOpenEarlyAccess={openEarlyAccess} />
      <Footer onOpenEarlyAccess={openEarlyAccess} />
      <EarlyAccessModal isOpen={isModalOpen} onClose={() => setIsModalOpen(false)} />
    </main>
  )
}
