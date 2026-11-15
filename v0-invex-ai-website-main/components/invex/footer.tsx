"use client"

import Link from "next/link"
import { Github, Linkedin, Twitter } from "lucide-react"
import { useState } from "react"
import { WaitlistModal } from "@/components/waitlist"
import { usePathname } from "next/navigation"

const footerLinks = {
  product: [
    { name: "Dashboard", href: "#product" },
    { name: "How It Works", href: "#solutions" },
    { name: "Methodology", href: "#solutions" },
  ],
  company: [
    { name: "Contact", href: "mailto:hello@invex.ai" },
    { name: "Twitter", href: "https://twitter.com/invex_ai" },
  ],
  resources: [
    { name: "Email Support", href: "mailto:support@invex.ai" },
    { name: "Privacy Policy", href: "#" },
    { name: "Terms of Service", href: "#" },
  ],
}

export function Footer() {
  const [isModalOpen, setIsModalOpen] = useState(false)
  const pathname = usePathname()
  return (
    <>
      <footer className="border-t border-white/10 py-16 px-4">
      <div className="max-w-7xl mx-auto">
        <div className="grid grid-cols-2 md:grid-cols-5 gap-8 mb-12">
          <div className="col-span-2">
            <Link href="/" className="flex items-center gap-3 mb-4">
              <div className="w-9 h-9 rounded-lg bg-primary/20 flex items-center justify-center border border-primary/30">
                <svg viewBox="0 0 24 24" className="w-5 h-5 text-primary" fill="none" stroke="currentColor" strokeWidth="2">
                  <path d="M12 2L2 7l10 5 10-5-10-5z" />
                  <path d="M2 17l10 5 10-5" />
                  <path d="M2 12l10 5 10-5" />
                </svg>
              </div>
              <span className="text-xl font-semibold">
                InveX <span className="text-primary">AI</span>
              </span>
            </Link>
            <p className="text-sm text-muted-foreground mb-4 max-w-xs">
              AI-powered venture intelligence for founders, investors, and accelerators. Early access available.
            </p>
            <p className="text-xs text-muted-foreground/60">
              Powered by <span className="text-muted-foreground">Predictron</span>
            </p>
          </div>

          <div>
            <h4 className="font-semibold mb-4 text-sm">Product</h4>
            <ul className="space-y-3">
              {footerLinks.product.map((link) => (
                <li key={link.name}>
                  {link.href.startsWith("http") ? (
                    <a href={link.href} target="_blank" rel="noopener noreferrer" className="text-sm text-muted-foreground hover:text-foreground transition-colors">
                      {link.name}
                    </a>
                  ) : (
                    <Link href={link.href} className="text-sm text-muted-foreground hover:text-foreground transition-colors">
                      {link.name}
                    </Link>
                  )}
                </li>
              ))}
            </ul>
          </div>

          <div>
            <h4 className="font-semibold mb-4 text-sm">Connect</h4>
            <ul className="space-y-3">
              <li>
                <button onClick={() => setIsModalOpen(true)} className="text-sm text-muted-foreground hover:text-foreground transition-colors">
                  Early Access
                </button>
              </li>
              {footerLinks.company.map((link) => (
                <li key={link.name}>
                  {link.href.startsWith("http") || link.href.startsWith("mailto") ? (
                    <a href={link.href} target="_blank" rel="noopener noreferrer" className="text-sm text-muted-foreground hover:text-foreground transition-colors">
                      {link.name}
                    </a>
                  ) : (
                    <Link href={link.href} className="text-sm text-muted-foreground hover:text-foreground transition-colors">
                      {link.name}
                    </Link>
                  )}
                </li>
              ))}
            </ul>
          </div>

          <div>
            <h4 className="font-semibold mb-4 text-sm">Support</h4>
            <ul className="space-y-3">
              {footerLinks.resources.map((link) => (
                <li key={link.name}>
                  {link.href.startsWith("http") || link.href.startsWith("mailto") ? (
                    <a href={link.href} target="_blank" rel="noopener noreferrer" className="text-sm text-muted-foreground hover:text-foreground transition-colors">
                      {link.name}
                    </a>
                  ) : (
                    <Link href={link.href} className="text-sm text-muted-foreground hover:text-foreground transition-colors">
                      {link.name}
                    </Link>
                  )}
                </li>
              ))}
            </ul>
          </div>
        </div>

        <div className="flex flex-col sm:flex-row items-center justify-between pt-8 border-t border-white/10">
          <p className="text-sm text-muted-foreground mb-4 sm:mb-0">
            © {new Date().getFullYear()} InveX AI. All rights reserved.
          </p>
          <div className="flex items-center gap-4">
            <a href="https://twitter.com/invex_ai" target="_blank" rel="noopener noreferrer" className="text-muted-foreground hover:text-foreground transition-colors">
              <Twitter className="w-5 h-5" />
            </a>
            <a href="https://linkedin.com/company/invex-ai" target="_blank" rel="noopener noreferrer" className="text-muted-foreground hover:text-foreground transition-colors">
              <Linkedin className="w-5 h-5" />
            </a>
            <a href="https://github.com/invex-ai" target="_blank" rel="noopener noreferrer" className="text-muted-foreground hover:text-foreground transition-colors">
              <Github className="w-5 h-5" />
            </a>
          </div>
        </div>
      </div>
    </footer>

  <WaitlistModal
    isOpen={isModalOpen}
    onClose={() => setIsModalOpen(false)}
    sourcePage={pathname}
  />
    </>
  )
}
