"use client"

import { motion } from "framer-motion"
import { ArrowRight, TrendingUp, Users, Target, AlertCircle, CheckCircle2, Download } from "lucide-react"
import { Button } from "@/components/ui/button"

interface SampleReportProps {
  onOpenEarlyAccess?: () => void
}

export function SampleReport({ onOpenEarlyAccess = () => {} }: SampleReportProps) {
  return (
    <div className="min-h-screen bg-background text-foreground pt-24">
      {/* Header */}
      <div className="border-b border-white/10">
        <div className="max-w-5xl mx-auto px-4 sm:px-6 py-8">
          <div className="flex items-center justify-between mb-6">
            <div>
              <div className="text-xs font-medium text-primary mb-2">DEMONSTRATION REPORT</div>
              <h1 className="text-3xl sm:text-4xl font-semibold tracking-tight">Venture Intelligence Report</h1>
              <p className="text-muted-foreground mt-2">Sample analysis showcasing InveX AI capabilities</p>
            </div>
            <Button size="sm" variant="outline" className="hidden sm:flex gap-2" onClick={onOpenEarlyAccess}>
              <Download className="w-4 h-4" />
              Export PDF
            </Button>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 text-sm">
            <div>
              <p className="text-muted-foreground text-xs">Report Date</p>
              <p className="font-medium">July 9, 2026</p>
            </div>
            <div>
              <p className="text-muted-foreground text-xs">Company</p>
              <p className="font-medium">TechFlow AI</p>
            </div>
            <div>
              <p className="text-muted-foreground text-xs">Stage</p>
              <p className="font-medium">Series A</p>
            </div>
            <div>
              <p className="text-muted-foreground text-xs">Overall Score</p>
              <p className="font-medium text-primary text-lg">8.2/10</p>
            </div>
          </div>
        </div>
      </div>

      {/* Content */}
      <div className="max-w-5xl mx-auto px-4 sm:px-6 py-12">
        {/* Executive Summary */}
        <motion.section
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6 }}
          viewport={{ once: true }}
          className="mb-16"
        >
          <h2 className="text-2xl font-semibold mb-6">Executive Summary</h2>
          <div className="bg-white/5 border border-white/10 rounded-lg p-6">
            <p className="text-muted-foreground leading-relaxed mb-4">
              TechFlow AI represents a compelling Series A opportunity with strong market timing and experienced founding team. The company has achieved 142% YoY growth with $2.4M ARR in a $12.5B TAM. Current funding readiness score of 8.2/10 reflects excellent product-market fit and go-to-market execution.
            </p>
            <p className="text-muted-foreground leading-relaxed">
              Key recommendation: Strong investment candidate pending deeper technical diligence and customer concentration analysis. Recommend follow-on engagement with founding team regarding Series A funding strategy.
            </p>
          </div>
        </motion.section>

        {/* Company Snapshot */}
        <motion.section
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6, delay: 0.1 }}
          viewport={{ once: true }}
          className="mb-16"
        >
          <h2 className="text-2xl font-semibold mb-6">Company Snapshot</h2>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-6">
            <div className="bg-white/5 border border-white/10 rounded-lg p-6">
              <p className="text-xs text-muted-foreground mb-1">Founded</p>
              <p className="font-semibold text-lg mb-4">March 2023</p>
              <p className="text-xs text-muted-foreground mb-1">Headquarters</p>
              <p className="font-semibold">San Francisco, CA</p>
            </div>
            <div className="bg-white/5 border border-white/10 rounded-lg p-6">
              <p className="text-xs text-muted-foreground mb-1">Funding Raised</p>
              <p className="font-semibold text-lg mb-4">$4.2M Seed</p>
              <p className="text-xs text-muted-foreground mb-1">Employees</p>
              <p className="font-semibold">22 team members</p>
            </div>
            <div className="bg-white/5 border border-white/10 rounded-lg p-6">
              <p className="text-xs text-muted-foreground mb-1">Current ARR</p>
              <p className="font-semibold text-lg mb-4">$2.4M</p>
              <p className="text-xs text-muted-foreground mb-1">Growth Rate</p>
              <p className="font-semibold">142% YoY</p>
            </div>
            <div className="bg-white/5 border border-white/10 rounded-lg p-6">
              <p className="text-xs text-muted-foreground mb-1">Product Focus</p>
              <p className="font-semibold">AI-powered analytics</p>
              <p className="text-xs text-muted-foreground mt-3 mb-1">Primary Market</p>
              <p className="font-semibold">Enterprise SaaS</p>
            </div>
          </div>
        </motion.section>

        {/* Market Opportunity */}
        <motion.section
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6, delay: 0.2 }}
          viewport={{ once: true }}
          className="mb-16"
        >
          <h2 className="text-2xl font-semibold mb-6">Market Opportunity</h2>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-6 mb-6">
            <div className="bg-white/5 border border-white/10 rounded-lg p-6">
              <Target className="w-5 h-5 text-primary mb-3" />
              <p className="text-xs text-muted-foreground mb-1">TAM</p>
              <p className="text-2xl font-semibold">$12.5B</p>
            </div>
            <div className="bg-white/5 border border-white/10 rounded-lg p-6">
              <TrendingUp className="w-5 h-5 text-emerald-400 mb-3" />
              <p className="text-xs text-muted-foreground mb-1">TAM Growth</p>
              <p className="text-2xl font-semibold">18% CAGR</p>
            </div>
            <div className="bg-white/5 border border-white/10 rounded-lg p-6">
              <Users className="w-5 h-5 text-blue-400 mb-3" />
              <p className="text-xs text-muted-foreground mb-1">SAM</p>
              <p className="text-2xl font-semibold">$2.1B</p>
            </div>
          </div>
          <div className="bg-white/5 border border-white/10 rounded-lg p-6">
            <p className="text-xs text-muted-foreground mb-2">Market Analysis</p>
            <p className="text-muted-foreground leading-relaxed">
              Enterprise analytics market expanding rapidly with shift to AI-powered insights. TechFlow AI positioned in fast-growing segment with strong tailwinds. Current market penetration under 0.2% suggests significant runway. Competitive landscape includes larger players but TechFlow differentiates on ease of integration and cost efficiency.
            </p>
          </div>
        </motion.section>

        {/* Business Model */}
        <motion.section
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6, delay: 0.3 }}
          viewport={{ once: true }}
          className="mb-16"
        >
          <h2 className="text-2xl font-semibold mb-6">Business Model</h2>
          <div className="space-y-4">
            <div className="bg-white/5 border border-white/10 rounded-lg p-6">
              <h3 className="font-semibold mb-2">Revenue Model</h3>
              <p className="text-muted-foreground text-sm mb-4">SaaS subscription with usage-based overage pricing</p>
              <div className="grid grid-cols-2 gap-4">
                <div>
                  <p className="text-xs text-muted-foreground">ARPU</p>
                  <p className="font-semibold">$12,500</p>
                </div>
                <div>
                  <p className="text-xs text-muted-foreground">Gross Margin</p>
                  <p className="font-semibold">72%</p>
                </div>
              </div>
            </div>
            <div className="bg-white/5 border border-white/10 rounded-lg p-6">
              <h3 className="font-semibold mb-2">Customer Base</h3>
              <p className="text-muted-foreground text-sm">42 paying customers with 8.5% MoM net retention</p>
              <div className="mt-4 text-sm">
                <p className="text-muted-foreground mb-2">Customer Breakdown:</p>
                <div className="space-y-2">
                  <div className="flex justify-between text-sm">
                    <span className="text-muted-foreground">Enterprise (&gt;$50K ARR)</span>
                    <span className="font-medium">12 customers</span>
                  </div>
                  <div className="flex justify-between text-sm">
                    <span className="text-muted-foreground">Mid-market ($10-50K ARR)</span>
                    <span className="font-medium">18 customers</span>
                  </div>
                  <div className="flex justify-between text-sm">
                    <span className="text-muted-foreground">SMB (&lt;$10K ARR)</span>
                    <span className="font-medium">12 customers</span>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </motion.section>

        {/* Competitive Landscape */}
        <motion.section
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6, delay: 0.4 }}
          viewport={{ once: true }}
          className="mb-16"
        >
          <h2 className="text-2xl font-semibold mb-6">Competitive Landscape</h2>
          <div className="space-y-4">
            <div className="bg-white/5 border border-white/10 rounded-lg p-6">
              <div className="flex justify-between items-start mb-3">
                <div>
                  <h3 className="font-semibold">Competitive Position</h3>
                  <p className="text-xs text-muted-foreground mt-1">Market share and positioning analysis</p>
                </div>
                <span className="text-primary font-semibold">8.0/10</span>
              </div>
              <div className="space-y-3 text-sm">
                <div>
                  <p className="text-muted-foreground mb-1">Primary Competitors:</p>
                  <p className="text-muted-foreground">Looker (enterprise focus), Chartio (mid-market), Metabase (open-source)</p>
                </div>
                <div>
                  <p className="text-muted-foreground mb-1">Key Differentiation:</p>
                  <p className="text-muted-foreground">Superior UX, faster deployment (4 weeks vs 12), 40% cost advantage</p>
                </div>
                <div>
                  <p className="text-muted-foreground mb-1">Competitive Moat:</p>
                  <p className="text-muted-foreground">Proprietary data model, strong customer relationships, switching costs</p>
                </div>
              </div>
            </div>
          </div>
        </motion.section>

        {/* Funding Readiness */}
        <motion.section
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6, delay: 0.5 }}
          viewport={{ once: true }}
          className="mb-16"
        >
          <h2 className="text-2xl font-semibold mb-6">Funding Readiness</h2>
          <div className="bg-white/5 border border-white/10 rounded-lg p-6">
            <div className="mb-6">
              <div className="flex justify-between items-center mb-2">
                <p className="text-sm font-medium">Series A Readiness</p>
                <p className="text-sm font-semibold text-primary">8.2/10</p>
              </div>
              <div className="w-full bg-white/10 rounded-full h-2">
                <div className="bg-primary h-2 rounded-full" style={{ width: "82%" }}></div>
              </div>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <p className="text-xs text-emerald-400 font-medium mb-2 flex items-center gap-2">
                  <CheckCircle2 className="w-4 h-4" /> Strengths
                </p>
                <ul className="space-y-1 text-sm text-muted-foreground">
                  <li>• Strong PMF validation</li>
                  <li>• Experienced founding team</li>
                  <li>• Clear unit economics</li>
                  <li>• Growing customer base</li>
                </ul>
              </div>
              <div>
                <p className="text-xs text-amber-400 font-medium mb-2 flex items-center gap-2">
                  <AlertCircle className="w-4 h-4" /> Considerations
                </p>
                <ul className="space-y-1 text-sm text-muted-foreground">
                  <li>• Customer concentration risk</li>
                  <li>• Limited enterprise references</li>
                  <li>• Competitive pressure increasing</li>
                  <li>• Product roadmap clarity needed</li>
                </ul>
              </div>
            </div>
          </div>
        </motion.section>

        {/* Key Risks */}
        <motion.section
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6, delay: 0.6 }}
          viewport={{ once: true }}
          className="mb-16"
        >
          <h2 className="text-2xl font-semibold mb-6">Key Risks</h2>
          <div className="space-y-4">
            {[
              {
                name: "Market Risk",
                level: "Medium",
                description: "Enterprise analytics market consolidation could impact competitive positioning"
              },
              {
                name: "Execution Risk",
                level: "Low",
                description: "Strong founding team track record mitigates execution concerns"
              },
              {
                name: "Customer Concentration",
                level: "Medium",
                description: "Top 5 customers represent 38% of ARR; diversification needed pre-IPO"
              },
              {
                name: "Technology Risk",
                level: "Low",
                description: "Proprietary tech stack stable; hiring engineers remains ongoing challenge"
              }
            ].map((risk, idx) => (
              <div key={idx} className="bg-white/5 border border-white/10 rounded-lg p-4">
                <div className="flex justify-between items-start mb-2">
                  <h3 className="font-medium text-sm">{risk.name}</h3>
                  <span
                    className={`text-xs font-medium px-2 py-1 rounded ${
                      risk.level === "High"
                        ? "bg-red-500/20 text-red-400"
                        : risk.level === "Medium"
                          ? "bg-amber-500/20 text-amber-400"
                          : "bg-emerald-500/20 text-emerald-400"
                    }`}
                  >
                    {risk.level}
                  </span>
                </div>
                <p className="text-sm text-muted-foreground">{risk.description}</p>
              </div>
            ))}
          </div>
        </motion.section>

        {/* Strategic Recommendations */}
        <motion.section
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6, delay: 0.7 }}
          viewport={{ once: true }}
          className="mb-16"
        >
          <h2 className="text-2xl font-semibold mb-6">Strategic Recommendations</h2>
          <div className="bg-gradient-to-r from-primary/10 to-primary/5 border border-primary/20 rounded-lg p-6">
            <ol className="space-y-4">
              <li className="flex gap-4">
                <span className="flex items-center justify-center w-6 h-6 rounded-full bg-primary/30 text-primary text-xs font-semibold flex-shrink-0">
                  1
                </span>
                <div>
                  <p className="font-medium mb-1">Deeper Due Diligence</p>
                  <p className="text-sm text-muted-foreground">
                    Conduct technical architecture review and customer reference calls to validate product defensibility
                  </p>
                </div>
              </li>
              <li className="flex gap-4">
                <span className="flex items-center justify-center w-6 h-6 rounded-full bg-primary/30 text-primary text-xs font-semibold flex-shrink-0">
                  2
                </span>
                <div>
                  <p className="font-medium mb-1">Customer Concentration Strategy</p>
                  <p className="text-sm text-muted-foreground">
                    Discuss customer acquisition roadmap and concentration mitigation plans with founding team
                  </p>
                </div>
              </li>
              <li className="flex gap-4">
                <span className="flex items-center justify-center w-6 h-6 rounded-full bg-primary/30 text-primary text-xs font-semibold flex-shrink-0">
                  3
                </span>
                <div>
                  <p className="font-medium mb-1">Series A Positioning</p>
                  <p className="text-sm text-muted-foreground">
                    Recommend positioning for $20-25M Series A; timeline suggests 6-month window ideal
                  </p>
                </div>
              </li>
              <li className="flex gap-4">
                <span className="flex items-center justify-center w-6 h-6 rounded-full bg-primary/30 text-primary text-xs font-semibold flex-shrink-0">
                  4
                </span>
                <div>
                  <p className="font-medium mb-1">Strategic Follow-up</p>
                  <p className="text-sm text-muted-foreground">
                    Schedule follow-up engagement post-Series A funding announcement
                  </p>
                </div>
              </li>
            </ol>
          </div>
        </motion.section>

        {/* Footer CTA */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6, delay: 0.8 }}
          viewport={{ once: true }}
          className="text-center border-t border-white/10 pt-12"
        >
          <p className="text-muted-foreground mb-6">
            This is a demonstration report showcasing InveX AI's analytical capabilities.<br />
            <span className="text-foreground">Join Early Access to unlock full AI-powered venture intelligence.</span>
          </p>
          <Button size="lg" className="bg-primary hover:bg-primary/90" onClick={onOpenEarlyAccess}>
            Unlock Full Analysis <ArrowRight className="ml-2 h-4 w-4" />
          </Button>
        </motion.div>
      </div>
    </div>
  )
}
