export interface ReportMeta {
  date: string;
  company: string;
  stage: string;
  overallScore: string;
}

export interface CompanySnapshot {
  founded: string;
  headquarters: string;
  fundingRaised: string;
  employees: string;
  currentARR: string;
  growthRate: string;
  productFocus: string;
  primaryMarket: string;
}

export interface MarketOpportunity {
  tam: string;
  tamGrowth: string;
  sam: string;
  analysis: string;
}

export interface BusinessModel {
  revenueModel: string;
  description: string;
  arpu: string;
  grossMargin: string;
  customerBreakdown: Array<{
    segment: string;
    count: number;
  }>;
}

export interface CompetitiveLandscape {
  position: string;
  competitors: string;
  differentiation: string;
  moat: string;
}

export interface FundingReadiness {
  score: string;
  strengths: string[];
  considerations: string[];
}

export interface RiskItem {
  name: string;
  level: "High" | "Medium" | "Low";
  description: string;
}

export interface Recommendation {
  title: string;
  description: string;
}

export const reportMeta: ReportMeta = {
  date: "July 9, 2026",
  company: "TechFlow AI",
  stage: "Series A",
  overallScore: "8.2/10",
};

export const companySnapshot: CompanySnapshot = {
  founded: "March 2023",
  headquarters: "San Francisco, CA",
  fundingRaised: "$4.2M Seed",
  employees: "22 team members",
  currentARR: "$2.4M",
  growthRate: "142% YoY",
  productFocus: "AI-powered analytics",
  primaryMarket: "Enterprise SaaS",
};

export const marketOpportunity: MarketOpportunity = {
  tam: "$12.5B",
  tamGrowth: "18% CAGR",
  sam: "$2.1B",
  analysis: "Enterprise analytics market expanding rapidly with shift to AI-powered insights. TechFlow AI positioned in fast-growing segment with strong tailwinds. Current market penetration under 0.2% suggests significant runway. Competitive landscape includes larger players but TechFlow differentiates on ease of integration and cost efficiency.",
};

export const businessModel: BusinessModel = {
  revenueModel: "SaaS subscription with usage-based overage pricing",
  description: "SaaS subscription with usage-based overage pricing",
  arpu: "$12,500",
  grossMargin: "72%",
  customerBreakdown: [
    { segment: "Enterprise (>$50K ARR)", count: 12 },
    { segment: "Mid-market ($10-50K ARR)", count: 18 },
    { segment: "SMB (<$10K ARR)", count: 12 },
  ],
};

export const competitiveLandscape: CompetitiveLandscape = {
  position: "8.0/10",
  competitors: "Looker (enterprise focus), Chartio (mid-market), Metabase (open-source)",
  differentiation: "Superior UX, faster deployment (4 weeks vs 12), 40% cost advantage",
  moat: "Proprietary data model, strong customer relationships, switching costs",
};

export const fundingReadiness: FundingReadiness = {
  score: "8.2/10",
  strengths: [
    "Strong PMF validation",
    "Experienced founding team",
    "Clear unit economics",
    "Growing customer base",
  ],
  considerations: [
    "Customer concentration risk",
    "Limited enterprise references",
    "Competitive pressure increasing",
    "Product roadmap clarity needed",
  ],
};

export const risks: RiskItem[] = [
  {
    name: "Market Risk",
    level: "Medium",
    description: "Enterprise analytics market consolidation could impact competitive positioning",
  },
  {
    name: "Execution Risk",
    level: "Low",
    description: "Strong founding team track record mitigates execution concerns",
  },
  {
    name: "Customer Concentration",
    level: "Medium",
    description: "Top 5 customers represent 38% of ARR; diversification needed pre-IPO",
  },
  {
    name: "Technology Risk",
    level: "Low",
    description: "Proprietary tech stack stable; hiring engineers remains ongoing challenge",
  },
];

export const recommendations: Recommendation[] = [
  {
    title: "Deeper Due Diligence",
    description: "Conduct technical architecture review and customer reference calls to validate product defensibility",
  },
  {
    title: "Customer Concentration Strategy",
    description: "Discuss customer acquisition roadmap and concentration mitigation plans with founding team",
  },
  {
    title: "Series A Positioning",
    description: "Recommend positioning for $20-25M Series A; timeline suggests 6-month window ideal",
  },
  {
    title: "Strategic Follow-up",
    description: "Schedule follow-up engagement post-Series A funding announcement",
  },
];