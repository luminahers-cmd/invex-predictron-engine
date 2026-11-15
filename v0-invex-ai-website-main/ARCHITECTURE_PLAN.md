# InveX AI Frontend - Production Architecture Plan

## 1. Current Architecture Assessment

### 1.1 Repository Structure
```
InveX-Frontend/
├── app/
│   ├── globals.css          # Tailwind v4 + custom CSS variables (dark theme)
│   ├── layout.tsx           # Root layout with fonts, analytics
│   ├── page.tsx             # Home page (landing + dashboard preview)
│   └── report/page.tsx      # Sample report page
├── components/
│   ├── invex/               # Application-specific components (13 files)
│   │   ├── dashboard-preview.tsx    # 273 lines - DUPLICATE
│   │   ├── platform-dashboard.tsx   # 297 lines - DUPLICATE
│   │   ├── hero.tsx
│   │   ├── navbar.tsx
│   │   ├── ai-workflow.tsx
│   │   ├── security-trust.tsx
│   │   ├── predictive-analytics.tsx
│   │   ├── enterprise-intelligence.tsx
│   │   ├── why-invex.tsx
│   │   ├── founder-vision.tsx
│   │   ├── sample-report.tsx
│   │   ├── final-cta.tsx
│   │   ├── early-access-modal.tsx
│   │   └── footer.tsx
│   └── ui/                  # shadcn/ui components (39 files)
├── hooks/
│   ├── use-mobile.ts
│   └── use-toast.ts
├── lib/
│   └── utils.ts             # cn() utility only
├── styles/
│   └── globals.css          # Duplicate light theme (unused)
└── public/
```

### 1.2 Critical Issues Identified

| Issue | Severity | Location |
|-------|----------|----------|
| **Duplicated dashboard logic** | Critical | `dashboard-preview.tsx` + `platform-dashboard.tsx` (570 lines combined, ~70% overlap) |
| **Inline mock datasets** | High | Both dashboard files + `predictive-analytics.tsx` + `sample-report.tsx` |
| **No API layer** | High | Components directly use mock data |
| **Magic animation numbers** | Medium | Framer Motion delays/durations scattered (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.1, 1.2) |
| **No shared component abstractions** | Medium | GlassCard, KPICard, ChartContainer, SectionWrapper repeated |
| **Accessibility gaps** | Medium | Missing aria-labels, focus management, reduced motion support |
| **No state management** | Low | Only local useState, no global/cache layer |
| **Duplicate globals.css** | Low | `app/globals.css` (dark) + `styles/globals.css` (light, unused) |

### 1.3 Component Duplication Analysis

**dashboard-preview.tsx vs platform-dashboard.tsx:**

| Pattern | dashboard-preview | platform-dashboard |
|---------|-------------------|-------------------|
| Glass card wrapper | `glass rounded-xl p-4` | `glass rounded-xl p-4` |
| KPI card structure | 4 cards, grid-cols-4 | 4 cards, grid-cols-4 |
| KPI trend indicator | TrendingUp/Down + color | Icon + color (positive/negative) |
| Chart container | `ResponsiveContainer` + AreaChart | `ResponsiveContainer` + AreaChart/BarChart/PieChart |
| Chart gradients | LinearGradient defs | LinearGradient defs |
| Animation stagger | `delay: 0.5 + i * 0.1` | `delay: 0.4 + i * 0.1` |
| Section grid | `grid grid-cols-12 gap-4` | `grid grid-cols-12 gap-4` |
| Alert/notification list | 3 items, color-coded dots | 3 items, color-coded dots |
| Quick actions / Insights | 4 buttons | AI Insights panel |

---

## 2. Proposed Folder Structure

```
InveX-Frontend/
├── app/
│   ├── globals.css              # Single source of truth (dark theme only)
│   ├── layout.tsx
│   ├── page.tsx                 # Home - composes sections
│   ├── report/page.tsx          # Report page
│   ├── (dashboard)/             # Future: protected dashboard routes
│   │   ├── layout.tsx
│   │   ├── overview/page.tsx
│   │   ├── analytics/page.tsx
│   │   └── reports/page.tsx
│   └── api/                     # Next.js API routes (if needed)
│       └── v1/
├── components/
│   ├── invex/                   # Feature components (refactored)
│   │   ├── dashboard/           # NEW: Shared dashboard components
│   │   │   ├── DashboardShell.tsx
│   │   │   ├── KPICard.tsx
│   │   │   ├── KPIRow.tsx
│   │   │   ├── ChartCard.tsx
│   │   │   ├── InsightPanel.tsx
│   │   │   ├── AlertList.tsx
│   │   │   ├── RiskBars.tsx
│   │   │   ├── QuickActions.tsx
│   │   │   ├── CompetitiveRadar.tsx
│   │   │   └── index.ts
│   │   ├── landing/             # Landing page sections
│   │   │   ├── Hero.tsx
│   │   │   ├── AIWorkflow.tsx
│   │   │   ├── PredictiveAnalytics.tsx
│   │   │   ├── EnterpriseIntelligence.tsx
│   │   │   ├── WhyInvex.tsx
│   │   │   ├── SecurityTrust.tsx
│   │   │   ├── FounderVision.tsx
│   │   │   ├── FinalCTA.tsx
│   │   │   └── index.ts
│   │   ├── navbar.tsx
│   │   ├── footer.tsx
│   │   ├── early-access-modal.tsx
│   │   └── sample-report.tsx
│   ├── shared/                  # NEW: Truly reusable primitives
│   │   ├── GlassCard.tsx
│   │   ├── SectionWrapper.tsx
│   │   ├── ChartContainer.tsx
│   │   ├── GradientDefs.tsx
│   │   ├── StaggeredMotion.tsx
│   │   ├── IconBadge.tsx
│   │   ├── MetricDisplay.tsx
│   │   ├── TrendIndicator.tsx
│   │   ├── DataTable.tsx
│   │   └── index.ts
│   └── ui/                      # shadcn/ui (unchanged)
├── hooks/
│   ├── use-mobile.ts
│   ├── use-toast.ts
│   ├── use-reduced-motion.ts    # NEW
│   ├── use-in-view.ts           # NEW: wrapper for framer-motion
│   └── use-animation.ts         # NEW: centralized animation config
├── lib/
│   ├── utils.ts                 # cn() + helpers
│   ├── api/                     # NEW: Production API layer
│   │   ├── client.ts            # Fetch wrapper with interceptors
│   │   ├── analysis.ts          # Analysis endpoints
│   │   ├── reports.ts           # Report endpoints
│   │   ├── auth.ts              # Auth endpoints
│   │   ├── types.ts             # Shared API types
│   │   └── index.ts
│   ├── data/                    # NEW: Typed mock data (separated from UI)
│   │   ├── dashboard.ts
│   │   ├── predictive.ts
│   │   ├── sample-report.ts
│   │   └── index.ts
│   ├── animations/              # NEW: Centralized animation system
│   │   ├── tokens.ts            # Timing, easing, delays
│   │   ├── variants.ts          # Framer Motion variants
│   │   └── index.ts
│   └── accessibility/           # NEW: A11y utilities
│       ├── focus.ts
│       ├── aria.ts
│       └── index.ts
├── types/                       # NEW: Global TypeScript types
│   ├── dashboard.ts
│   ├── api.ts
│   └── index.ts
├── styles/
│   └── globals.css              # REMOVE (duplicate)
└── public/
```

---

## 3. Reusable Component Hierarchy

### 3.1 Shared Primitives (`components/shared/`)

| Component | Purpose | Replaces |
|-----------|---------|----------|
| `GlassCard` | Consistent glass morphism wrapper | `className="glass rounded-xl p-4"` (20+ occurrences) |
| `GlassCardStrong` | Stronger glass variant | `className="glass-strong rounded-2xl p-6"` |
| `SectionWrapper` | Page section with gradient bg + container | Repeated section structure (8+ sections) |
| `ChartContainer` | ResponsiveContainer + CartesianGrid + Axes + Tooltip | 8+ chart implementations |
| `GradientDefs` | SVG linearGradient definitions | Duplicated in every chart |
| `StaggeredMotion` | Wrapper for staggered children animation | Manual `delay: base + i * step` |
| `KPICard` | Metric + label + trend indicator | 8+ KPI card implementations |
| `TrendIndicator` | Up/down arrow + colored change text | Duplicated logic |
| `IconBadge` | Icon in colored circle/square | 15+ icon wrapper patterns |
| `AlertItem` | Notification row with colored dot | 2 alert list implementations |
| `RiskBar` | Horizontal progress bar with color thresholds | Risk analysis bars |
| `MetricDisplay` | Large value + label + optional change | KPI cards, report metrics |
| `DataGrid` | Responsive grid with col-span logic | `grid grid-cols-12 gap-4` pattern |

### 3.2 Dashboard-Specific Components (`components/invex/dashboard/`)

| Component | Purpose | Source |
|-----------|---------|--------|
| `DashboardShell` | Outer container: header + grid + glass wrapper | Both dashboards |
| `DashboardHeader` | Top bar with title, actions, status | Both dashboards |
| `KPIRow` | Row of 4 KPICards with stagger | Both dashboards |
| `ChartCard` | Glass card + ChartContainer + title/legend | Both dashboards |
| `InsightPanel` | AI insights with icon + type badge | Both dashboards |
| `AlertList` | List of AlertItems with "N new" badge | Both dashboards |
| `RiskBars` | Vertical list of RiskBars | dashboard-preview |
| `QuickActions` | Grid of action buttons | dashboard-preview |
| `CompetitiveRadar` | PieChart + legend list | platform-dashboard |
| `FundingReadinessChart` | BarChart + target line | platform-dashboard |

### 3.3 Component Composition Example

```tsx
// BEFORE: 273 lines in dashboard-preview.tsx
// AFTER: ~40 lines composing shared components

import { DashboardShell, DashboardHeader, KPIRow, ChartCard, InsightPanel, AlertList, RiskBars, QuickActions } from '@/components/invex/dashboard';
import { dashboardKPIs, forecastData, riskData, alerts, quickActions } from '@/lib/data/dashboard';

export function DashboardPreview({ onOpenEarlyAccess }) {
  return (
    <DashboardShell onSearch={onOpenEarlyAccess}>
      <DashboardHeader 
        title="Revenue Intelligence" 
        subtitle="Live Preview" 
        actions={<SearchButton onClick={onOpenEarlyAccess} />}
      />
      <KPIRow data={dashboardKPIs} />
      <ChartCard 
        title="Revenue Forecasting" 
        subtitle="Actual vs AI Predicted"
        legend={[{ color: 'primary', label: 'Actual' }, { color: 'emerald', label: 'Predicted' }]}
      >
        <AreaChart data={forecastData} series={['actual', 'predicted']} />
      </ChartCard>
      <InsightPanel insights={aiInsights} />
      <RiskBars data={riskData} />
      <AlertList alerts={alerts} newCount={3} />
      <QuickActions actions={quickActions} onAction={onOpenEarlyAccess} />
    </DashboardShell>
  );
}
```

---

## 4. API Architecture

### 4.1 API Client (`lib/api/client.ts`)

```typescript
// Centralized fetch wrapper with:
// - Base URL configuration
// - Request/response interceptors
// - Error handling & retry logic
// - Authentication token management
// - Request deduplication
// - Response caching (SWR/TanStack Query ready)
```

### 4.2 API Modules

| Module | Endpoints | Types |
|--------|-----------|-------|
| `analysis.ts` | `POST /analysis/startup`, `GET /analysis/:id`, `GET /analysis/:id/status` | `StartupAnalysisRequest`, `AnalysisResult`, `AnalysisStatus` |
| `reports.ts` | `GET /reports/:id`, `POST /reports/:id/export`, `GET /reports/templates` | `Report`, `ExportOptions`, `ReportTemplate` |
| `auth.ts` | `POST /auth/early-access`, `POST /auth/verify`, `GET /auth/me` | `EarlyAccessRequest`, `User`, `AuthTokens` |
| `dashboard.ts` | `GET /dashboard/kpis`, `GET /dashboard/forecast`, `GET /dashboard/alerts` | `KPIData`, `ForecastData`, `AlertData` |

### 4.3 Data Fetching Strategy

- **Server Components**: Initial data fetching for SEO-critical pages
- **Client Components**: SWR/TanStack Query for interactive data
- **Optimistic Updates**: For early access signup, user actions
- **Error Boundaries**: Per-section error states with retry

---

## 5. State Management Strategy

### 5.1 Current State
- Only local `useState`/`useRef`
- No global state, no caching
- Modal state lifted to page level

### 5.2 Proposed State Layers

| Layer | Tool | Scope |
|-------|------|-------|
| **Server State** | TanStack Query (React Query) | API data, caching, background refetch |
| **Client State** | React Context + useState (Phases 1-3), Zustand (Phase 4+) | UI state: modals, sidebar, theme, user preferences |
| **Form State** | React Hook Form + Zod | Early access form, future auth forms |
| **URL State** | Next.js Search Params | Filters, pagination, report views |

### 5.3 State Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    TanStack Query                       │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐   │
│  │Analysis │  │ Reports │  │Dashboard│  │  Auth   │   │
│  │ Queries │  │ Queries │  │ Queries │  │ Queries │   │
│  └─────────┘  └─────────┘  └─────────┘  └─────────┘   │
└─────────────────────────────────────────────────────────┘
┌─────────────────────────────────────────────────────────┐
│              React Context + useState                    │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐   │
│  │  Modal  │  │ Theme   │  │ Sidebar │  │  User   │   │
│  │  State  │  │ Prefs   │  │  State  │  │ Profile │   │
│  └─────────┘  └─────────┘  └─────────┘  └─────────┘   │
└─────────────────────────────────────────────────────────┘
  → Migrates to Zustand in Phase 4+ if needed
```

---

## 6. Data Flow

### 6.1 Current Flow (MVP)
```
Component → Inline Mock Data → JSX
```

### 6.2 Production Flow

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│   Page/      │────▶│  Server/     │────▶│  API Client  │────▶│  Backend API │
│  Component   │     │  Component   │     │  (lib/api)   │     │  (Future)    │
└──────────────┘     └──────────────┘     └──────────────┘     └──────────────┘
                            │                    │
                            ▼                    ▼
                     ┌──────────────┐     ┌──────────────┐
                     │ TanStack     │     │ Mock Data    │
                     │ Query Cache  │◀───▶│ (lib/data)   │
                     └──────────────┘     └──────────────┘
                            │
                            ▼
                     ┌──────────────┐
                     │ Shared UI    │
                     │ Components   │
                     └──────────────┘
```

### 6.3 Mock Data Strategy (Development)

```typescript
// lib/data/dashboard.ts
export const mockDashboardKPIs: KPIData[] = [
  { label: "Revenue Forecast", value: "$2.4M", change: "+12.5%", trend: "up" },
  // ...
];

export const mockForecastData: ForecastPoint[] = [
  { month: "Jan", actual: 42, predicted: 40 },
  // ...
];

// lib/api/dashboard.ts (development)
export async function fetchDashboardKPIs(): Promise<KPIData[]> {
  if (process.env.NODE_ENV === 'development') {
    await delay(300); // Simulate network
    return mockDashboardKPIs;
  }
  return apiClient.get('/dashboard/kpis');
}
```

---

## 7. Accessibility Improvements

### 7.1 Current Gaps
- No `aria-label` on icon-only buttons (Search, Bell, Settings, Close)
- No `role="alert"` for live notifications
- Focus management missing in modal
- No reduced motion support
- Heading hierarchy inconsistent (h2, h3, h4 mixed)
- Color-only indicators (trend colors, risk bars)
- No keyboard navigation for custom components

### 7.2 Required Improvements

| Area | Implementation |
|------|----------------|
| **Semantic HTML** | Consistent heading hierarchy (h1→h2→h3), `<section>` with `aria-labelledby` |
| **ARIA Labels** | All icon buttons: `aria-label="Search insights"`, `aria-label="Notifications"` |
| **Live Regions** | `role="status" aria-live="polite"` for alerts, form errors |
| **Focus Management** | Modal traps focus, restores on close; skip links |
| **Reduced Motion** | `prefers-reduced-motion` media query → disable Framer Motion animations |
| **Color Independence** | Trend: icon + text; Risk bars: label + pattern; Status: icon + text |
| **Keyboard Nav** | All interactive elements reachable, visible focus rings |
| **Screen Readers** | Chart data tables as alternative; `sr-only` for decorative elements |

### 7.3 Implementation Files

```
lib/accessibility/
├── focus.ts          # focusTrap, restoreFocus, skipLink
├── aria.ts           # generateId, liveRegion, describedBy
├── reduced-motion.ts # useReducedMotion hook, motionConfig
└── index.ts
```

---

## 8. Animation Architecture

### 8.1 Current Problems
- Magic numbers everywhere: `0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 0.9, 1.0, 1.1, 1.2`
- Inconsistent easing: `"easeOut"`, default, spring configs
- No centralized configuration
- Hard to maintain visual consistency

### 8.2 Centralized Animation System (`lib/animations/`)

```typescript
// lib/animations/tokens.ts
export const animationTokens = {
  // Durations
  duration: {
    instant: 0.05,
    fast: 0.15,
    normal: 0.25,
    slow: 0.4,
    slower: 0.6,
    slowest: 0.8,
  },
  
  // Easing
  easing: {
    standard: [0.4, 0, 0.2, 1] as const,      // Material standard
    expressive: [0.4, 0, 0.6, 1] as const,    // Material expressive
    easeOut: [0, 0, 0.2, 1] as const,         // CSS ease-out
    spring: { type: "spring", stiffness: 300, damping: 30 } as const,
    springGentle: { type: "spring", stiffness: 200, damping: 20 } as const,
  },
  
  // Stagger delays
  stagger: {
    item: 0.08,
    group: 0.15,
    section: 0.2,
  },
  
  // Viewport margins
  inView: {
    margin: "-100px",
    once: true,
  },
} as const;
```

```typescript
// lib/animations/variants.ts
export const motionVariants = {
  // Page section entrance
  section: {
    initial: { opacity: 0, y: 20 },
    animate: { opacity: 1, y: 0 },
    transition: { duration: animationTokens.duration.slow, ease: animationTokens.easing.standard },
  },
  
  // Staggered children
  staggerContainer: {
    animate: {
      transition: { staggerChildren: animationTokens.stagger.item },
    },
  },
  staggerItem: {
    initial: { opacity: 0, y: 16 },
    animate: { opacity: 1, y: 0 },
    transition: { duration: animationTokens.duration.normal, ease: animationTokens.easing.easeOut },
  },
  
  // Card hover
  cardHover: {
    scale: 1.02,
    transition: { duration: animationTokens.duration.fast, ease: animationTokens.easing.easeOut },
  },
  
  // Modal
  modalBackdrop: {
    initial: { opacity: 0 },
    animate: { opacity: 1 },
    exit: { opacity: 0 },
    transition: { duration: animationTokens.duration.fast },
  },
  modalContent: {
    initial: { opacity: 0, scale: 0.95, y: 20 },
    animate: { opacity: 1, scale: 1, y: 0 },
    exit: { opacity: 0, scale: 0.95, y: 20 },
    transition: { duration: animationTokens.duration.normal, ease: animationTokens.easing.standard },
  },
  
  // Success checkmark
  successIcon: {
    initial: { scale: 0 },
    animate: { scale: 1 },
    transition: { type: "spring", stiffness: 200, damping: 15, delay: 0.1 },
  },
} as const;
```

### 8.3 Usage

```tsx
import { motionVariants, animationTokens, useReducedMotion } from '@/lib/animations';

function MyComponent() {
  const prefersReducedMotion = useReducedMotion();
  const transition = prefersReducedMotion ? { duration: 0 } : animationTokens.duration.normal;
  
  return (
    <motion.div variants={motionVariants.section} style={{ transition }}>
      <motion.div variants={motionVariants.staggerContainer}>
        {items.map(item => (
          <motion.div key={item.id} variants={motionVariants.staggerItem} />
        ))}
      </motion.div>
    </motion.div>
  );
}
```

---

## 9. Implementation Roadmap

### Phase 1: Foundation (Week 1)
**Goal: Establish infrastructure without changing visuals**

| Task | Description | Files |
|------|-------------|-------|
| 1.1 | Create folder structure | New directories |
| 1.2 | Build animation tokens & variants | `lib/animations/` |
| 1.3 | Create shared UI primitives | `components/shared/` |
| 1.4 | Extract mock data to typed files | `lib/data/` |
| 1.5 | Add accessibility utilities | `lib/accessibility/` |
| 1.6 | Remove duplicate `styles/globals.css` | Delete file |
| 1.7 | Update `components.json` aliases | Config |

### Phase 2: API Layer & Data Architecture (Week 1-2)
**Goal: Production-ready data layer before component refactor**

| Task | Description | Files |
|------|-------------|-------|
| 2.1 | Implement `lib/api/client.ts` with interceptors | `lib/api/client.ts` |
| 2.2 | Create API modules: `analysis.ts`, `reports.ts`, `auth.ts`, `dashboard.ts` | `lib/api/` |
| 2.3 | Define TypeScript types for all API contracts | `types/api.ts`, `types/dashboard.ts` |
| 2.4 | Integrate TanStack Query provider | `app/providers.tsx` |
| 2.5 | Create query hooks for each data domain | `hooks/queries/` |
| 2.6 | Wire mock data through API layer (dev mode) | `lib/api/*.ts` |
| 2.7 | Add error boundaries & loading skeletons | `components/shared/` |

### Phase 3: Dashboard Refactor (Week 2-3)
**Goal: Eliminate duplication, preserve identical visuals, integrate with API layer**

| Task | Description | Files |
|------|-------------|-------|
| 3.1 | Create `DashboardShell`, `DashboardHeader` | `components/invex/dashboard/` |
| 3.2 | Create `KPICard`, `KPIRow`, `TrendIndicator` | `components/shared/`, `components/invex/dashboard/` |
| 3.3 | Create `ChartCard`, `ChartContainer`, `GradientDefs` | `components/shared/`, `components/invex/dashboard/` |
| 3.4 | Create `InsightPanel`, `AlertList`, `RiskBars`, `QuickActions` | `components/invex/dashboard/` |
| 3.5 | Create `CompetitiveRadar`, `FundingReadinessChart` | `components/invex/dashboard/` |
| 3.6 | Refactor `dashboard-preview.tsx` to compose new components + use query hooks | `components/invex/dashboard-preview.tsx` |
| 3.7 | Refactor `platform-dashboard.tsx` to compose new components + use query hooks | `components/invex/platform-dashboard.tsx` |
| 3.8 | Visual regression test both dashboards | Manual/automated |

### Phase 4: Landing Page Components (Week 3-4)
**Goal: Apply shared primitives to landing sections, use API layer**

| Task | Description | Files |
|------|-------------|-------|
| 4.1 | Refactor `Hero` to use `SectionWrapper`, `GlassCard` | `components/invex/landing/Hero.tsx` |
| 4.2 | Refactor `AIWorkflow` | `components/invex/landing/AIWorkflow.tsx` |
| 4.3 | Refactor `PredictiveAnalytics` | `components/invex/landing/PredictiveAnalytics.tsx` |
| 4.4 | Refactor `EnterpriseIntelligence` | `components/invex/landing/EnterpriseIntelligence.tsx` |
| 4.5 | Refactor `WhyInvex` | `components/invex/landing/WhyInvex.tsx` |
| 4.6 | Refactor `SecurityTrust` | `components/invex/landing/SecurityTrust.tsx` |
| 4.7 | Refactor `FounderVision` | `components/invex/landing/FounderVision.tsx` |
| 4.8 | Refactor `FinalCTA` | `components/invex/landing/FinalCTA.tsx` |

### Phase 5: Accessibility & Polish (Week 4-5)
**Goal: WCAG 2.1 AA compliance**

| Task | Description | Files |
|------|-------------|-------|
| 5.1 | Audit all components for ARIA labels | All components |
| 5.2 | Implement focus management in modal | `components/invex/early-access-modal.tsx` |
| 5.3 | Add reduced motion support | `lib/animations/`, all motion components |
| 5.4 | Fix heading hierarchy across pages | All page/section components |
| 5.5 | Add color-independent indicators | `TrendIndicator`, `RiskBar`, `AlertItem` |
| 5.6 | Keyboard navigation for custom components | `QuickActions`, `CompetitiveRadar` |
| 5.7 | Screen reader alternatives for charts | `ChartContainer` with data table |
| 5.8 | Run axe-core audit | CI integration |

### Phase 6: State Management & Optimization (Week 5-6)
**Goal: Scalable client state (introduce Zustand only if needed)**

| Task | Description | Files |
|------|-------------|-------|
| 6.1 | Evaluate need for global client state | — |
| 6.2 | If needed: set up Zustand store for UI state | `lib/store/` |
| 6.3 | Move modal state, theme, sidebar to store | `components/invex/` |
| 6.4 | Configure TanStack Query defaults | `app/providers.tsx` |
| 6.5 | Add request deduplication & caching | `lib/api/client.ts` |
| 6.6 | Implement optimistic updates for early access | `components/invex/early-access-modal.tsx` |
| 6.7 | Code splitting & lazy loading | `next.config.mjs`, dynamic imports |
| 6.8 | Bundle analysis & optimization | `next build && @next/bundle-analyzer` |

### Phase 7: Production Testing & Validation (Week 6-7)
**Goal: Production readiness through real-user validation**

| Task | Description |
|------|-------------|
| 7.1 | Unit tests for shared components (Vitest + React Testing Library) |
| 7.2 | Integration tests for API layer |
| 7.3 | Visual regression tests (Playwright) |
| 7.4 | Accessibility tests (axe-core in CI) |
| 7.5 | **Real-user validation sessions** - observed usability testing with 5-8 target users |
| 7.6 | Performance profiling with Real User Monitoring (RUM) |
| 7.7 | Architecture decision records (ADRs) |
| 7.8 | Component usage documentation |
| 7.9 | Performance baseline (Lighthouse CI) |

---

## 10. Risk Mitigation

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| Visual regression during refactor | High | High | Phase 3: refactor one dashboard at a time, pixel-perfect comparison |
| Animation timing drift | Medium | Medium | Centralized tokens, snapshot testing for variants |
| Bundle size increase | Low | Medium | Tree-shaking, dynamic imports, bundle analysis |
| TypeScript errors during extraction | Medium | Low | Strict mode, incremental migration |
| shadcn/ui version conflicts | Low | Low | Lock versions, test upgrades separately |
| Team unfamiliarity with new patterns | Medium | Medium | Documentation, pair programming, real-user validation |
| API layer integration delays | Medium | High | Phase 2 delivers API layer first; mock mode for dev |

---

## 11. Success Criteria

- [ ] **Zero visual changes** - Pixel-perfect match to current production
- [ ] **50%+ reduction** in dashboard code lines (570 → ~250)
- [ ] **Zero inline mock data** in presentation components
- [ ] **100% components** use shared primitives
- [ ] **WCAG 2.1 AA** compliance (axe-core score 0 violations)
- [ ] **Centralized animations** - Zero magic numbers in components
- [ ] **API layer** - All data fetching through `lib/api/`
- [ ] **Type safety** - Strict TypeScript, no `any` in new code
- [ ] **Bundle size** - No increase vs current baseline
- [ ] **Lighthouse** - Performance ≥ 90, Accessibility ≥ 95

---

## 12. Approval Checklist

Before implementation begins, confirm:

- [ ] Architecture plan reviewed and approved
- [ ] Folder structure changes acceptable
- [ ] Animation token values match design intent
- [ ] API contract types align with backend (or mock) expectations
- [ ] Accessibility requirements prioritized correctly
- [ ] Timeline and phases aligned with team capacity
- [ ] Visual regression testing approach defined
- [ ] Rollback plan documented

---

*Document Version: 1.0*  
*Created: 2026-07-31*  
*Status: Awaiting Approval*