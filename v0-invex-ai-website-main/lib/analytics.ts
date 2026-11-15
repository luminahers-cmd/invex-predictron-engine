import { WaitlistInsert } from '@/lib/supabase/types'

export interface AnalyticsEvent {
  event: string
  properties?: Record<string, unknown>
}

export function trackWaitlistSignup(data: WaitlistInsert): void {
  const event: AnalyticsEvent = {
    event: 'waitlist_signup',
    properties: {
      role: data.role,
      source_page: data.source_page,
      has_company: !!data.company,
      has_name: !!data.name,
      utm_source: data.utm_source,
      utm_medium: data.utm_medium,
      utm_campaign: data.utm_campaign,
    },
  }

  // In production, send to PostHog, Vercel Analytics, etc.
  // Example for PostHog:
  // if (typeof window !== 'undefined' && window.posthog) {
  //   window.posthog.capture(event.event, event.properties)
  // }
  
  // Example for Vercel Analytics:
  // if (typeof window !== 'undefined') {
  //   window.va?.track(event.event, event.properties)
  // }

  // Console log for development
  if (process.env.NODE_ENV === 'development') {
    console.log('[Analytics]', event)
  }
}

export function trackWaitlistError(error: string, data: Partial<WaitlistInsert>): void {
  const event: AnalyticsEvent = {
    event: 'waitlist_error',
    properties: {
      error,
      role: data.role,
      source_page: data.source_page,
    },
  }

  if (process.env.NODE_ENV === 'development') {
    console.log('[Analytics]', event)
  }
}