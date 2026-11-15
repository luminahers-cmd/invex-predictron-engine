export interface WaitlistEntry {
  id: string
  email: string
  name: string | null
  company: string | null
  role: 'Founder' | 'Investor' | 'Accelerator' | 'Other'
  created_at: string
  source_page: string | null
  utm_source: string | null
  utm_medium: string | null
  utm_campaign: string | null
  utm_content: string | null
  utm_term: string | null
}

export interface WaitlistInsert {
  email: string
  name?: string | null
  company?: string | null
  role: 'Founder' | 'Investor' | 'Accelerator' | 'Other'
  source_page?: string | null
  utm_source?: string | null
  utm_medium?: string | null
  utm_campaign?: string | null
  utm_content?: string | null
  utm_term?: string | null
}