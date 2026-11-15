'use server'

import { createAdminClient } from '@/lib/supabase/admin'
import { WaitlistEntry } from '@/lib/supabase/types'

export interface AdminWaitlistResult {
  success: boolean
  data?: WaitlistEntry[]
  total?: number
  error?: string
}

export async function getWaitlistEntries(): Promise<AdminWaitlistResult> {
  try {
    const supabase = createAdminClient()

    const { data, error, count } = await supabase
      .from('waitlist')
      .select('*', { count: 'exact' })
      .order('created_at', { ascending: false })

    if (error) {
      if (process.env.NODE_ENV !== 'production') {
        console.error('SUPABASE ERROR:', error)
        console.error('  code:', error.code)
        console.error('  message:', error.message)
        console.error('  details:', error.details)
        console.error('  hint:', error.hint)
      }
      return { success: false, error: 'Failed to fetch waitlist entries' }
    }

    return {
      success: true,
      data: data || [],
      total: count || 0,
    }
  } catch (exception) {
    if (process.env.NODE_ENV !== 'production') {
      console.error('SUPABASE EXCEPTION:', exception)
      if (exception instanceof Error) {
        console.error('  message:', exception.message)
        console.error('  stack:', exception.stack)
      }
    }
    return { success: false, error: 'Failed to fetch waitlist entries' }
  }
}