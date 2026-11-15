'use server'

import { createClient } from '@/lib/supabase/server'
import { WaitlistInsert } from '@/lib/supabase/types'
import { trackWaitlistSignup } from '@/lib/analytics'

export interface WaitlistResult {
  success: boolean
  error?: string
  duplicate?: boolean
}

export async function joinWaitlist(
  data: WaitlistInsert
): Promise<WaitlistResult> {
  const supabase = await createClient()

  // Validate email format
  const emailRegex = /^[^\s@]+@[^\s@]+\.[^\s@]+$/
  if (!emailRegex.test(data.email)) {
    return {
      success: false,
      error: 'Please enter a valid email address',
    }
  }

  // Validate role
  const validRoles = ['Founder', 'Investor', 'Accelerator', 'Other'] as const

  if (!validRoles.includes(data.role)) {
    return {
      success: false,
      error: 'Invalid role selected',
    }
  }

  // Check for existing email
  const { data: existing } = await supabase
    .from('waitlist')
    .select('id')
    .eq('email', data.email.toLowerCase())
    .maybeSingle()

  if (existing) {
    return {
      success: false,
      error: 'This email is already on the waitlist',
      duplicate: true,
    }
  }

  // Insert into waitlist
  const { error } = await supabase
    .from('waitlist')
    .insert({
      ...data,
      email: data.email.toLowerCase(),
    })

  if (error) {
    if (process.env.NODE_ENV !== 'production') console.error('Waitlist insert error:', error)

    if (error.code === '23505') {
      return {
        success: false,
        error: 'This email is already on the waitlist',
        duplicate: true,
      }
    }

    return {
      success: false,
      error: 'Something went wrong. Please try again.',
    }
  }

  // Fire analytics (don't let analytics crash the signup)
  try {
    await trackWaitlistSignup(data)
  } catch (err) {
    if (process.env.NODE_ENV !== 'production') console.error('Analytics error:', err)
  }

  return {
    success: true,
  }
}