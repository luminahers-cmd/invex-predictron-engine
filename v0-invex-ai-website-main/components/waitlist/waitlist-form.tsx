'use client'

import { useState } from 'react'
import { useForm } from 'react-hook-form'
import { zodResolver } from '@hookform/resolvers/zod'
import { z } from 'zod'
import { useActionState } from 'react'
import { Loader2, CheckCircle2, AlertCircle } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { cn } from '@/lib/utils'
import { joinWaitlist } from '@/app/actions/waitlist'
import { WaitlistInsert, WaitlistResult } from '@/lib/supabase/types'

const waitlistSchema = z.object({
  email: z.string().email('Please enter a valid email address'),
  name: z.string().optional(),
  company: z.string().optional(),
  role: z.enum(['Founder', 'Investor', 'Accelerator', 'Other']),
  source_page: z.string().optional(),
  utm_source: z.string().optional(),
  utm_medium: z.string().optional(),
  utm_campaign: z.string().optional(),
  utm_content: z.string().optional(),
  utm_term: z.string().optional(),
})

type WaitlistFormData = z.infer<typeof waitlistSchema>

interface WaitlistFormProps {
  sourcePage?: string
  onSuccess?: () => void
  className?: string
}

export function WaitlistForm({ sourcePage = '/', onSuccess, className }: WaitlistFormProps) {
  const [isSubmitting, setIsSubmitting] = useState(false)
  const [isSuccess, setIsSuccess] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const form = useForm<WaitlistFormData>({
    resolver: zodResolver(waitlistSchema),
    defaultValues: {
      role: 'Founder',
      source_page: sourcePage,
    },
  })

  // Extract UTM parameters from URL
  const getUtmParams = () => {
    if (typeof window === 'undefined') return {}
    const params = new URLSearchParams(window.location.search)
    return {
      utm_source: params.get('utm_source') || undefined,
      utm_medium: params.get('utm_medium') || undefined,
      utm_campaign: params.get('utm_campaign') || undefined,
      utm_content: params.get('utm_content') || undefined,
      utm_term: params.get('utm_term') || undefined,
    }
  }

  const submitAction = async (_prevState: WaitlistResult | undefined, formData: FormData): Promise<WaitlistResult> => {
    setIsSubmitting(true)
    setError(null)

    const utmParams = getUtmParams()
    const submitData: WaitlistInsert = {
      email: formData.get('email') as string,
      name: formData.get('name') as string || undefined,
      company: formData.get('company') as string || undefined,
      role: formData.get('role') as WaitlistInsert['role'],
      source_page: formData.get('source_page') as string || undefined,
      ...utmParams,
    }

    const result = await joinWaitlist(submitData)

    setIsSubmitting(false)

    if (result.success) {
      setIsSuccess(true)
      form.reset({ role: 'Founder', source_page: sourcePage })
      onSuccess?.()
    } else {
      setError(result.error || 'Something went wrong. Please try again.')
    }

    return result
  }

  const [, action, pending] = useActionState(submitAction, undefined)

  if (isSuccess) {
    return (
      <div className={cn('text-center py-8', className)} role="status" aria-live="polite">
        <div className="w-16 h-16 rounded-full bg-emerald-500/20 flex items-center justify-center mx-auto mb-6">
          <CheckCircle2 className="w-8 h-8 text-emerald-400" />
        </div>
        <h2 className="text-2xl font-semibold mb-3">You're on the waitlist.</h2>
        <p className="text-muted-foreground max-w-md mx-auto">
          We'll reach out as early access expands.
        </p>
      </div>
    )
  }

  return (
    <form action={action} className={cn('space-y-4', className)} noValidate>
      <div>
        <Label htmlFor="email" className="sr-only">
          Email address
        </Label>
        <Input
          id="email"
          name="email"
          type="email"
          placeholder="Enter your work email"
          autoComplete="email"
          disabled={isSubmitting || pending}
          aria-invalid={!!error}
          aria-describedby={error ? 'email-error' : undefined}
          {...form.register('email')}
        />
        {form.formState.errors.email && (
          <p id="email-error" className="mt-2 text-sm text-red-400" role="alert">
            {form.formState.errors.email.message}
          </p>
        )}
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
        <div>
          <Label htmlFor="name" className="sr-only">
            Name
          </Label>
          <Input
            id="name"
            name="name"
            type="text"
            placeholder="Full name (optional)"
            autoComplete="name"
            disabled={isSubmitting || pending}
            {...form.register('name')}
          />
        </div>
        <div>
          <Label htmlFor="company" className="sr-only">
            Company
          </Label>
          <Input
            id="company"
            name="company"
            type="text"
            placeholder="Company (optional)"
            autoComplete="organization"
            disabled={isSubmitting || pending}
            {...form.register('company')}
          />
        </div>
      </div>

      <div>
        <Label htmlFor="role" className="block text-sm font-medium text-muted-foreground mb-2">
          Role
        </Label>
        <Select
          onValueChange={(value) => form.setValue('role', value, true)}
          defaultValue={form.getValues('role')}
          disabled={isSubmitting || pending}
        >
          <SelectTrigger id="role" aria-label="Select your role">
            <SelectValue placeholder="Select your role" />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="Founder">Founder</SelectItem>
            <SelectItem value="Investor">Investor</SelectItem>
            <SelectItem value="Accelerator">Accelerator</SelectItem>
            <SelectItem value="Other">Other</SelectItem>
          </SelectContent>
        </Select>
        <input type="hidden" name="role" {...form.register('role')} />
        <input type="hidden" name="source_page" value={sourcePage} />
      </div>

      {error && (
        <div
          id="form-error"
          className="flex items-center gap-2 p-3 rounded-lg bg-red-500/10 border border-red-500/20 text-red-400 text-sm"
          role="alert"
          aria-live="assertive"
        >
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      <Button
        type="submit"
        disabled={isSubmitting || pending || isSuccess}
        className="w-full h-12 text-base bg-primary hover:bg-primary/90 text-primary-foreground"
        aria-busy={isSubmitting || pending}
      >
        {isSubmitting || pending ? (
          <>
            <Loader2 className="w-4 h-4 mr-2 animate-spin" aria-hidden="true" />
            Submitting...
          </>
        ) : (
          'Join Waitlist'
        )}
      </Button>

      <p className="text-center text-xs text-muted-foreground">
        No spam, ever. We'll only contact you about InveX AI.
      </p>
    </form>
  )
}