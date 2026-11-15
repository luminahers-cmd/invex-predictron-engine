import { createAdminClient } from '@/lib/supabase/admin'
import { NextResponse } from 'next/server'

export async function GET() {
  try {
    const supabase = createAdminClient()

    const { data, error } = await supabase
      .from('waitlist')
      .select('name, email, company, role, created_at')
      .order('created_at', { ascending: false })

    if (error) {
      if (process.env.NODE_ENV !== 'production') console.error('SUPABASE ERROR:', error)
      return NextResponse.json({ error: 'Failed to fetch waitlist entries' }, { status: 500 })
    }

    const entries = data || []
    const headers = ['Name', 'Email', 'Company', 'Role', 'Created At']
    const rows = entries.map((entry) => [
      entry.name || '',
      entry.email,
      entry.company || '',
      entry.role,
      new Date(entry.created_at).toISOString(),
    ])

    const csvContent = [
      headers.join(','),
      ...rows.map((row) => row.map((cell) => `"${String(cell).replace(/"/g, '""')}"`).join(',')),
    ].join('\n')

    return new NextResponse(csvContent, {
      headers: {
        'Content-Type': 'text/csv; charset=utf-8',
        'Content-Disposition': `attachment; filename="waitlist-export-${new Date().toISOString().split('T')[0]}.csv"`,
      },
    })
  } catch (exception) {
    console.error('EXPORT EXCEPTION:', exception)
    return NextResponse.json({ error: 'Failed to export waitlist as CSV' }, { status: 500 })
  }
}