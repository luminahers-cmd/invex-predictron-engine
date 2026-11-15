import { getWaitlistEntries } from '@/app/actions/admin-waitlist'
import { WaitlistEntry } from '@/lib/supabase/types'

async function WaitlistTable({ entries }: { entries: WaitlistEntry[] }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b border-white/10">
            <th className="text-left py-3 px-4 font-medium text-muted-foreground">Name</th>
            <th className="text-left py-3 px-4 font-medium text-muted-foreground">Email</th>
            <th className="text-left py-3 px-4 font-medium text-muted-foreground">Company</th>
            <th className="text-left py-3 px-4 font-medium text-muted-foreground">Role</th>
            <th className="text-left py-3 px-4 font-medium text-muted-foreground">Created</th>
          </tr>
        </thead>
        <tbody>
          {entries.length === 0 ? (
            <tr>
              <td colSpan={5} className="text-center py-8 text-muted-foreground">
                No waitlist entries yet.
              </td>
            </tr>
          ) : (
            entries.map((entry) => (
              <tr key={entry.id} className="border-b border-white/5 hover:bg-white/5">
                <td className="py-3 px-4">{entry.name || '—'}</td>
                <td className="py-3 px-4 font-mono">{entry.email}</td>
                <td className="py-3 px-4">{entry.company || '—'}</td>
                <td className="py-3 px-4">
                  <span className="px-2 py-0.5 rounded-full bg-primary/20 text-primary text-xs">
                    {entry.role}
                  </span>
                </td>
                <td className="py-3 px-4 text-muted-foreground">
                  {new Date(entry.created_at).toLocaleDateString('en-US', {
                    year: 'numeric',
                    month: 'short',
                    day: 'numeric',
                    hour: '2-digit',
                    minute: '2-digit',
                  })}
                </td>
              </tr>
            ))
          )}
        </tbody>
      </table>
    </div>
  )
}

export default async function AdminWaitlistPage() {
  const result = await getWaitlistEntries()

  if (!result.success) {
    return (
      <div className="flex items-center justify-center min-h-[60vh]">
        <div className="text-center">
          <h1 className="text-2xl font-semibold mb-2">Failed to load waitlist</h1>
          <p className="text-muted-foreground">{result.error}</p>
        </div>
      </div>
    )
  }

  return (
    <div className="max-w-6xl mx-auto py-12 px-4">
      <div className="mb-8 flex items-center justify-between gap-4 flex-wrap">
        <div>
          <h1 className="text-3xl font-semibold tracking-tight mb-2">Waitlist Admin</h1>
          <p className="text-muted-foreground">
            Total signups: <span className="font-mono text-foreground">{result.total}</span>
          </p>
        </div>
        <a
          href="/api/admin/waitlist/export"
          className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-foreground bg-white/5 border border-white/10 rounded-lg hover:bg-white/10 transition-colors shrink-0"
        >
          <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4" />
          </svg>
          Download CSV
        </a>
      </div>

      <div className="glass rounded-2xl border border-white/10 overflow-hidden">
        <WaitlistTable entries={result.data || []} />
      </div>
    </div>
  )
}