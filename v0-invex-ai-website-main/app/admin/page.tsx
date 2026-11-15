import { createClient } from '@/lib/supabase/server'

export default async function AdminPage() {
  const supabase = await createClient()

  const { data: waitlist, error } = await supabase
    .from('waitlist')
    .select('*')
    .order('created_at', { ascending: false })

  console.log('WAITLIST:', waitlist)
  console.log('ERROR:', error)

  return (
    <main className="min-h-screen bg-black text-white p-8">
      <h1 className="text-5xl font-bold mb-8">
        InveX Admin Dashboard
      </h1>

      <p className="text-2xl mb-8">
        Total Waitlist Signups: <strong>{waitlist?.length ?? 0}</strong>
      </p>

      <div className="space-y-4">
        {waitlist?.map((user) => (
          <div
            key={user.id}
            className="border border-gray-700 rounded-lg p-4"
          >
            <p><strong>Name:</strong> {user.name}</p>
            <p><strong>Email:</strong> {user.email}</p>
            <p><strong>Role:</strong> {user.role}</p>
            <p><strong>Company:</strong> {user.company || '—'}</p>
            <p>
              <strong>Joined:</strong>{' '}
              {new Date(user.created_at).toLocaleString()}
            </p>
          </div>
        ))}
      </div>
    </main>
  )
}