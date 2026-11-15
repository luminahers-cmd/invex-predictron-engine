-- Waitlist table migration
-- Run this in your Supabase SQL editor

create table if not exists public.waitlist (
  id uuid primary key default gen_random_uuid(),
  email text not null unique,
  name text,
  company text,
  role text not null check (role in ('Founder', 'Investor', 'Accelerator', 'Other')),
  created_at timestamptz not null default now(),
  source_page text,
  utm_source text,
  utm_medium text,
  utm_campaign text,
  utm_content text,
  utm_term text
);

-- Enable Row Level Security
alter table public.waitlist enable row level security;

-- GRANT: Allow anon and authenticated roles to insert
grant insert on public.waitlist to anon, authenticated;

-- GRANT: Allow service_role to select (for admin dashboard)
grant select on public.waitlist to service_role;

-- Policy: Allow inserts from authenticated and anonymous users (for waitlist signups)
create policy "Allow waitlist signups" on public.waitlist
  for insert
  with check (true);

-- Policy: Only allow service role to read (for admin dashboard)
create policy "Service role can read waitlist" on public.waitlist
  for select
  using (auth.role() = 'service_role');

-- Index for faster lookups
create index if not exists waitlist_email_idx on public.waitlist (email);
create index if not exists waitlist_created_at_idx on public.waitlist (created_at desc);