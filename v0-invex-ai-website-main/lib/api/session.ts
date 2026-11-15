import { createClient } from "@/lib/supabase/client";

/**
 * Returns the current Supabase access token, or null when there is no session.
 * Used by the API client to attach `Authorization: Bearer <token>` headers.
 */
export async function getAccessToken(): Promise<string | null> {
  try {
    const supabase = createClient();
    const { data } = await supabase.auth.getSession();
    return data.session?.access_token ?? null;
  } catch {
    return null;
  }
}