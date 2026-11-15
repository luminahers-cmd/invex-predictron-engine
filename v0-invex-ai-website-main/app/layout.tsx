import type { Metadata, Viewport } from 'next'
import { Inter, Geist_Mono } from 'next/font/google'
import { Analytics } from '@vercel/analytics/next'
import { BackendHealthCheck } from '@/components/backend-health-check'
import { QueryProvider } from '@/components/query-provider'
import './globals.css'

const inter = Inter({ 
  subsets: ["latin"],
  variable: '--font-inter'
});
const geistMono = Geist_Mono({ 
  subsets: ["latin"],
  variable: '--font-geist-mono'
});

export const metadata: Metadata = {
  title: 'InveX AI | Predictive Intelligence for Modern Businesses',
  description: 'InveX AI helps organizations predict financial risks, operational inefficiencies, and future business outcomes using AI-powered intelligence systems.',
  keywords: ['AI', 'predictive analytics', 'business intelligence', 'financial forecasting', 'enterprise AI'],
}

export const viewport: Viewport = {
  themeColor: '#0a0a0a',
  width: 'device-width',
  initialScale: 1,
}

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode
}>) {
  return (
    <html lang="en" className="dark bg-background">
      <body className={`${inter.variable} ${geistMono.variable} font-sans antialiased`}>
        <QueryProvider>
          {children}
          <BackendHealthCheck />
        </QueryProvider>
        {process.env.NODE_ENV === 'production' && <Analytics />}
      </body>
    </html>
  )
}
