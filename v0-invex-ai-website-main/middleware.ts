import { NextRequest, NextResponse } from 'next/server'

export function middleware(req: NextRequest) {
  const username = process.env.ADMIN_USERNAME
  const password = process.env.ADMIN_PASSWORD

  const auth = req.headers.get('authorization')

  if (auth) {
    const [, encoded] = auth.split(' ')
    const [user, pass] = Buffer.from(encoded, 'base64')
      .toString()
      .split(':')

    if (user === username && pass === password) {
      return NextResponse.next()
    }
  }

  return new NextResponse('Authentication required', {
    status: 401,
    headers: {
      'WWW-Authenticate': 'Basic realm="InveX Admin"',
    },
  })
}

export const config = {
  matcher: ['/admin/:path*'],
}