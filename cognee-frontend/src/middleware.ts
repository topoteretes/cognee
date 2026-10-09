import { NextResponse, type NextRequest } from "next/server";
import {
  ALLOWED_HOSTS_ENV,
  isHostAllowed,
  parseAllowedHosts,
} from "@/modules/config/hostAllowlist";

// Local mode — no Auth0 middleware. Requests whose Host header is outside
// ALLOWED_HOSTS are refused (DNS rebinding); everything else passes through.
// The variable is read per request, so one published image serves any host list.
export function middleware(request: NextRequest) {
  const allowedHosts = parseAllowedHosts(process.env[ALLOWED_HOSTS_ENV]);
  if (!isHostAllowed(request.headers.get("host"), allowedHosts)) {
    return new NextResponse("Invalid host header", { status: 400 });
  }
  return NextResponse.next();
}

export const config = {
  matcher: [
    "/((?!_next/static|_next/image|favicon.ico|sitemap.xml|robots.txt).*)",
  ],
};
