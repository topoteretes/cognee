import { NextRequest, NextResponse } from "next/server";
import { getDefaultUserPassword } from "@/modules/config/defaultUserPassword";
import { getServerBackendUrl } from "@/modules/config/serverRuntimeConfig";

// Proxies the cognee /v1/schema/provenance HTML view (memory-provenance graph:
// Tenant -> User -> Agent -> Brain -> File -> memory) so it can be embedded in
// an iframe. Mirrors the /api/visualize proxy, including default-user login.
export async function GET(request: NextRequest) {
  const localApiUrl = getServerBackendUrl();
  const headers: Record<string, string> = {};
  const cookie = request.headers.get("cookie");
  if (cookie) headers["cookie"] = cookie;
  const authHeader = request.headers.get("authorization");
  if (authHeader) headers["authorization"] = authHeader;
  const apiKey = request.headers.get("x-api-key");
  if (apiKey) headers["x-api-key"] = apiKey;

  // Server-side default-user login, used only when the browser sent no credentials at all
  // and DEFAULT_USER_PASSWORD is set. There is no built-in password to fall back on.
  const defaultUserPassword = getDefaultUserPassword();
  if (!cookie && !authHeader && !apiKey && defaultUserPassword) {
    try {
      const loginResp = await fetch(`${localApiUrl}/api/v1/auth/login`, {
        method: "POST",
        headers: { "Content-Type": "application/x-www-form-urlencoded" },
        body: new URLSearchParams({
          username: process.env.DEFAULT_USER_EMAIL || "default_user@example.com",
          password: defaultUserPassword,
        }).toString(),
      });
      if (loginResp.ok) {
        const data = await loginResp.json();
        headers["authorization"] = `Bearer ${data.access_token}`;
      }
    } catch {
      // Fall through
    }
  }

  try {
    const response = await fetch(`${localApiUrl}/api/v1/schema/provenance`, { headers });
    if (!response.ok) {
      return NextResponse.json({ error: `Backend returned ${response.status}` }, { status: response.status });
    }
    const html = await response.text();
    return new NextResponse(html, { headers: { "Content-Type": "text/html" } });
  } catch {
    return NextResponse.json({ error: "Failed to reach backend" }, { status: 502 });
  }
}
