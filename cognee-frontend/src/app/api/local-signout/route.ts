import { NextResponse } from "next/server";

import { getServerBackendUrl } from "@/modules/config/serverRuntimeConfig";

// Relative, so the browser resolves it against the address it used. Building an
// absolute URL from request.url would send the user to the server's bind
// address (0.0.0.0) instead of the loopback address they typed.
const LOCAL_LOGIN_PATH = "/local-login";

// The cookie the API sets today, plus the name earlier UI builds cleared. The
// backend's own Set-Cookie is forwarded too, so a renamed AUTH_TOKEN_COOKIE_NAME
// still gets deleted.
const FALLBACK_COOKIE_NAMES = ["auth_token", "fastapiusersauth"];

function splitSetCookieHeader(raw: string): string[] {
  // Header values are only comma-joined when Headers.getSetCookie is missing
  // (older runtimes and jest-fetch-mock). A comma inside Expires is not a
  // separator unless what follows looks like `name=`.
  const cookies: string[] = [];
  let pos = 0;
  let start = 0;
  let separatorFound = false;

  const skipWhitespace = () => {
    while (pos < raw.length && /\s/.test(raw.charAt(pos))) pos += 1;
    return pos < raw.length;
  };

  while (pos < raw.length) {
    start = pos;
    separatorFound = false;
    while (skipWhitespace()) {
      if (raw.charAt(pos) === ",") {
        const lastComma = pos;
        pos += 1;
        skipWhitespace();
        const nextStart = pos;
        while (pos < raw.length && !/[=;,]/.test(raw.charAt(pos))) pos += 1;
        if (pos < raw.length && raw.charAt(pos) === "=") {
          separatorFound = true;
          pos = nextStart;
          cookies.push(raw.substring(start, lastComma));
          start = pos;
        } else {
          pos = lastComma + 1;
        }
      } else {
        pos += 1;
      }
    }
    if (!separatorFound || pos >= raw.length) {
      cookies.push(raw.substring(start));
    }
  }

  return cookies;
}

function readSetCookies(headers: Headers): string[] {
  const withGetSetCookie = headers as Headers & { getSetCookie?: () => string[] };
  if (typeof withGetSetCookie.getSetCookie === "function") {
    return withGetSetCookie.getSetCookie();
  }
  const raw = headers.get("set-cookie");
  return raw ? splitSetCookieHeader(raw) : [];
}

export async function GET(request: Request) {
  // Relative Location: cannot be an open redirect and does not depend on Host.
  const response = new NextResponse(null, {
    status: 307,
    headers: { location: LOCAL_LOGIN_PATH },
  });

  let forwardedCookies: string[] = [];

  try {
    const backendResponse = await fetch(`${getServerBackendUrl()}/api/v1/auth/logout`, {
      method: "POST",
      headers: {
        cookie: request.headers.get("cookie") || "",
      },
      cache: "no-store",
    });

    // Keep the deletion header for whatever cookie name the API actually set.
    forwardedCookies = readSetCookies(backendResponse.headers);
  } catch {
    // Backend might be down — still clear the known names and redirect.
  }

  // Covers the backend being down or answering 401, and the old cookie name.
  // Set these before appending the backend's headers: ResponseCookies rewrites
  // the set-cookie header from its own map, which would drop appended entries.
  for (const name of FALLBACK_COOKIE_NAMES) {
    response.cookies.set(name, "", {
      maxAge: 0,
      path: "/",
    });
  }

  for (const cookie of forwardedCookies) {
    response.headers.append("set-cookie", cookie);
  }

  return response;
}
