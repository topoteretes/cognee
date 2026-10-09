/**
 * Host-header allowlist for the UI's server routes.
 *
 * A loopback bind does not stop DNS rebinding: a page the user visits can make
 * the browser send requests to 127.0.0.1 with an attacker-chosen Host header.
 * This mirrors the API's ALLOWED_HOSTS (cognee/api/trusted_hosts.py), same
 * variable and same defaults, so one setting covers both.
 *
 * No "server-only" import: the Next.js middleware and the tests both load it.
 */

export const ALLOWED_HOSTS_ENV = "ALLOWED_HOSTS";

// Loopback names plus `cognee`, the API service name inside the Compose stacks.
export const DEFAULT_ALLOWED_HOSTS = ["localhost", "127.0.0.1", "[::1]", "cognee"];

/** Unset or blank gives the defaults; `*` allows every host; `*.example.com` any subdomain. */
export function parseAllowedHosts(raw: string | undefined | null): string[] {
  if (!raw || !raw.trim()) {
    return [...DEFAULT_ALLOWED_HOSTS];
  }
  return raw
    .split(",")
    .map((item) => item.trim().toLowerCase())
    .filter(Boolean);
}

/** `localhost:3000` -> `localhost`; `[::1]:3000` -> `[::1]`. */
export function hostWithoutPort(hostHeader: string): string {
  const host = hostHeader.trim().toLowerCase();
  if (host.startsWith("[")) {
    const end = host.indexOf("]");
    return end === -1 ? host : host.slice(0, end + 1);
  }
  return host.split(":", 1)[0];
}

export function isHostAllowed(hostHeader: string | null | undefined, allowedHosts: string[]): boolean {
  const host = hostWithoutPort(hostHeader ?? "");
  if (!host) {
    return false;
  }
  return allowedHosts.some(
    (pattern) =>
      pattern === "*" ||
      host === pattern ||
      (pattern.startsWith("*.") && host.endsWith(pattern.slice(1))),
  );
}
