# Outbound URL connections

The default URL fetch, robots.txt and every Playwright request use
`PublicHTTPTransport`. Each new TCP connection resolves its host, rejects the
whole answer if any address is non-public, and connects only to a checked
numeric address. HTTP Host and TLS SNI keep the original hostname; connection
pools stay keyed by origin. The default fetch does not follow redirects; a
Playwright render follows them through the same transport, so every hop is
checked when it connects. It follows them one hop at a time and closes each
redirect unread, because HTTPX would read every redirect body in full.
`HTTP_PROXY` and `HTTPS_PROXY` are not used, because a proxy resolves the host
outside that check.

An address is non-public when `ipaddress` does not call it global or calls it
private, loopback, link-local, reserved, multicast or unspecified, which includes
the carrier-grade NAT range `100.64.0.0/10`. IPv6 addresses that carry an IPv4
address are judged by both: an IPv4-mapped address by its IPv4 address, a NAT64
or 6to4 address by the IPv6 address and by the IPv4 address it carries. Teredo
addresses are always refused.

Playwright fulfils every request through that client. Chromium launches behind a
dead proxy with its resolver disabled and non-proxied WebRTC disabled, so a
request that skips the route handler goes nowhere. Service workers are blocked,
the `Worker` and `SharedWorker` constructors are removed, and WebSockets are
closed. Image, media and font requests are aborted. This needs Playwright 1.48+
(`route_web_socket`). The browser is not a sandbox for untrusted JavaScript; use
network isolation as well.

HTTP(S) Git clones use the checked addresses in `http.curloptResolve`, keep TLS
verification and scoped credentials, disable proxies and refuse redirects. Git
2.37+ is required for HTTP(S) operations, so older Git cannot ignore the pin.
GitHub and GitLab URLs are normalized before validation (`www.`, HTTP, and
GitLab's missing `.git` suffix). Renamed or transferred repositories need their
canonical URL; a redirect gives an explicit error. A refresh checks the stored
origin and always fetches from the validated URL.

Clones live under a URL-hash parent and keep the historical repository directory
name (branch suffix included), so code-graph node IDs do not change. A clone made
by an older release at `<clones>/<name>` is moved into the new path on its next
use when its origin is the same URL; anything else at the old path is left alone.
Other datasets of the same tenant that hold that URL still record the old path
and need the repository re-added.

Credential-helper settings (host-scoped included), extra auth headers, CA and
client-certificate settings and `safe.directory` are copied from system and
global Git configuration. Other settings, notably `url.*.insteadOf` and proxy
settings, are not copied because they can replace the validated destination.
This needs libcurl support for `CURLOPT_RESOLVE`. The pin covers the given
origin; it does not replace process or network isolation against Git helpers or
alternate transports. SSH repositories keep their existing behaviour and are
outside this policy; hosted callers must reject them.

`validate_outbound_url()` returns the checked addresses. Calling it and then
letting another client resolve the name again is still unsafe: use the pinned
transport or pass those addresses to the connection.

## Operator settings

`DefaultUrlCrawler` and `DefaultCrawlerConfig` accept `proxy_url`, `ca_bundle`,
`browser_route_concurrency` and `max_browser_response_bytes`. The process
settings are `WEB_SCRAPER_PROXY_URL`, `WEB_SCRAPER_CA_BUNDLE` and
`WEB_SCRAPER_MAX_BROWSER_RESPONSE_BYTES`. Never fill them from a request.

- `proxy_url`: every fetch, Playwright's included, goes through this proxy. The
  proxy resolves and connects, so it **must block internal destinations and
  rebinding itself**. Cognee still refuses URLs it can see are internal and logs
  a warning. Keep it unset on Cloud.
- `ca_bundle`: replaces the default trusted CAs, for example for a proxy that
  re-signs TLS. Certificate and hostname verification stay on.
- `max_browser_response_bytes`: largest decoded body one Playwright request may
  return, 25 MiB by default. A larger response fails that request; partial
  content is never returned. Redirect bodies are not read at all.
- `browser_route_concurrency`: requests one page fetches at once, by default the
  crawler's `concurrency` (5). A request keeps its slot until the browser has the
  body, so a page holds at most this many bodies, each up to the response cap,
  plus the response of a redirected page navigation, kept until the page moves
  to its final URL.
  Raise it for pages with many scripts, ideally together with a lower cap.
  Playwright encodes each body while holding the GIL; a lower cap shortens those
  pauses.

Renders run on a dedicated executor sized by crawler concurrency, so they leave
the default executor free for DNS. Cancelling a render stops it on its own event
loop.
