"""The look of the sign-in pages the MCP server serves in direct mode.

The pages are sent with ``default-src 'none'; style-src 'unsafe-inline'``, so
everything they show is inline: the stylesheet below and the cognee wordmark as
an SVG. They follow the cognee UI's own sign-in page: black with a faint grid,
one glass card and the lavender button.
"""

import html

from mcp.server.auth.provider import construct_redirect_uri
from starlette.responses import HTMLResponse

# The cognee wordmark from cognee-frontend (src/ui/app/logo/TextLogo.tsx).
LOGO_SVG = '<svg class="logo" role="img" aria-label="cognee" viewBox="0 0 158 44" fill="none" xmlns="http://www.w3.org/2000/svg"> <path fill-rule="evenodd" clip-rule="evenodd" d="M11.7496 4.92654C7.83308 4.92654 4.8585 7.94279 4.8585 11.3612V14.9304C4.8585 18.3488 7.83308 21.3651 11.7496 21.3651C13.6831 21.3651 15.0217 20.8121 16.9551 19.3543C18.0458 18.5499 19.5331 18.8013 20.3263 19.9072C21.1195 21.0132 20.8717 22.5213 19.781 23.3257C17.3518 25.0851 15.0217 26.2414 11.7 26.2414C5.35425 26.2414 0 21.2646 0 14.9304V11.3612C0 4.97681 5.35425 0.0502739 11.7 0.0502739C15.0217 0.0502739 17.3518 1.2065 19.781 2.96598C20.8717 3.77032 21.1195 5.27843 20.3263 6.38439C19.5331 7.49035 18.0458 7.69144 16.9551 6.93737C15.0217 5.52979 13.6831 4.92654 11.7496 4.92654ZM35.5463 4.92654C31.7289 4.92654 28.6552 8.04333 28.6552 11.8639V14.478C28.6552 18.2986 31.7289 21.4154 35.5463 21.4154C39.3141 21.4154 42.3878 18.2986 42.3878 14.478V11.8639C42.3878 8.04333 39.3141 4.92654 35.5463 4.92654ZM23.7967 11.8639C23.7967 5.32871 29.0518 0 35.5463 0C42.0408 0 47.2463 5.32871 47.2463 11.8639V14.478C47.2463 21.0132 42.0408 26.3419 35.5463 26.3419C29.0518 26.3419 23.7967 21.0635 23.7967 14.478V11.8639ZM63.3091 5.07736C59.4917 5.07736 56.418 8.19415 56.418 12.0147C56.418 15.8353 59.4917 18.9521 63.3091 18.9521C67.1265 18.9521 70.1506 15.8856 70.1506 12.0147C70.1506 8.14388 67.0769 5.07736 63.3091 5.07736ZM51.5595 11.9645C51.5595 5.42925 56.8146 0.150814 63.3091 0.150814C66.0854 0.150814 68.5642 1.10596 70.5968 2.71463L72.4311 0.904876C73.3731 -0.0502693 74.9099 -0.0502693 75.8519 0.904876C76.7938 1.86002 76.7938 3.41841 75.8519 4.37356L73.7201 6.53521C74.5629 8.19414 75.0587 10.0542 75.0587 12.0147C75.0587 18.4997 69.8532 23.8284 63.3587 23.8284C63.3091 23.8284 63.2099 23.8284 63.1603 23.8284H58.0044C57.1616 23.8284 56.4675 24.5322 56.4675 25.3868C56.4675 26.2414 57.1616 26.9452 58.0044 26.9452H64.6476H66.7794C68.5146 26.9452 70.3489 27.4479 71.7866 28.6041C73.2739 29.8106 74.2159 31.5701 74.4142 33.7317C74.7116 37.6026 72.0345 40.2166 69.8532 41.0713L63.8048 43.7859C62.5654 44.3389 61.1277 43.7859 60.6319 42.5291C60.0866 41.2723 60.6319 39.8648 61.8714 39.3118L68.0188 36.5972C68.0684 36.5972 68.118 36.5469 68.1675 36.5469C68.4154 36.4463 68.8616 36.1447 69.2087 35.6923C69.5061 35.2398 69.7044 34.7371 69.6548 34.1339C69.6053 33.229 69.2582 32.7263 68.8616 32.4247C68.4154 32.0728 67.7214 31.8214 66.8786 31.8214H58.2027C58.1531 31.8214 58.1531 31.8214 58.1035 31.8214H58.054C54.534 31.8214 51.6586 28.956 51.6586 25.3868C51.6586 23.0743 52.8485 21.0635 54.6828 19.9072C52.6997 17.7959 51.5595 15.031 51.5595 11.9645ZM90.8736 5.07736C87.0562 5.07736 83.9824 8.19415 83.9824 12.0147V23.9289C83.9824 25.2862 82.8917 26.3922 81.5532 26.3922C80.2146 26.3922 79.1239 25.2862 79.1239 23.9289V11.9645C79.1239 5.42925 84.379 0.150814 90.824 0.150814C97.2689 0.150814 102.524 5.42925 102.524 11.9645V23.8786C102.524 25.2359 101.433 26.3419 100.095 26.3419C98.7562 26.3419 97.6655 25.2359 97.6655 23.8786V11.9645C97.7647 8.14387 94.6414 5.07736 90.8736 5.07736ZM119.43 5.07736C115.513 5.07736 112.39 8.24441 112.39 12.065V14.5785C112.39 18.4494 115.513 21.5662 119.43 21.5662C120.768 21.5662 122.057 21.164 123.098 20.5105C124.238 19.8067 125.726 20.1586 126.42 21.3148C127.114 22.4711 126.767 23.9792 125.627 24.683C123.842 25.7889 121.71 26.4425 119.43 26.4425C112.885 26.4425 107.581 21.1137 107.581 14.5785V12.065C107.581 5.47952 112.935 0.201088 119.43 0.201088C125.032 0.201088 129.692 4.07194 130.931 9.3001L131.427 11.3612L121.115 15.584C119.876 16.0867 118.488 15.4834 117.942 14.2266C117.447 12.9699 118.041 11.5623 119.281 11.0596L125.478 8.54604C124.238 6.43466 122.008 5.07736 119.43 5.07736ZM146.003 5.07736C142.086 5.07736 138.963 8.24441 138.963 12.065V14.5785C138.963 18.4494 142.086 21.5662 146.003 21.5662C147.341 21.5662 148.63 21.164 149.671 20.5105C150.217 20.1586 150.663 19.8067 151.109 19.304C152.001 18.2986 153.538 18.2483 154.53 19.2034C155.521 20.1083 155.571 21.6667 154.629 22.6721C153.935 23.4262 153.092 24.13 152.2 24.683C150.415 25.7889 148.283 26.4425 146.003 26.4425C139.458 26.4425 134.154 21.1137 134.154 14.5785V12.065C134.154 5.47952 139.508 0.201088 146.003 0.201088C151.605 0.201088 156.265 4.07194 157.504 9.3001L158 11.3612L147.688 15.584C146.449 16.0867 145.061 15.4834 144.515 14.2266C144.019 12.9699 144.614 11.5623 145.854 11.0596L152.051 8.54604C150.762 6.43466 148.58 5.07736 146.003 5.07736Z" fill="currentColor" /> </svg>'

_STYLE = """
*{box-sizing:border-box}
html{color-scheme:dark}
body{margin:0;min-height:100vh;display:grid;place-items:center;padding:24px 16px;
background:#000 linear-gradient(rgba(244,244,244,.08) 1px,transparent 1px) 0 0/33px 33px,
linear-gradient(90deg,rgba(244,244,244,.08) 1px,transparent 1px) 0 0/33px 33px;
color:#edecea;font:16px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{width:100%;max-width:26rem;background:rgba(0,0,0,.6);border:1px solid rgba(255,255,255,.12);
border-radius:16px;padding:36px 32px;box-shadow:0 24px 80px rgba(0,0,0,.55)}
.logo{display:block;width:112px;height:auto;margin:0 auto 28px;color:#edecea}
h1{margin:0 0 8px;font-size:30px;font-weight:300;letter-spacing:-.03em;text-align:center;line-height:1.15}
.lede{margin:0 0 24px;text-align:center;color:rgba(237,236,234,.75);font-size:15px;font-weight:300}
.client{border:1px solid rgba(188,155,255,.35);background:rgba(188,155,255,.08);border-radius:12px;
padding:14px 16px;margin:0 0 22px;font-size:14px}
.client p{margin:0;overflow-wrap:anywhere}
.client p+p{margin-top:6px;color:rgba(237,236,234,.7)}
.client strong{color:#fff;font-weight:600}
.client .to{color:#bc9bff}
main:has(.upgrade){max-width:33rem;padding-block:24px}
main:has(.upgrade) .logo{margin-bottom:18px}
.upgrade{margin:0 0 18px;padding:12px 16px;border-radius:12px;background:rgba(255,201,114,.08);
border:1px solid rgba(255,201,114,.28);font-size:14px;color:#ded7cf;overflow-wrap:anywhere}
.upgrade summary{list-style:none;cursor:pointer}
.upgrade summary::-webkit-details-marker{display:none}
.upgrade strong{display:block;margin-bottom:4px;color:#ffdaa1;font-weight:600;text-wrap:balance}
.upgrade strong:before{content:"";float:right;width:7px;height:7px;margin:4px 2px 0 12px;
border:solid currentColor;border-width:0 2px 2px 0;transform:rotate(45deg)}
.upgrade[open] strong:before{transform:rotate(225deg);margin-top:8px}
.upgrade u{text-underline-offset:3px;color:#ffdaa1}
.upgrade ol{margin:12px 0 0;padding-left:20px}
.upgrade li+li{margin-top:8px}
.upgrade code{display:block;margin-top:6px;color:white;font-size:12px;user-select:all}
.notice,.error{margin:0 0 18px;padding:12px 16px;border-radius:12px;font-size:14px}
.notice{color:#bbf7d0;background:rgba(34,197,94,.1)}
.error{color:#fca5a5;background:rgba(239,68,68,.1);border:1px solid rgba(239,68,68,.35)}
label{display:block;margin:0 0 14px;font-size:15px;font-weight:300}
input{display:block;width:100%;height:44px;margin-top:8px;padding:0 14px;font:inherit;font-size:16px;
color:#edecea;background:rgba(255,255,255,.06);border:1px solid rgba(255,255,255,.15);border-radius:12px;outline:none}
input:focus{border-color:#bc9bff;box-shadow:0 0 0 3px rgba(188,155,255,.25)}
button{width:100%;height:48px;margin-top:10px;border:0;border-radius:999px;background:#bc9bff;color:#1e1e1c;
font:inherit;font-size:15px;font-weight:600;cursor:pointer}
button:hover{background:#a87cff}
a{color:#cbafff;white-space:nowrap;text-underline-offset:3px;font-weight:500}
a:hover{color:#fff}
.alternative{text-align:center;margin:16px 0 0;font-size:14px}
button:focus-visible,a:focus-visible,summary:focus-visible{outline:2px solid #fff;outline-offset:3px}
.note{margin:18px 0 0;font-size:13px;color:rgba(237,236,234,.55);text-align:center}
.message{text-align:center;color:rgba(237,236,234,.85);margin:0}
@media(max-width:480px),(max-height:720px){
main{padding:24px 20px}.logo{margin-bottom:18px;width:96px}h1{font-size:26px}
.lede,.client{margin-bottom:16px}}
"""


_UPGRADE_NOTICE = """
<details class="upgrade">
<summary><strong>Upgrading from an earlier version of Cognee?</strong>
Your existing memory is associated with the default account. Before creating a new account,
follow the <u>migration instructions</u> to retain access to your memory.</summary>
<ol>
<li>Stop the MCP server. If someone else manages it, ask them to handle the migration.</li>
<li>From cognee-mcp, run this command with the server’s .env file and data directory.
<code>uv run python migrations/migrate_default_user_data.py</code></li>
<li>Check the datasets and enter an unused email address. Type your new password twice.</li>
<li>Restart the server and reconnect from your MCP client to sign in.</li>
</ol>
</details>
"""


def render(body: str, *, title: str = "Sign in to Cognee", status_code: int = 200) -> HTMLResponse:
    """A sign-in page around ``body``, which the caller has already escaped."""
    return HTMLResponse(
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{html.escape(title)}</title><style>{_STYLE}</style></head>"
        f"<body><main>{LOGO_SVG}{body}</main></body></html>",
        status_code=status_code,
        headers={
            "Cache-Control": "no-store",
            # The page must not be framed: a framed login can be clicked blind.
            "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; "
            "frame-ancestors 'none'",
            "X-Frame-Options": "DENY",
            # Not "no-referrer": under it a browser posts the login form with
            # "Origin: null", which the Host/Origin guard refuses. "same-origin"
            # still keeps the login link from other sites.
            "Referrer-Policy": "same-origin",
        },
    )


def render_form(
    login_id: str,
    *,
    client_name: str,
    redirect_host: str,
    action: str,
    methods: set[str],
    method: str,
    has_unclaimed_memory: bool,
    message: str | None = None,
    status_code: int = 200,
) -> HTMLResponse:
    """Preserve the OAuth request when switching forms. Only its ID goes in a link."""

    def link(mode: str, label: str) -> str:
        url = construct_redirect_uri(action, login=login_id, method=mode)
        return f"<a href='{html.escape(url)}'>{label}</a>"

    feedback = ""
    if message:
        style, role = ("error", "alert") if status_code >= 400 else ("notice", "status")
        feedback = f"<p class='{style}' role='{role}'>{html.escape(message)}</p>"

    alternative = ""
    if method == "api_key":
        title = "Connect with an API key"
        intro = "Find your key in Cognee under API Keys, or ask your administrator for one."
        fields = (
            "<label>Cognee API key<input type='password' name='api_key' "
            "autocomplete='off' autocapitalize='none' spellcheck='false' required autofocus></label>"
        )
        button = "Connect"
        if "login" in methods:
            alternative = link("login", "Sign in with email")
        elif "register" in methods:
            alternative = link("register", "Create an account")
    else:
        registering = method == "register"
        if registering:
            title = "Create an account"
            if "login" in methods:
                intro = "Already have an account? " + link("login", "Sign in")
                button = "Create account and connect"
            else:
                intro = "You’ll also need an API key to connect to this server."
                button = "Create account"
                alternative = link("api_key", "Use an API key")
        else:
            title = "Sign in to Cognee"
            intro = (
                "New to this server? " + link("register", "Create an account")
                if "register" in methods
                else "Use your existing account or ask your administrator for access."
            )
            button = "Sign in"
            alternative = link("api_key", "Use an API key")
        autocomplete = "new-password" if registering else "current-password"
        fields = (
            "<label>Email<input type='email' name='email' autocomplete='username' required autofocus>"
            "</label>"
            "<label>Password<input type='password' name='password' "
            f"autocomplete='{autocomplete}' required></label>"
        )

    if alternative:
        alternative = f"<p class='alternative'>{alternative}</p>"
    return render(
        f"<h1>{title}</h1>"
        f"<p class='lede'>{intro}</p>"
        f"{_UPGRADE_NOTICE if has_unclaimed_memory and method != 'api_key' else ''}"
        "<div class='client'>"
        f"<p><strong>{html.escape(client_name)}</strong> is asking for access to your Cognee memory.</p>"
        f"<p>After you connect, you’ll return to <span class='to'>{html.escape(redirect_host)}</span>.</p>"
        "</div>"
        f"{feedback}"
        f"<form method='post' action='{html.escape(action)}'>"
        f"<input type='hidden' name='login' value='{html.escape(login_id)}'>"
        f"<input type='hidden' name='method' value='{method}'>"
        f"{fields}<button type='submit'>{button}</button></form>"
        f"{alternative}"
        "<p class='note'>Only continue if you started this from your own MCP client.</p>",
        title=title,
        status_code=status_code,
    )
