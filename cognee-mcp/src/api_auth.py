"""Authentication for the sse / streamable http transports in API mode.

In API mode the cognee API owns the users, so the caller presents a credential
of that API (an API key or an access token) as ``Authorization: Bearer`` and
the API decides whether it is valid and whose it is. Every tool call is then
made to the API with the caller's credential, never with the server's own
``--api-token``. The API is asked through a route that refuses a worthless
credential even when its own authentication is off
(``CogneeClient.get_credential_owner``).
"""

import hmac

from fastmcp.server.auth import AccessToken, TokenVerifier

try:
    from .caller import CLOUD_CALLER
except ImportError:
    from caller import CLOUD_CALLER


class ApiCredentialVerifier(TokenVerifier):
    """Accept a bearer token the cognee API accepts."""

    def __init__(self, cognee_client):
        super().__init__()
        self._cognee_client = cognee_client

    async def verify_token(self, token: str) -> AccessToken | None:
        user_id = await self._cognee_client.get_credential_owner(token)
        if user_id is None:
            return None
        # The subject is what tells two callers apart: the transport binds an
        # MCP session to it, and per-caller state is kept under it.
        return AccessToken(token=token, client_id="cognee-api", scopes=[], subject=user_id)


class CloudKeyVerifier(TokenVerifier):
    """Accept the Cognee Cloud API key this server itself is connected with.

    Connected to Cognee Cloud (``--serve-url``), every call runs under the
    server's one cloud key, so a caller may use the server only by presenting
    that key. One server serves one cloud account: its callers are one caller,
    named by a fixed label so that the key itself is never used as a name.
    """

    def __init__(self, cloud_api_key: str):
        super().__init__()
        self._cloud_api_key = cloud_api_key.encode()

    async def verify_token(self, token: str) -> AccessToken | None:
        if not hmac.compare_digest(token.encode(), self._cloud_api_key):
            return None
        return AccessToken(token=token, client_id=CLOUD_CALLER, scopes=[], subject=CLOUD_CALLER)
