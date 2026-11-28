"""Authentication for the sse / streamable http transports in API mode.

In API mode the cognee API owns the users, so the caller presents a credential
of that API (an API key or an access token) as ``Authorization: Bearer`` and
the API decides whether it is valid and whose it is. Every tool call is then
made to the API with the caller's credential, never with the server's own
``--api-token``. The server starts only against an API that requires
authentication (``CogneeClient.require_api_authentication``).
"""

import hmac

from fastmcp.server.auth import AccessToken, TokenVerifier


class ApiCredentialVerifier(TokenVerifier):
    """Accept a bearer token the cognee API accepts."""

    def __init__(self, cognee_client):
        super().__init__()
        self._cognee_client = cognee_client

    async def verify_token(self, token: str) -> AccessToken | None:
        email = await self._cognee_client.get_credential_owner(token)
        if email is None:
            return None
        # The subject is what tells two callers apart: the transport binds an
        # MCP session to it, and per-caller state is kept under it.
        return AccessToken(token=token, client_id="cognee-api", scopes=[], subject=email)


class CloudKeyVerifier(TokenVerifier):
    """Accept the Cognee Cloud API key this server itself is connected with.

    Connected to Cognee Cloud (``--serve-url``), every call runs under the
    server's one cloud key, so a caller may use the server only by presenting
    that key.
    """

    def __init__(self, cloud_api_key: str):
        super().__init__()
        self._cloud_api_key = cloud_api_key.encode()

    async def verify_token(self, token: str) -> AccessToken | None:
        if not hmac.compare_digest(token.encode(), self._cloud_api_key):
            return None
        return AccessToken(token=token, client_id="cognee-cloud", scopes=[])
