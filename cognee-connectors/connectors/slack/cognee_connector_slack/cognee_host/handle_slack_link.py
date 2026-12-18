"""``@cognee link``: where the asking Slack member signs in with Slack.

Copied from cognee.modules.integrations.slack.handle_slack_link (cognee dev, 2026-11-12).

One Slack OAuth install serves an entire workspace, but each member's questions and
remembered items need to know *which* cognee account they belong to. A member links
their own: logged in to cognee, they open the link the app sends, which starts Sign in with Slack
(``member_link.SlackMemberIntegration``, the generic integrations routes of the
``slack_member`` provider). Slack proves which member signed in and the browser that
started it proves which cognee user, so nothing typed into Slack or forwarded to someone
else can bind the two. The former flow minted a code here that whoever opened it
confirmed for their own account, which let a member reach another user's memory (G42).
The reply's text is the app's (``app.mention.link_message``); the page is this server's.

The link reuses the generic ``integration_credentials`` table: a member-link is stored
under ``provider="slack_member"`` (distinct from ``"slack"``, the workspace-level bot
credential, so the two never collide on the ``UNIQUE(provider, provider_account_id)``
index) with ``provider_account_id="{team_id}:{slack_user_id}"`` and an empty token
payload: there is no secret to keep, only an identity pointer.
"""

from cognee_connector_slack.settings import require

# Distinct from PROVIDER ("slack") on purpose — see module docstring.
MEMBER_LINK_PROVIDER = "slack_member"


def member_link_account_id(team_id: str, slack_user_id: str) -> str:
    """The synthetic ``provider_account_id`` a member-link is stored/looked up under."""
    return f"{team_id}:{slack_user_id}"


def member_link_url() -> str:
    """Where the member signs in with Slack: the server's start route of the member
    provider, beside the callback Slack redirects to (``SLACK_MEMBER_REDIRECT_URI``), so
    no frontend page is needed."""
    callback = require("member_redirect_uri").rstrip("/")
    return callback.removesuffix("/callback") + "/start"
