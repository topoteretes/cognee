"""Settings for LLM call capture (env prefix ``LLM_CALL_CAPTURE_``).

    LLM_CALL_CAPTURE_ENABLED=false          # opt in: record every LLM call cognee makes
    LLM_CALL_CAPTURE_INCLUDE_CONTENT=false  # off: prompts and outputs are left out of the record
    LLM_CALL_CAPTURE_SCRUB_CONTENT=true      # file sink only; proxy always scrubs included content
    LLM_CALL_CAPTURE_DIRECTORY=             # default <DATA_ROOT_DIRECTORY>/llm_calls
    LLM_CALL_CAPTURE_SINK=file              # file or proxy
    LLM_CALL_CAPTURE_PROXY_URL=             # required full /capture URL in proxy mode; https unless local
    LLM_CALL_CAPTURE_TENANT_ID=             # required in proxy mode: UUID of the customer this server belongs to

Capture is off by default. With content off (the default) a record keeps the
call's metadata (model, response type, stage, run, tokens, timing, lengths and
a hash of the system prompt) and none of its text.
"""

import ipaddress
import os
from functools import lru_cache
from uuid import UUID

from pydantic import HttpUrl, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict


class CaptureConfigError(ValueError):
    """A configuration error whose message names the setting and is safe to log."""


class LLMCallCaptureConfig(BaseSettings):
    """Whether LLM calls are captured, with or without their text, and where to."""

    enabled: bool = False
    include_content: bool = False
    scrub_content: bool = True
    directory: str = ""
    sink: str = "file"
    proxy_url: str = ""
    tenant_id: str = ""

    model_config = SettingsConfigDict(env_prefix="LLM_CALL_CAPTURE_", extra="ignore")


@lru_cache
def get_llm_call_capture_config() -> LLMCallCaptureConfig:
    """Validate the enabled sink. File capture needs an absolute local directory,
    including when the data root uses s3:// or az://. Proxy capture needs a URL and
    the tenant ID that every record is sent under.
    """
    try:
        config = LLMCallCaptureConfig()
    except ValidationError as error:
        settings = ", ".join(
            f"LLM_CALL_CAPTURE_{str(detail['loc'][0]).upper()}" for detail in error.errors()
        )
        raise CaptureConfigError(f"Invalid value for {settings}") from None
    if not config.enabled:
        return config

    if config.sink not in ("file", "proxy"):
        raise CaptureConfigError('LLM_CALL_CAPTURE_SINK must be "file" or "proxy"')

    if config.sink == "proxy":
        try:
            url = HttpUrl(config.proxy_url)
        except ValueError:
            raise CaptureConfigError(
                "LLM_CALL_CAPTURE_PROXY_URL must be an HTTP(S) /capture URL"
            ) from None
        if url.username or url.password or url.path != "/capture" or url.query or url.fragment:
            raise CaptureConfigError("LLM_CALL_CAPTURE_PROXY_URL must be an HTTP(S) /capture URL")
        if url.scheme != "https" and not _is_local_host(url.host):
            raise CaptureConfigError(
                "LLM_CALL_CAPTURE_PROXY_URL must use https:// unless it points to this machine"
            )
        config.proxy_url = str(url)
        try:
            config.tenant_id = str(UUID(config.tenant_id))
        except ValueError:
            raise CaptureConfigError(
                "LLM_CALL_CAPTURE_TENANT_ID must be the customer's tenant UUID in proxy mode"
            ) from None
        return config

    if not config.directory:
        from cognee.base_config import get_base_config

        config.directory = os.path.join(get_base_config().data_root_directory, "llm_calls")

    if "://" in config.directory or not os.path.isabs(config.directory):
        raise CaptureConfigError("LLM_CALL_CAPTURE_DIRECTORY must be an absolute local path")
    return config


def _is_local_host(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False
