"""E6/E13: the non-OAuth base split and the resolver split."""

import pytest
from fastapi import HTTPException

from cognee.modules.integrations.base import Integration, OAuthIntegration
from cognee.modules.integrations.registry import get_integration, supported_integrations


class _FolderLike(Integration):
    provider = "local_folder_test_double"

    async def sync_now(self, credential) -> None:
        self.synced = credential


def test_non_oauth_integration_registers_and_is_found():
    supported_integrations["local_folder_test_double"] = _FolderLike()
    try:
        found = get_integration("local_folder_test_double")
        assert isinstance(found, Integration)
        assert not isinstance(found, OAuthIntegration)
    finally:
        supported_integrations.pop("local_folder_test_double", None)


def test_oauth_resolver_refuses_non_oauth_provider_with_404():
    from cognee.api.v1.integrations.routers.get_integrations_router import (
        _oauth_integration_or_404,
    )

    supported_integrations["local_folder_test_double"] = _FolderLike()
    try:
        with pytest.raises(HTTPException) as raised:
            _oauth_integration_or_404("local_folder_test_double")
        assert raised.value.status_code == 404
    finally:
        supported_integrations.pop("local_folder_test_double", None)


def test_local_folder_provider_registered_and_non_oauth():
    import cognee.modules.integrations.local_folder.integration

    integration = get_integration("local_folder")
    assert not isinstance(integration, OAuthIntegration)
    # E11: the generic disconnect must refuse delete_data for this provider.
    assert integration.dataset_name(None) is None
