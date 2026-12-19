import re
from collections.abc import Mapping
from functools import lru_cache
from urllib.parse import urlsplit

from pydantic_settings import BaseSettings, SettingsConfigDict

from cognee.exceptions import CogneeConfigurationError

CREDENTIAL_SETTINGS = (
    "AZURE_STORAGE_CONNECTION_STRING, or AZURE_STORAGE_ACCOUNT_NAME with "
    "AZURE_STORAGE_ACCOUNT_KEY or AZURE_STORAGE_SAS_TOKEN"
)


class AzureStorageConfigurationError(CogneeConfigurationError):
    """Azure Blob Storage cannot be reached with the configured settings."""

    def __init__(self, message: str, remediation: str = f"Set {CREDENTIAL_SETTINGS}."):
        super().__init__(message, "AzureStorageConfigurationError", remediation=remediation)


class AzureConfig(BaseSettings):
    """Azure Blob Storage credentials, under the names Azure's own tools read.

    Used in this order: a connection string; else the account name with an account
    key or a SAS token. Azure's credential chain (managed identity, Azure CLI) is not
    used: adlfs's and LanceDB's chains differ, so the two stores could authenticate
    differently.
    """

    azure_storage_connection_string: str | None = None
    azure_storage_account_name: str | None = None
    azure_storage_account_key: str | None = None
    azure_storage_sas_token: str | None = None
    model_config = SettingsConfigDict(extra="allow")

    def adlfs_kwargs(self) -> dict:
        """Arguments for ``adlfs.AzureBlobFileSystem``."""
        if self.azure_storage_connection_string:
            # adlfs would raise a plain ValueError for a malformed one.
            _parse_connection_string(self.azure_storage_connection_string)
            return {"connection_string": self.azure_storage_connection_string}
        kwargs = {"account_name": self._account_name()}
        if self.azure_storage_account_key:
            return {**kwargs, "account_key": self.azure_storage_account_key}
        if self.azure_storage_sas_token:
            return {**kwargs, "sas_token": self.azure_storage_sas_token}
        raise _missing_credential_error()

    def lance_storage_options(self) -> dict[str, str]:
        """LanceDB storage options. LanceDB can't read a connection string, so it is split."""
        if self.azure_storage_connection_string:
            return _lance_options_from_connection_string(self.azure_storage_connection_string)
        options = {"azure_storage_account_name": self._account_name()}
        if self.azure_storage_account_key:
            options["azure_storage_account_key"] = self.azure_storage_account_key
        elif self.azure_storage_sas_token:
            options["azure_storage_sas_token"] = self.azure_storage_sas_token
        else:
            raise _missing_credential_error()
        return options

    def _account_name(self) -> str:
        if not self.azure_storage_account_name:
            raise AzureStorageConfigurationError(
                "Azure Blob Storage has no account: neither AZURE_STORAGE_CONNECTION_STRING "
                "nor AZURE_STORAGE_ACCOUNT_NAME is set."
            )
        return self.azure_storage_account_name


def _missing_credential_error() -> AzureStorageConfigurationError:
    return AzureStorageConfigurationError(
        "Azure Blob Storage has an account name but no credential: set "
        "AZURE_STORAGE_ACCOUNT_KEY or AZURE_STORAGE_SAS_TOKEN, or use "
        "AZURE_STORAGE_CONNECTION_STRING instead."
    )


def _parse_connection_string(connection_string: str) -> Mapping[str, str]:
    """The connection string's parts, keys lower-cased; a configuration error if malformed."""
    from azure.core.utils import parse_connection_string  # installed with the azure extra

    try:
        return parse_connection_string(connection_string)
    except ValueError:
        raise AzureStorageConfigurationError(
            "AZURE_STORAGE_CONNECTION_STRING is malformed."
        ) from None


def _lance_options_from_connection_string(connection_string: str) -> dict[str, str]:
    parts = _parse_connection_string(connection_string)
    endpoint = parts.get("blobendpoint")
    account_name = parts.get("accountname")
    if not account_name and endpoint and "sharedaccesssignature" in parts:
        account_name = _account_name_from_blob_endpoint(endpoint)
    if not account_name:
        raise AzureStorageConfigurationError("AZURE_STORAGE_CONNECTION_STRING has no AccountName.")

    options = {"azure_storage_account_name": account_name}
    if "accountkey" in parts:
        options["azure_storage_account_key"] = parts["accountkey"]
    if "sharedaccesssignature" in parts:
        options["azure_storage_sas_token"] = parts["sharedaccesssignature"]
    # The blob host as the Azure SDK resolves it: BlobEndpoint (Azurite), or the account
    # under EndpointSuffix (sovereign clouds), which LanceDB can't derive itself.
    if endpoint is None and "endpointsuffix" in parts:
        protocol = parts.get("defaultendpointsprotocol", "https")
        endpoint = f"{protocol}://{account_name}.blob.{parts['endpointsuffix']}"
    if endpoint is not None:
        options["azure_storage_endpoint"] = endpoint
        if endpoint.startswith("http://"):
            options["allow_http"] = "true"
    return options


def _account_name_from_blob_endpoint(endpoint: str) -> str | None:
    try:
        hostname = urlsplit(endpoint).hostname
    except ValueError:
        return None
    match = re.fullmatch(
        r"([a-z0-9]{3,24})\.blob\.core\.(?:windows\.net|usgovcloudapi\.net|chinacloudapi\.cn|cloudapi\.de)",
        hostname or "",
    )
    return match.group(1) if match else None


@lru_cache
def get_azure_config() -> AzureConfig:
    return AzureConfig()
