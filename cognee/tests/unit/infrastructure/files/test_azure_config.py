"""Azure settings become adlfs arguments and LanceDB storage options, in the documented
order: connection string, then account name with a key or SAS token."""

import pytest

from cognee.infrastructure.files.storage.azure_config import (
    AzureConfig,
    AzureStorageConfigurationError,
)

AZURITE = (
    "DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;AccountKey=a2V5==;"
    "BlobEndpoint=http://127.0.0.1:10000/devstoreaccount1;"
)


def _config(monkeypatch, **values) -> AzureConfig:
    """A config built only from ``values``, whatever the test machine's environment holds."""
    for name in AzureConfig.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    return AzureConfig(**values)


def test_connection_string_is_passed_whole_to_adlfs_and_split_for_lancedb(monkeypatch):
    config = _config(monkeypatch, azure_storage_connection_string=AZURITE)

    assert config.adlfs_kwargs() == {"connection_string": AZURITE}
    assert config.lance_storage_options() == {
        "azure_storage_account_name": "devstoreaccount1",
        "azure_storage_account_key": "a2V5==",
        "azure_storage_endpoint": "http://127.0.0.1:10000/devstoreaccount1",
        "allow_http": "true",
    }


def test_endpoint_suffix_gives_lancedb_the_blob_endpoint(monkeypatch):
    """Sovereign clouds name their host by suffix; LanceDB would default to the public one."""
    connection_string = (
        "DefaultEndpointsProtocol=https;AccountName=acct;AccountKey=a2V5==;"
        "EndpointSuffix=core.usgovcloudapi.net"
    )
    config = _config(monkeypatch, azure_storage_connection_string=connection_string)

    options = config.lance_storage_options()

    assert options["azure_storage_endpoint"] == "https://acct.blob.core.usgovcloudapi.net"


@pytest.mark.parametrize(
    "credential, adlfs_extra, lance_extra",
    [
        (
            {"azure_storage_account_key": "k"},
            {"account_key": "k"},
            {"azure_storage_account_key": "k"},
        ),
        (
            {"azure_storage_sas_token": "sv=1"},
            {"sas_token": "sv=1"},
            {"azure_storage_sas_token": "sv=1"},
        ),
    ],
)
def test_account_name_with_each_credential(monkeypatch, credential, adlfs_extra, lance_extra):
    config = _config(monkeypatch, azure_storage_account_name="acct", **credential)

    assert config.adlfs_kwargs() == {"account_name": "acct", **adlfs_extra}
    assert config.lance_storage_options() == {"azure_storage_account_name": "acct", **lance_extra}


def test_an_account_name_alone_is_a_configuration_error(monkeypatch):
    """Azure's credential chain is not used: adlfs's and LanceDB's chains differ."""
    config = _config(monkeypatch, azure_storage_account_name="acct")

    for build in (config.adlfs_kwargs, config.lance_storage_options):
        with pytest.raises(AzureStorageConfigurationError, match="AZURE_STORAGE_ACCOUNT_KEY"):
            build()


def test_no_account_is_a_configuration_error(monkeypatch):
    config = _config(monkeypatch)

    for build in (config.adlfs_kwargs, config.lance_storage_options):
        with pytest.raises(AzureStorageConfigurationError, match="AZURE_STORAGE_ACCOUNT_NAME"):
            build()


def test_a_malformed_connection_string_is_a_configuration_error(monkeypatch):
    """adlfs would raise a plain ValueError for it when the backend is built."""
    config = _config(monkeypatch, azure_storage_connection_string="garbage")

    for build in (config.adlfs_kwargs, config.lance_storage_options):
        with pytest.raises(AzureStorageConfigurationError, match="malformed"):
            build()


def test_lancedb_derives_account_name_from_sas_blob_endpoint(monkeypatch):
    endpoint = "https://exampleacct.blob.core.windows.net"
    connection_string = f"BlobEndpoint={endpoint};SharedAccessSignature=sv=1&sig=x"
    config = _config(monkeypatch, azure_storage_connection_string=connection_string)

    assert config.lance_storage_options() == {
        "azure_storage_account_name": "exampleacct",
        "azure_storage_sas_token": "sv=1&sig=x",
        "azure_storage_endpoint": endpoint,
    }


@pytest.mark.parametrize(
    "endpoint",
    ["http://127.0.0.1:10000/a", "https://exampleacct.blob.core.windows.net.example.com"],
)
def test_lancedb_needs_an_explicit_account_name_for_custom_endpoints(monkeypatch, endpoint):
    connection_string = f"SharedAccessSignature=sv=1&sig=x;BlobEndpoint={endpoint}"
    config = _config(monkeypatch, azure_storage_connection_string=connection_string)

    assert config.adlfs_kwargs() == {"connection_string": connection_string}
    with pytest.raises(AzureStorageConfigurationError, match="no AccountName"):
        config.lance_storage_options()
