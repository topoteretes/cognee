"""Drive sync delegates extraction and incremental state to the SDK source."""

import asyncio
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, Mock, patch
from uuid import UUID

import pytest

from cognee.modules.integrations.google.client import GoogleAuthError
from cognee.modules.integrations.google_drive import sync as sync_module
from cognee.modules.integrations.google_drive.sync import sync_drive


def dataset_name_for_account(email, account_id):
    return sync_module.ingestion.dataset_name_for_account(
        sync_module.GOOGLE_DRIVE_DATASET_PREFIX, email, account_id
    )


def make_credential(**metadata):
    return SimpleNamespace(
        id=UUID("11111111-1111-1111-1111-111111111111"),
        provider="google_drive",
        workspace_id=None,
        provider_account_id="subject",
        user_id=UUID("22222222-2222-2222-2222-222222222222"),
        token_expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
        provider_metadata={"email": "person@example.com", **metadata},
    )


@pytest.mark.parametrize("email", ["person@example.com", "Name+tag@Example.CO.UK", ""])
def test_dataset_name_is_stable_and_scoped_to_the_account(email):
    name = dataset_name_for_account(email, "subject")
    assert name.startswith("google_drive_")
    assert name == dataset_name_for_account(email, "subject")
    assert name != dataset_name_for_account(email, "another-subject")


def test_accounts_with_colliding_email_slugs_have_distinct_datasets():
    assert dataset_name_for_account("john.doe@gmail.com", "111") != dataset_name_for_account(
        "john_doe@gmail.com", "222"
    )


class CredentialRow:
    """The stored credential the real ``refreshed_credential`` reads and a refresh rewrites."""

    def __init__(self):
        self.token = "token"
        self.ciphertext = b"ciphertext-1"
        self.expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
        self.renewed_expires_at = datetime.now(timezone.utc) + timedelta(hours=2)
        self.refresh_error = None
        self.read_error = None
        self.reads = 0
        self.refreshes = 0

    async def read(self, credential):
        if self.read_error is not None:
            raise self.read_error
        self.reads += 1
        return SimpleNamespace(
            provider_account_id="subject",
            ciphertext=self.ciphertext,
            token_expires_at=self.expires_at,
            token=self.token,
        )

    async def refresh(self, credential):
        if self.refresh_error is not None:
            raise self.refresh_error
        await asyncio.sleep(0)  # lets workers that renew together interleave
        self.refreshes += 1
        self.token = "renewed-token"
        self.ciphertext = f"ciphertext-{self.refreshes + 1}".encode()
        self.expires_at = self.renewed_expires_at


@pytest.fixture
def sync_mocks():
    from cognee.modules.integrations.google import oauth_integration
    from cognee.modules.integrations.google_drive.adapter import GoogleDriveIntegration

    with ExitStack() as stack:
        mocks = SimpleNamespace(
            source=Mock(side_effect=lambda **kwargs: SimpleNamespace(**kwargs)),
            remember=AsyncMock(return_value=SimpleNamespace(status="completed")),
            record=AsyncMock(),
            row=CredentialRow(),
            drives=AsyncMock(return_value={"drives": []}),
            build=Mock(return_value="service"),
            retire=AsyncMock(),
        )
        for patcher in (
            patch.object(
                sync_module.ingestion,
                "require_active_credential",
                AsyncMock(side_effect=lambda credential: credential),
            ),
            patch.object(sync_module.ingestion, "retire_resources", mocks.retire),
            patch.object(sync_module.ingestion, "source_factory", return_value=mocks.source),
            patch.object(sync_module.ingestion, "build_service", mocks.build),
            patch.object(sync_module.client, "list_drives", mocks.drives),
            patch.object(oauth_integration, "require_active_credential", mocks.row.read),
            patch.object(
                oauth_integration,
                "decrypt_token_payload",
                lambda credential: {"access_token": credential.token},
            ),
            patch.object(oauth_integration, "_refresh_locks", {}),
            patch.object(GoogleDriveIntegration, "refresh", mocks.row.refresh),
            patch.object(
                import_module("cognee.api.v1.remember.remember"), "remember", mocks.remember
            ),
            patch("cognee.modules.integrations.credentials.record_sync_result", mocks.record),
            patch("cognee.modules.users.methods.get_user", AsyncMock(return_value="owner")),
        ):
            stack.enter_context(patcher)
        yield mocks


@pytest.mark.asyncio
async def test_selected_folders_use_stable_independent_sources(sync_mocks):
    await sync_drive(make_credential(selected_folder_ids=["folder-a", "folder-b", "folder-a"]))
    assert sync_mocks.source.call_count == 2
    for call, folder in zip(sync_mocks.source.call_args_list, ["folder-a", "folder-b"]):
        assert call.kwargs == {
            "folder_id": folder,
            "resource_name": sync_module.ingestion.resource_name(
                "google_drive", make_credential(), folder
            ),
            "service": "service",
            "service_factory": ANY,
            "check_active": ANY,
        }
        # Each fetch thread gets its own renewable client.
        assert call.kwargs["service_factory"]() == "service"
    for call in sync_mocks.remember.await_args_list:
        assert not isinstance(call.args[0], list)
        assert call.kwargs == {
            "dataset_name": sync_module._dataset_name(make_credential()),
            "user": "owner",
            "write_disposition": "merge",
            "primary_key": "id",
            "max_rows_per_table": 0,
            "self_improvement": False,
        }


@pytest.mark.asyncio
async def test_every_worker_client_gets_the_callback_and_the_renewed_token(sync_mocks):
    expiry = sync_mocks.row.renewed_expires_at

    async def remember(source, **kwargs):
        with patch.object(sync_module.ingestion, "build_service") as build:
            source.service_factory()
            callback = build.call_args.kwargs["refresh_access_token"]
            assert await asyncio.to_thread(callback, "token") == ("renewed-token", expiry)
            # A client built after the renewal starts from the renewed token.
            source.service_factory()
            assert build.call_args.args[1] == "renewed-token"
            assert build.call_args.kwargs["expires_at"] == expiry
        return SimpleNamespace(status="completed")

    sync_mocks.remember.side_effect = remember
    await sync_drive(make_credential(selected_folder_ids=["folder"]))
    assert sync_mocks.row.refreshes == 1


@pytest.mark.asyncio
async def test_a_refused_token_is_renewed_although_its_stored_expiry_is_hours_away(sync_mocks):
    # Google answers 401 for a token the row still says is valid (revoked, or rotated by a
    # password change): the callback gets that token, and a real refresh must follow.
    async def remember(source, **kwargs):
        with patch.object(sync_module.ingestion, "build_service") as build:
            source.service_factory()
            callback = build.call_args.kwargs["refresh_access_token"]
        token, _ = await asyncio.to_thread(callback, "token")
        assert token == "renewed-token"
        return SimpleNamespace(status="completed")

    sync_mocks.remember.side_effect = remember
    await sync_drive(make_credential(selected_folder_ids=["folder"]))
    assert sync_mocks.row.refreshes == 1


@pytest.mark.asyncio
async def test_a_token_renewed_elsewhere_is_taken_without_a_second_refresh(sync_mocks):
    # Another process renewed the row after this sync read it: the refused token is no longer
    # the stored one, so the current row answers and Google is not called again.
    async def remember(source, **kwargs):
        with patch.object(sync_module.ingestion, "build_service") as build:
            source.service_factory()
            callback = build.call_args.kwargs["refresh_access_token"]
        sync_mocks.row.token = "renewed-elsewhere"
        sync_mocks.row.ciphertext = b"ciphertext-elsewhere"
        assert await asyncio.to_thread(callback, "token") == (
            "renewed-elsewhere",
            sync_mocks.row.expires_at,
        )
        return SimpleNamespace(status="completed")

    sync_mocks.remember.side_effect = remember
    await sync_drive(make_credential(selected_folder_ids=["folder"]))
    assert sync_mocks.row.refreshes == 0


@pytest.mark.asyncio
async def test_renewal_after_disconnect_is_a_renewal_error(sync_mocks):
    from cognee.modules.integrations.credentials import CredentialInactiveError
    from cognee.tasks.ingestion.connectors.google_drive import TokenRenewalError

    async def remember(source, **kwargs):
        with patch.object(sync_module.ingestion, "build_service") as build:
            source.service_factory()
            callback = build.call_args.kwargs["refresh_access_token"]
        sync_mocks.row.read_error = CredentialInactiveError("disconnected")
        with pytest.raises(TokenRenewalError):
            await asyncio.to_thread(callback, "token")
        return SimpleNamespace(status="completed")

    sync_mocks.remember.side_effect = remember
    await sync_drive(make_credential(selected_folder_ids=["folder"]))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [RuntimeError("secret-token-material"), asyncio.TimeoutError(), asyncio.CancelledError()],
)
async def test_any_renewal_failure_is_a_renewal_error_without_leaking_its_message(
    sync_mocks, caplog, error
):
    from cognee.tasks.ingestion.connectors.google_drive import TokenRenewalError

    async def remember(source, **kwargs):
        with patch.object(sync_module.ingestion, "build_service") as build:
            source.service_factory()
            callback = build.call_args.kwargs["refresh_access_token"]
        sync_mocks.row.refresh_error = error
        with pytest.raises(TokenRenewalError) as raised:
            await asyncio.to_thread(callback, "token")
        assert "secret-token-material" not in str(raised.value)
        return SimpleNamespace(status="completed")

    sync_mocks.remember.side_effect = remember
    await sync_drive(make_credential(selected_folder_ids=["folder"]))
    assert "secret-token-material" not in caplog.text


@pytest.mark.asyncio
async def test_renewal_that_returns_no_expiry_is_a_renewal_error(sync_mocks):
    from cognee.tasks.ingestion.connectors.google_drive import TokenRenewalError

    sync_mocks.row.renewed_expires_at = None

    async def remember(source, **kwargs):
        with patch.object(sync_module.ingestion, "build_service") as build:
            source.service_factory()
            callback = build.call_args.kwargs["refresh_access_token"]
        with pytest.raises(TokenRenewalError):
            await asyncio.to_thread(callback, "token")
        return SimpleNamespace(status="completed")

    sync_mocks.remember.side_effect = remember
    await sync_drive(make_credential(selected_folder_ids=["folder"]))


@pytest.mark.asyncio
async def test_a_connection_without_an_expiry_gets_a_client_that_does_not_renew(sync_mocks):
    sync_mocks.row.expires_at = None

    async def remember(source, **kwargs):
        with patch.object(sync_module.ingestion, "build_service") as build:
            source.service_factory()
            assert build.call_args.kwargs == {"expires_at": None, "refresh_access_token": None}
        return SimpleNamespace(status="completed")

    sync_mocks.remember.side_effect = remember
    await sync_drive(make_credential(selected_folder_ids=["folder"]))


@pytest.mark.asyncio
async def test_workers_that_hit_the_expiry_together_renew_once(sync_mocks):
    async def remember(source, **kwargs):
        with patch.object(sync_module.ingestion, "build_service") as build:
            source.service_factory()
            callback = build.call_args.kwargs["refresh_access_token"]

        results = await asyncio.gather(*(asyncio.to_thread(callback, "token") for _ in range(5)))
        assert {token for token, _ in results} == {"renewed-token"}
        return SimpleNamespace(status="completed")

    sync_mocks.remember.side_effect = remember
    await sync_drive(make_credential(selected_folder_ids=["folder"]))
    assert sync_mocks.row.refreshes == 1


@pytest.mark.asyncio
async def test_a_client_that_used_an_older_token_gets_the_current_one_without_a_renewal(
    sync_mocks,
):
    async def remember(source, **kwargs):
        with patch.object(sync_module.ingestion, "build_service") as build:
            source.service_factory()
            callback = build.call_args.kwargs["refresh_access_token"]
        await asyncio.to_thread(callback, "token")  # renews
        token, _ = await asyncio.to_thread(callback, "older-token")  # a client that is behind
        assert token == "renewed-token"
        return SimpleNamespace(status="completed")

    sync_mocks.remember.side_effect = remember
    await sync_drive(make_credential(selected_folder_ids=["folder"]))
    assert sync_mocks.row.refreshes == 1


@pytest.mark.asyncio
async def test_temporary_failure_before_discovery_does_not_require_reconnect(sync_mocks):
    sync_mocks.row.expires_at = datetime.now(timezone.utc)
    sync_mocks.row.refresh_error = GoogleAuthError("token refresh", "http_503")
    with pytest.raises(GoogleAuthError):
        await sync_drive(make_credential())
    counts = sync_mocks.record.await_args.kwargs["counts"]
    assert counts["failed_auth"] == 1
    assert sync_module.ingestion.failure_reason(counts) == "provider_unavailable"
    sync_mocks.drives.assert_not_awaited()
    sync_mocks.retire.assert_not_awaited()


@pytest.mark.asyncio
async def test_unscoped_sync_includes_shared_drives_across_pages(sync_mocks):
    sync_mocks.drives.side_effect = [
        {"drives": [{"id": "shared-1"}], "nextPageToken": "next"},
        {"drives": [{"id": "shared-2"}]},
    ]
    await sync_drive(make_credential())
    assert [call.kwargs["folder_id"] for call in sync_mocks.source.call_args_list] == [
        "root",
        "shared-1",
        "shared-2",
    ]
    assert "shared_drive_id" not in sync_mocks.source.call_args_list[0].kwargs
    assert sync_mocks.source.call_args_list[1].kwargs["shared_drive_id"] == "shared-1"
    sync_mocks.drives.assert_awaited_with("token", "next")


@pytest.mark.asyncio
async def test_shared_drive_401_retries_the_same_page_and_updates_the_file_client(sync_mocks):
    sync_mocks.drives.side_effect = [
        {"nextPageToken": "next"},
        GoogleAuthError("shared-drive listing", "http_401"),
        {"drives": [{"id": "shared"}]},
    ]
    await sync_drive(make_credential(selected_folder_ids=["shared"]))
    assert [request.args for request in sync_mocks.drives.await_args_list] == [
        ("token", None),
        ("token", "next"),
        ("renewed-token", "next"),
    ]
    assert sync_mocks.row.refreshes == 1
    assert sync_mocks.build.call_args.args[1] == "renewed-token"
    assert sync_mocks.source.call_args.kwargs["shared_drive_id"] == "shared"


@pytest.mark.asyncio
async def test_a_rejected_replacement_stops_shared_drive_discovery(sync_mocks):
    sync_mocks.drives.side_effect = GoogleAuthError("shared-drive listing", "http_401")
    with pytest.raises(GoogleAuthError):
        await sync_drive(make_credential())
    assert sync_mocks.drives.await_count == 2
    assert sync_mocks.row.refreshes == 1
    assert sync_mocks.record.await_args.kwargs["counts"]["failed_auth"] == 1
    sync_mocks.remember.assert_not_awaited()
    sync_mocks.retire.assert_not_awaited()


@pytest.mark.asyncio
async def test_empty_selection_does_not_require_a_connector_or_token(sync_mocks):
    with patch.object(sync_module.ingestion, "source_factory", side_effect=ImportError):
        await sync_drive(make_credential(selected_folder_ids=[]))
    assert sync_mocks.row.reads == 0
    sync_mocks.remember.assert_not_awaited()
    assert sync_mocks.record.await_args.kwargs == {
        "status": "ok",
        "counts": {"scanned": 0, "skipped": 0, "failed": 0},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("selection", ["folder", {}, [None], [""]])
async def test_malformed_selection_does_not_widen_to_all_drive(selection, sync_mocks):
    with pytest.raises(ValueError):
        await sync_drive(make_credential(selected_folder_ids=selection))
    sync_mocks.remember.assert_not_awaited()
    assert sync_mocks.record.await_args.kwargs["status"] == "degraded"


@pytest.mark.asyncio
async def test_missing_connector_is_degraded_and_never_uses_rest_ingestion(sync_mocks):
    with (
        patch.object(sync_module.ingestion, "source_factory", side_effect=RuntimeError("install")),
        pytest.raises(RuntimeError, match="install"),
    ):
        await sync_drive(make_credential())
    assert sync_mocks.row.reads == 0
    sync_mocks.remember.assert_not_awaited()
    assert sync_mocks.record.await_args.kwargs["counts"]["failed"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [RuntimeError("failed"), SimpleNamespace(status="errored")])
async def test_one_failed_source_does_not_prevent_remaining_folders(failure, sync_mocks):
    sync_mocks.remember.side_effect = [failure, SimpleNamespace(status="completed")]
    await sync_drive(make_credential(selected_folder_ids=["folder-a", "folder-b"]))
    assert sync_mocks.remember.await_count == 2
    assert sync_mocks.record.await_args.kwargs == {
        "status": "degraded",
        "counts": {"scanned": 0, "skipped": 0, "failed": 1, "failed_ingestion": 1},
    }


@pytest.mark.asyncio
async def test_file_counts_and_skip_reasons_are_aggregated_across_folders(sync_mocks):
    sync_mocks.source.side_effect = lambda **kwargs: SimpleNamespace(
        cognee_sync_stats={"scanned": 5, "skipped": 2, "failed": 0, "skipped_too_large": 2}
    )
    await sync_drive(make_credential(selected_folder_ids=["a", "b"]))
    assert sync_mocks.record.await_args.kwargs["counts"] == {
        "scanned": 10,
        "skipped": 4,
        "failed": 0,
        "skipped_too_large": 4,
    }


@pytest.mark.asyncio
async def test_disconnect_during_first_folder_stops_remaining_folders(sync_mocks):
    from cognee.modules.integrations.credentials import CredentialInactiveError

    async def disconnect(*args, **kwargs):
        sync_module.ingestion.require_active_credential.side_effect = CredentialInactiveError()
        return SimpleNamespace(status="completed")

    sync_mocks.remember.side_effect = disconnect
    with pytest.raises(CredentialInactiveError):
        await sync_drive(make_credential(selected_folder_ids=["a", "b"]))
    assert sync_mocks.remember.await_count == 1
    sync_module.ingestion.retire_resources.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("folders", [[], ["a"]])
async def test_deselection_reconciles_previously_synced_resources(folders, sync_mocks):
    credential = make_credential(selected_folder_ids=folders)
    await sync_drive(credential)
    sync_module.ingestion.retire_resources.assert_awaited_once_with(
        "google_drive",
        credential,
        sync_module._dataset_name(credential),
        {
            sync_module.ingestion.resource_name("google_drive", credential, folder)
            for folder in folders
        },
    )


@pytest.mark.asyncio
async def test_failed_replacement_does_not_retire_legacy_data(sync_mocks):
    sync_mocks.remember.return_value = SimpleNamespace(status="errored")
    await sync_drive(make_credential(selected_folder_ids=["a"]))
    sync_module.ingestion.retire_resources.assert_not_awaited()


def test_a_refused_token_is_reported_as_failed_auth():
    from cognee.tasks.ingestion.connectors.google_drive import DriveAuthError

    wrapped = RuntimeError("remember failed")
    wrapped.__cause__ = RuntimeError("dlt failed")
    wrapped.__cause__.__cause__ = DriveAuthError("rejected")
    assert sync_module._classify_error(wrapped) == "failed_auth"
    assert sync_module._classify_error(DriveAuthError("x")) == "failed_auth"
    assert sync_module._classify_error(RuntimeError("other")) == "failed_ingestion"


def test_the_whole_cause_chain_is_followed_and_a_cycle_ends():
    from cognee.tasks.ingestion.connectors.google_drive import DriveAuthError

    error = DriveAuthError("rejected")
    for index in range(12):  # deeper than any fixed depth
        wrapper = RuntimeError(f"wrapper {index}")
        wrapper.__cause__ = error
        error = wrapper
    assert sync_module._classify_error(error) == "failed_auth"

    first, second = RuntimeError("a"), RuntimeError("b")
    first.__cause__, second.__cause__ = second, first
    assert sync_module._classify_error(first) == "failed_ingestion"
