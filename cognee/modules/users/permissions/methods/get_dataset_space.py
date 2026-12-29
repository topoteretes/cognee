from dataclasses import dataclass

from cognee.infrastructure.databases.exceptions import EntityNotFoundError
from cognee.modules.data.models.Dataset import Dataset
from cognee.modules.users.methods import get_user

from .get_dataset_grants import principal_name

# Space kinds a grant can widen a dataset to, widest first.
_SHARED_KINDS = ("org", "team")


@dataclass(frozen=True)
class DatasetSpace:
    """The space a dataset is: ``name`` is ``<kind>:<dataset id>``, ``kind`` is
    ``org``, ``team``, ``agent`` or ``user``, ``owner`` the owning principal."""

    name: str
    kind: str
    owner: str

    @property
    def is_private(self) -> bool:
        """An agent or user space: one principal holds it, shared with nobody."""
        return self.kind not in _SHARED_KINDS


async def get_dataset_space(dataset: Dataset, grants: list[tuple[str, str]]) -> DatasetSpace:
    """The space a dataset is, its kind taken from who can read it, widest first.

    ``grants`` is the dataset's grant list, from :func:`get_dataset_grants`.

    ``org`` when a tenant holds ``read``, else ``team`` when a role does, else
    ``agent`` when the owner is an agent (a user with a parent user), else
    ``user``. A dataset outlives its owner's account (``owner_id`` is no
    foreign key); the owner is then named ``user:<owner id>``, since nothing
    says it was an agent.
    """
    try:
        is_agent = (await get_user(dataset.owner_id)).parent_user_id is not None
    except EntityNotFoundError:
        is_agent = False
    readers = {
        principal.split(":", 1)[0] for principal, permission in grants if permission == "read"
    }
    kind = next(
        (kind for kind in _SHARED_KINDS if kind in readers), "agent" if is_agent else "user"
    )
    return DatasetSpace(
        name=f"{kind}:{dataset.id}",
        kind=kind,
        owner=principal_name("user", dataset.owner_id, is_agent),
    )
