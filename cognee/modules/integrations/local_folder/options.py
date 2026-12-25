"""Stored processing options of a folder source (FR-0032 D4).

Unset fields mean "the server default" — every run resolves them against the
server's processing settings at run time and records the effective values.
"""

from dataclasses import dataclass, field

PROCESSING_MODES = ("parallel", "sequential")


@dataclass
class LocalFolderOptions:
    documents_only: bool | None = None
    processing_mode: str | None = None
    data_per_batch: int | None = None
    chunks_per_batch: int | None = None
    node_set: list[str] | None = None
    exclude: list[str] = field(default_factory=list)
    # FR-0033 reconcile decision recorded at creation: "default" | "custom" | None.
    # custom_cogneeignore_text holds the approved custom content for restore.
    cogneeignore_choice: str | None = None
    custom_cogneeignore_text: str | None = None
    cogneeignore_template_version: int | None = None

    def validate(self) -> None:
        """Refuse combinations the cognify pipeline refuses, before they are stored."""
        if self.processing_mode is not None and self.processing_mode not in PROCESSING_MODES:
            raise ValueError(
                f"processing_mode must be one of {PROCESSING_MODES} or unset, "
                f"got {self.processing_mode!r}"
            )
        if self.processing_mode == "sequential" and (
            self.data_per_batch is not None and self.data_per_batch > 1
        ):
            raise ValueError("processing_mode='sequential' requires data_per_batch <= 1")
        for name in ("data_per_batch", "chunks_per_batch"):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.cogneeignore_choice not in (None, "default", "custom"):
            raise ValueError(
                "cogneeignore_choice must be 'default', 'custom', or unset "
                "(a folder without .cogneeignore and without a choice is refused)"
            )

    def to_dict(self) -> dict:
        return {
            "documents_only": self.documents_only,
            "processing_mode": self.processing_mode,
            "data_per_batch": self.data_per_batch,
            "chunks_per_batch": self.chunks_per_batch,
            "node_set": self.node_set,
            "exclude": list(self.exclude),
            "cogneeignore_choice": self.cogneeignore_choice,
            "custom_cogneeignore_text": self.custom_cogneeignore_text,
            "cogneeignore_template_version": self.cogneeignore_template_version,
        }

    @classmethod
    def from_dict(cls, raw: dict | None) -> "LocalFolderOptions":
        raw = raw or {}
        # None is "unset", not False: the create route passes it through for an omitted field.
        documents_only = raw.get("documents_only")
        return cls(
            documents_only=None if documents_only is None else bool(documents_only),
            processing_mode=raw.get("processing_mode"),
            data_per_batch=raw.get("data_per_batch"),
            chunks_per_batch=raw.get("chunks_per_batch"),
            node_set=raw.get("node_set"),
            exclude=list(raw.get("exclude") or []),
            cogneeignore_choice=raw.get("cogneeignore_choice"),
            custom_cogneeignore_text=raw.get("custom_cogneeignore_text"),
            cogneeignore_template_version=raw.get("cogneeignore_template_version"),
        )

    def effective(self, server_defaults: dict) -> dict:
        """Stored values merged over server defaults — what a run record stores."""
        merged = dict(server_defaults)
        merged.update({k: v for k, v in self.to_dict().items() if v not in (None, [], False)})
        merged["documents_only"] = (
            self.documents_only
            if self.documents_only is not None
            else bool(server_defaults.get("documents_only", False))
        )
        merged["exclude"] = list(self.exclude)
        merged["cogneeignore_choice"] = self.cogneeignore_choice
        merged["cogneeignore_template_version"] = self.cogneeignore_template_version
        return merged
