"""Pure helpers for Cognee MCP tool input validation and result rendering."""

import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

MAX_TOP_K = 100
COMPLETION_SEARCH_TYPES = {
    "GRAPH_COMPLETION",
    "GRAPH_COMPLETION_COT",
    "HYBRID_COMPLETION",
    "RAG_COMPLETION",
}
VALID_DELETE_MODES = {"soft", "hard"}


@dataclass(frozen=True)
class ParsedCognifyData:
    items: list[str]
    is_batch: bool


def looks_like_file_path(data: str) -> bool:
    """Return True when a string appears to be a local file path."""
    data = data.strip()
    return data.startswith(("/", "file://")) or bool(re.match(r"^[A-Za-z]:\\", data))


def validate_file_path(
    data: str,
    *,
    path_exists: Callable[[str], bool] = os.path.exists,
    is_running_in_docker: Callable[[], bool] = lambda: False,
) -> str | None:
    """Validate path-like input and return an MCP-friendly error when invalid."""
    if not looks_like_file_path(data):
        return None

    path = data.strip()
    path = path.removeprefix("file://")

    if path_exists(path):
        return None

    msg = f"File not found: {path}"
    if is_running_in_docker():
        msg += (
            "\n\nIt looks like you're running inside Docker. Host file paths are not "
            "accessible inside the container. To ingest local files, mount a volume in "
            "docker-compose.yml:\n"
            "  volumes:\n"
            "    - /path/to/your/data:/data\n"
            "Then reference the file as /data/<filename> instead."
        )
    return msg


def parse_csv_list(value: str | None) -> list[str] | None:
    """Parse an optional comma-separated string into a clean list."""
    if not value:
        return None
    items = [item.strip() for item in value.split(",") if item.strip()]
    return items or None


def validate_top_k(top_k: int, *, maximum: int = MAX_TOP_K) -> int:
    try:
        value = int(top_k)
    except (TypeError, ValueError) as exc:
        raise ValueError("top_k must be an integer.") from exc

    if value < 1:
        raise ValueError("top_k must be at least 1.")
    if value > maximum:
        raise ValueError(f"top_k must be less than or equal to {maximum}.")
    return value


def normalize_delete_mode(mode: str) -> str:
    normalized = (mode or "soft").strip().lower()
    if normalized not in VALID_DELETE_MODES:
        raise ValueError("mode must be either 'soft' or 'hard'.")
    return normalized


def _model_dump(value: Any) -> Any:
    if hasattr(value, "model_dump") and callable(value.model_dump):
        try:
            return value.model_dump(mode="json")
        except TypeError:
            return value.model_dump()
    return value


def _json_dumps(value: Any, *, json_encoder: type[json.JSONEncoder] | None = None) -> str:
    if json_encoder:
        return json.dumps(_model_dump(value), indent=2, cls=json_encoder)
    return json.dumps(_model_dump(value), indent=2, default=str)


def _get_field(value: Any, *names: str) -> Any:
    value = _model_dump(value)
    if isinstance(value, dict):
        for name in names:
            if name in value and value[name] is not None:
                return value[name]
        return None
    for name in names:
        if hasattr(value, name):
            field = getattr(value, name)
            if field is not None:
                return field
    return None


def _unwrap_results(value: Any) -> Any:
    value = _model_dump(value)
    if isinstance(value, dict) and "results" in value:
        return value["results"]
    return value


def _render_scalar_or_json(
    value: Any, *, json_encoder: type[json.JSONEncoder] | None = None
) -> str:
    value = _model_dump(value)
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list, tuple)):
        return _json_dumps(value, json_encoder=json_encoder)
    return str(value)


def _extract_result_text(value: Any, *, json_encoder: type[json.JSONEncoder] | None = None) -> str:
    text = _get_field(
        value,
        "search_result",
        "result",
        "text",
        "answer",
        "content",
        "completion",
        "text_result",
    )
    if text is None:
        return _render_scalar_or_json(value, json_encoder=json_encoder)
    return _render_scalar_or_json(text, json_encoder=json_encoder)


def _format_completion_results(
    results: Any, *, json_encoder: type[json.JSONEncoder] | None = None
) -> str:
    results = _unwrap_results(results)
    if not isinstance(results, list):
        return _extract_result_text(results, json_encoder=json_encoder)

    lines: list[str] = []
    for result in results:
        dataset_name = _get_field(result, "dataset_name") or "unknown"
        content = _get_field(
            result,
            "search_result",
            "result",
            "text",
            "answer",
            "content",
            "completion",
            "text_result",
        )
        if content is None:
            lines.append(_render_scalar_or_json(result, json_encoder=json_encoder))
            continue

        content_items = content if isinstance(content, list) else [content]
        for item in content_items:
            rendered = _render_scalar_or_json(item, json_encoder=json_encoder)
            prefix = f"[{dataset_name}] " if dataset_name else ""
            lines.append(f"{prefix}{rendered}")

    return (
        "\n\n".join(lines) if lines else _render_scalar_or_json(results, json_encoder=json_encoder)
    )


MAX_RECALL_REFS = 5


def _evidence_rank(reference: Any) -> tuple[bool, int]:
    rank = reference.get("rank") if isinstance(reference, dict) else None
    if isinstance(rank, int) and not isinstance(rank, bool):
        return (False, rank)
    return (True, 0)


def recall_item_refs(item: Any) -> list[dict[str, str]]:
    """Forgettable data items behind one recall hit, as (data_id, dataset_id) pairs.

    Two places carry them: a chunk/summary hit names its own document in
    ``metadata.data_id``, and a completion hit lists the segments its answer is
    grounded in (the default answer) or drew on in ``metadata.evidence`` (only
    with ``include_references``). Graph-node, edge
    and triplet references name no document and are skipped. A reference
    without its own ``dataset_id`` takes the hit's, since ``forget`` needs both.
    Evidence is taken best match first (lowest ``rank``; unranked last), so the
    cap keeps the most relevant items. The answer text is never read: a hit
    with no structured refs has none.
    """
    metadata = _model_dump(_get_field(item, "metadata"))
    if not isinstance(metadata, dict):
        return []
    hit_dataset_id = _get_field(item, "dataset_id")
    evidence = [_model_dump(reference) for reference in metadata.get("evidence") or []]
    evidence.sort(key=_evidence_rank)
    candidates = [metadata, *evidence]

    refs: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for candidate in candidates:
        candidate = _model_dump(candidate)
        if not isinstance(candidate, dict):
            continue
        data_id = candidate.get("data_id")
        dataset_id = candidate.get("dataset_id") or hit_dataset_id
        if not data_id or not dataset_id:
            continue
        key = (str(data_id), str(dataset_id))
        if key in seen:
            continue
        seen.add(key)
        ref = {"data_id": key[0], "dataset_id": key[1]}
        if candidate.get("document_name"):
            ref["document"] = " ".join(str(candidate["document_name"]).split())[:80]
        refs.append(ref)
        if len(refs) == MAX_RECALL_REFS:
            break
    return refs


def format_recall_body(
    results: Any,
    *,
    json_encoder: type[json.JSONEncoder] | None = None,
    include_references: bool = False,
) -> str:
    """Render recall results, including normalized response envelopes.

    With ``include_references``, each hit backed by stored data gets one
    ``refs:`` line per data item, carrying the ids ``forget`` takes, read from
    the hit's structured references. A hit without them gets no ``refs:`` line;
    ids cited only in the answer text are never read.
    """
    results = _unwrap_results(results)
    if not results:
        return "No relevant results found."

    result_items = results if isinstance(results, list) else [results]
    lines: list[str] = []
    for result in result_items:
        source = _get_field(result, "_source", "source")
        text = _get_field(result, "answer", "text", "content", "search_result", "result")
        rendered = _render_scalar_or_json(
            text if text is not None else result,
            json_encoder=json_encoder,
        )
        prefix = f"[{source}] " if source else ""
        line = f"{prefix}{rendered}"
        if include_references:
            refs = recall_item_refs(result)
            for ref in refs:
                line += "\n  refs: " + ", ".join(f"{key}={value}" for key, value in ref.items())
        lines.append(line)

    return "\n\n".join(lines)


@dataclass(frozen=True)
class RecallState:
    state: str
    completed: int | None = None
    total: int | None = None


def recall_items(results: Any) -> list[Any]:
    """Count returned entries, not requested top_k, graph nodes, system markers, or
    an ambiguous code name's candidates (a request to pick a node, not data)."""
    results = _unwrap_results(results)
    items = results if isinstance(results, list) else [results]
    return [
        item
        for item in items
        if item is not None
        and item != ""
        and item != {}
        and item != []
        and _get_field(item, "_source", "source") != "system"
        and not _is_ambiguous_code_entry(item)
    ]


def _is_ambiguous_code_entry(item: Any) -> bool:
    raw = _get_field(item, "raw")
    return (
        _get_field(item, "_source", "source") == "code"
        and isinstance(raw, dict)
        and bool(raw.get("seed_not_found"))
        and raw.get("code") == "ambiguous"
    )


def recall_marker_state(results: Any) -> RecallState | None:
    """The empty-state the results themselves carry: a failed build, else an
    ambiguous code name, which asks the caller to pick a candidate."""
    results = _unwrap_results(results)
    items = results if isinstance(results, list) else [results]
    for item in items:
        if (
            _get_field(item, "_source", "source") == "system"
            and _get_field(item, "status") == "build_failed"
        ):
            return RecallState("build_failed")
    if any(_is_ambiguous_code_entry(item) for item in items):
        return RecallState("ambiguous")
    return None


def classify_recall_state(progress: dict) -> RecallState:
    """Classify authorized datasets from an existing pipeline-status response.

    Three outcomes, because a consumer has three actions: retry shortly
    (``indexing``), go look at why ingestion failed (``build_failed``), or
    accept that there is nothing (``none``).

    Earlier this also separated ``empty`` / ``not_indexed`` / ``no_match`` /
    ``unknown``. Those four produced near-identical sentences, and telling them
    apart was the entire reason for a ``/datasets/graph-summary`` round trip per
    empty recall -- plus, locally, a full per-dataset graph traversal. The
    distinction was unreliable anyway: a zero count from an unavailable graph
    store is not proof of emptiness, so several branches fell back to
    ``unknown`` regardless.
    """
    runs = []
    for value in progress.values():
        if "status" in value:
            runs.append(value)
        else:
            runs.extend(value.values())
    active = [
        run
        for run in runs
        if run.get("status")
        in (
            "DATASET_PROCESSING_STARTED",
            "DATASET_PROCESSING_INITIATED",
        )
    ]
    if active:
        tick = (active[0].get("progress") or {}) if len(active) == 1 else {}
        completed, total = tick.get("completed_items"), tick.get("total_items")
        if type(completed) is int and type(total) is int and 0 <= completed <= total and total > 0:
            return RecallState("indexing", completed, total)
        return RecallState("indexing")
    if any(run.get("status") == "DATASET_PROCESSING_ERRORED" for run in runs):
        return RecallState("build_failed")
    return RecallState("none")


def format_recall_results(
    results: Any,
    *,
    json_encoder: type[json.JSONEncoder] | None = None,
    empty_state: RecallState | None = None,
    items: list[Any] | None = None,
    include_references: bool = False,
) -> str:
    """Add one summary line; preserve the existing body beneath it.

    `items` lets a caller that has already extracted them pass them in.
    recall() computes them to decide whether to run diagnostics at all, and
    re-deriving them here walked the same payload a second time.
    """
    items = recall_items(results) if items is None else items
    count = len(items)
    if count:
        summary = f"{count} {'memory' if count == 1 else 'memories'} found"
        sources: dict[str, int] = {}
        for item in items:
            dataset = _get_field(item, "dataset_name")
            source = _get_field(item, "_source", "source")
            hint = dataset or {"session": "sessions", "graph": "graph"}.get(source, source)
            if hint:
                # Metadata must not create another summary line or an unbounded header.
                hint = " ".join(str(hint).split())[:60]
                sources[hint] = sources.get(hint, 0) + 1
        if sources:
            hints = [f"{n} from {hint}" for hint, n in list(sources.items())[:3]]
            summary += " (" + ", ".join(hints) + ")"
    else:
        state = empty_state or recall_marker_state(results) or RecallState("none")
        summary = {
            "indexing": "still indexing — retry shortly",
            "build_failed": "memory indexing failed — check cognify_status",
            "ambiguous": "name is ambiguous — pick a candidate",
            "none": "no matching memories",
        }.get(state.state, "no matching memories")
        if state.state == "indexing" and state.total is not None:
            summary = (
                f"still indexing — {state.completed}/{state.total} items processed, retry shortly"
            )
    body = (
        format_recall_body(
            results, json_encoder=json_encoder, include_references=include_references
        )
        if _unwrap_results(results)
        else ""
    )
    return f"{summary}\n{body}" if body else summary


# ---------------------------------------------------------------------------
# Sessions and datasets
# ---------------------------------------------------------------------------

# How much of a question, answer or label one rendered line shows.
SESSION_TEXT_LIMIT = 400
SESSION_RANGE_LABELS = {
    "24h": "in the last 24 hours",
    "7d": "in the last 7 days",
    "30d": "in the last 30 days",
    "all": "at any time",
}


def _clip(text: Any, limit: int = SESSION_TEXT_LIMIT) -> str:
    """``text`` on one line, cut to ``limit`` characters."""
    flat = " ".join(str(text or "").split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def _when(value: Any) -> str:
    """An ISO-8601 timestamp as ``YYYY-MM-DD HH:MM UTC``; anything else as given."""
    if not value:
        return "?"
    try:
        moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return str(value)
    if moment.tzinfo is not None:
        moment = moment.astimezone(timezone.utc)
    return moment.strftime("%Y-%m-%d %H:%M UTC")


def _dataset_label(dataset_id: Any, dataset_names: dict[str, str]) -> str:
    if not dataset_id:
        return "no dataset yet"
    name = dataset_names.get(str(dataset_id))
    return f"'{name}' ({dataset_id})" if name else str(dataset_id)


def _session_status(record: dict) -> str:
    return str(record.get("effective_status") or record.get("status") or "unknown")


def format_session_list(
    page: dict, dataset_names: dict[str, str] | None = None, time_range: str = "7d"
) -> str:
    """Render ``CogneeClient.list_sessions``'s envelope, one session per line."""
    dataset_names = dataset_names or {}
    sessions = [s for s in page.get("sessions") or [] if isinstance(s, dict)]
    window = SESSION_RANGE_LABELS.get(time_range, f"in range {time_range}")
    if not sessions:
        if page.get("offset"):
            return f"No more sessions active {window}."
        text = f"No sessions active {window}."
        if time_range != "all":
            text += " Pass time_range='all' to list older ones."
        return text
    total = page.get("total", len(sessions))
    offset = int(page.get("offset") or 0)
    first, last = offset + 1, offset + len(sessions)
    lines = [f"Sessions {first}-{last} of {total} active {window}, latest activity first:"]
    for record in sessions:
        parts = [
            _session_status(record),
            f"last active {_when(record.get('last_activity_at'))}",
            f"started {_when(record.get('started_at'))}",
            f"dataset {_dataset_label(record.get('dataset_id'), dataset_names)}",
        ]
        if record.get("agent_id"):
            parts.append(f"agent {record['agent_id']}")
        if record.get("error_count"):
            parts.append(f"{record['error_count']} errors")
        if record.get("owned_by_caller") is False:
            parts.append("read-only: another user's or agent's session")
        lines.append(f"- {record.get('session_id', '?')}: " + " · ".join(parts))
    if page.get("has_more"):
        lines.append(f"More sessions: call list_sessions with offset={last}.")
    return "\n".join(lines)


def format_session_detail(record: dict, dataset_names: dict[str, str] | None = None) -> str:
    """Render ``CogneeClient.get_session``'s record: header, turns, tool calls."""
    dataset_names = dataset_names or {}
    qas = [qa for qa in record.get("qas") or [] if isinstance(qa, dict)]
    traces = [step for step in record.get("traces") or [] if isinstance(step, dict)]
    header = [
        _session_status(record),
        f"dataset {_dataset_label(record.get('dataset_id'), dataset_names)}",
        f"started {_when(record.get('started_at'))}",
        f"last active {_when(record.get('last_activity_at'))}",
    ]
    counts = []
    if record.get("msg_count") is not None:
        counts.append(f"{record['msg_count']} turns")
    if record.get("tool_calls") is not None:
        counts.append(f"{record['tool_calls']} tool calls")
    if counts:
        header.append(", ".join(counts))
    lines = [f"Session '{record.get('session_id', '?')}': " + " · ".join(header)]
    if record.get("owned_by_caller") is False:
        lines.append(
            "Read-only: this session belongs to another user or agent, so it cannot be "
            "continued, rated or deleted from here."
        )
    if record.get("label"):
        lines.append(f"Label: {_clip(record['label'], 120)}")
    if not qas:
        lines.append("No question/answer turns stored yet.")
    else:
        lines.append(f"Latest {len(qas)} turns, oldest first:")
        for number, qa in enumerate(qas, start=1):
            meta = [f"qa_id={qa.get('qa_id', '?')}"]
            if qa.get("time"):
                meta.append(_when(qa["time"]))
            if qa.get("feedback_score") is not None:
                rating = f"feedback {qa['feedback_score']}/5"
                if qa.get("feedback_text"):
                    rating += f' "{_clip(qa["feedback_text"], 120)}"'
                meta.append(rating)
            lines.append(f"{number}. " + " · ".join(meta))
            lines.append(f"   Q: {_clip(qa.get('question'))}")
            lines.append(f"   A: {_clip(qa.get('answer'))}")
    if traces:
        lines.append(f"Latest {len(traces)} tool calls:")
        for step in traces:
            line = f"- {step.get('origin_function') or '?'}: {step.get('status') or '?'}"
            if step.get("time"):
                line += f" ({_when(step['time'])})"
            if step.get("error_message"):
                line += f" error: {_clip(step['error_message'], 160)}"
            lines.append(line)
    return "\n".join(lines)


def dataset_owned_by_caller(dataset: dict, caller_id: str | None) -> bool | None:
    """Classify a readable dataset using the owner ID supplied by the API or SDK."""
    owner_id = _get_field(dataset, "owner_id", "ownerId")
    if not caller_id or not owner_id:
        return None
    return str(owner_id) == caller_id


def format_dataset_list(datasets: list[dict], *, caller_id: str | None = None) -> str:
    """Distinguish owned and shared datasets without exposing the owners' IDs."""
    rows = [d for d in datasets or [] if isinstance(d, dict)]
    if not rows:
        return "No datasets yet. To create a new one, use create_dataset and pass its UUID to remember."
    rows.sort(key=lambda d: str(d.get("name") or ""))
    noun = "dataset" if len(rows) == 1 else "datasets"
    lines = [f"{len(rows)} {noun} you can read:"]
    for dataset in rows:
        line = f"- {dataset.get('name') or '?'} (id {dataset.get('id', '?')})"
        owned = dataset_owned_by_caller(dataset, caller_id)
        if owned is None:
            line += ", ownership unknown"
        else:
            line += ", owned by you" if owned else ", shared with you"
        if created_at := _get_field(dataset, "created_at", "createdAt"):
            line += f", created {_when(created_at)}"
        lines.append(line)
    lines.append(
        "Use dataset_ids with recall or code_search and dataset_id "
        "with remember. If the target is ambiguous, ask which UUID to use."
    )
    return "\n".join(lines)
