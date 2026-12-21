"""Dispatch CLI commands via the Cognee HTTP API instead of in-process.

When ``--api-url`` is set, this module intercepts the normal in-process
execution and forwards the command to a running API server.  This ensures
a single process owns all file-based database connections.
"""

from __future__ import annotations

import argparse
import json
import os

import cognee.cli.echo as fmt
from cognee.cli.api_client import CogneeApiClient, is_connection_error
from cognee.cli.config import AUTO_QUERY_TYPE
from cognee.cli.recall_output import print_recall_results

SUPPORTED_COMMANDS = {
    "add",
    "cognify",
    "search",
    "memify",
    "datasets",
    "delete",
    "remember",
    "recall",
    "improve",
    "forget",
    "cancel",
}


def can_dispatch(args: argparse.Namespace) -> bool:
    """Return True if the command should be dispatched via HTTP."""
    return bool(getattr(args, "api_url", None))


def dispatch(args: argparse.Namespace) -> None:
    """Execute the CLI command by forwarding it to the API server."""
    command = args.command
    user_id = getattr(args, "user_id", None)

    if getattr(args, "dry_run", False):
        raise RuntimeError(
            "--dry-run is not supported in --api-url mode. "
            "Run without --api-url to estimate locally without remote side effects."
        )

    if (
        getattr(args, "exclude", None)
        or getattr(args, "no_default_ignores", False)
        or getattr(args, "cogneeignore", None)
        or getattr(args, "cogneeignore_from", None)
    ):
        raise RuntimeError(
            "--exclude, --no-default-ignores and --cogneeignore are not supported in "
            "--api-url mode: the server walks directories with its own ignore rules."
        )

    # Build optional auth header so the server can identify the caller.
    headers: dict[str, str] = {}
    if user_id:
        headers["X-User-Id"] = user_id
        fmt.note(
            f"Passing --user-id {user_id} to the API server via X-User-Id header.  "
            f"The server must be configured to honour this header for isolation to work."
        )

    api_key = getattr(args, "api_key", None) or os.environ.get("COGNEE_API_KEY")
    api_token = getattr(args, "api_token", None) or os.environ.get("COGNEE_API_TOKEN")
    if api_key:
        headers["X-Api-Key"] = api_key
    elif api_token:
        headers["Authorization"] = f"Bearer {api_token}"

    with CogneeApiClient(args.api_url, headers=headers) as client:
        dispatchers = {
            "add": _dispatch_add,
            "cognify": _dispatch_cognify,
            "search": _dispatch_search,
            "memify": _dispatch_memify,
            "datasets": _dispatch_datasets,
            "delete": _dispatch_delete,
            "remember": _dispatch_remember,
            "recall": _dispatch_recall,
            "improve": _dispatch_improve,
            "forget": _dispatch_forget,
            "cancel": _dispatch_cancel,
        }

        handler = dispatchers.get(command)
        if handler is None:
            raise RuntimeError(
                f"Command '{command}' is not supported in --api-url mode "
                f"(supported: {', '.join(sorted(dispatchers))}).  "
                f"Run without --api-url to execute it locally."
            )

        # No pre-flight /health probe: it queried a DB-backed endpoint that can
        # hang or return 503 on an otherwise-reachable server (and sent no auth
        # headers), so it mis-reported healthy cloud tenants as "not running".
        # Run the real command and only translate genuine transport failures
        # into a friendly, URL-bearing message; HTTP status errors surface with
        # their real detail via _raise_for_status.
        try:
            handler(client, args)
        except Exception as exc:
            if is_connection_error(exc):
                raise RuntimeError(
                    f"Could not reach the Cognee API at {args.api_url}: {exc}\n"
                    f"Check the --api-url value and that the server is reachable "
                    f"(local server: uvicorn cognee.api.client:app --port 8000)."
                ) from exc
            raise


# -- individual dispatchers -----------------------------------------------


def _dispatch_add(client: CogneeApiClient, args: argparse.Namespace) -> None:
    fmt.echo(f"Adding {len(args.data)} item(s) to dataset '{args.dataset_name}'...")
    result = client.add(args.data, args.dataset_name)
    fmt.success(f"Successfully added data to dataset '{args.dataset_name}'")
    if result:
        fmt.echo(json.dumps(result, indent=2, default=str))


def _dispatch_cognify(client: CogneeApiClient, args: argparse.Namespace) -> None:
    datasets = args.datasets if args.datasets else None
    fmt.echo("Starting cognification...")
    result = client.cognify(
        datasets=datasets,
        run_in_background=getattr(args, "background", False),
        chunks_per_batch=getattr(args, "chunks_per_batch", None),
        data_per_batch=getattr(args, "data_per_batch", None),
        processing_mode=getattr(args, "processing_mode", None),
    )
    if getattr(args, "background", False):
        fmt.success("Cognification started in background!")
    else:
        fmt.success("Cognification completed successfully!")
    if result:
        fmt.echo(json.dumps(result, indent=2, default=str))


def _dispatch_search(client: CogneeApiClient, args: argparse.Namespace) -> None:
    fmt.echo(f"Searching for: '{args.query_text}'...")
    results = client.search(
        query=args.query_text,
        search_type=args.query_type,
        datasets=args.datasets,
        top_k=args.top_k,
    )

    output_format = getattr(args, "output_format", "pretty")
    if output_format == "json":
        fmt.echo(json.dumps(results, indent=2, default=str))
    elif not results:
        fmt.warning("No results found for your query.")
    else:
        fmt.echo(f"\nFound {len(results)} result(s):")
        fmt.echo("=" * 60)
        for i, result in enumerate(results, 1):
            fmt.echo(f"{fmt.bold(f'Result {i}:')} {result}")
            fmt.echo()


def _dispatch_memify(client: CogneeApiClient, args: argparse.Namespace) -> None:
    from cognee.cli.commands.memify_command import MEMIFY_CLI_DEPRECATION_MESSAGE

    # Same as the local command: nothing left to run, so the server is not called.
    fmt.warning(MEMIFY_CLI_DEPRECATION_MESSAGE)


def _dispatch_datasets(client: CogneeApiClient, args: argparse.Namespace) -> None:
    action = getattr(args, "datasets_action", None)
    if not action:
        fmt.error("No action specified.")
        return

    if action == "list":
        ds = client.datasets_list()
        if not ds:
            fmt.echo("No datasets found.")
            return
        fmt.echo(f"{'ID':<38} {'Name':<30} {'Created'}")
        fmt.echo("-" * 90)
        for d in ds:
            fmt.echo(f"{d['id']:<38} {d['name']:<30} {d.get('created_at', '')}")

    elif action == "create":
        result = client.datasets_create(args.name)
        fmt.success(f"Created dataset '{args.name}' ({result.get('id', '')})")

    elif action == "data":
        items = client.datasets_data(args.dataset_id)
        if not items:
            fmt.echo("No data items found.")
            return
        fmt.echo(f"{'ID':<38} {'Name':<30} {'Type':<15} {'Created'}")
        fmt.echo("-" * 110)
        for d in items:
            fmt.echo(
                f"{d['id']:<38} {d['name']:<30} {d.get('mime_type', ''):<15} {d.get('created_at', '')}"
            )

    elif action == "status":
        statuses = client.datasets_status(
            args.dataset_ids, pipelines=getattr(args, "pipelines", None)
        )
        if not statuses:
            fmt.echo("No status information available.")
            return
        for ds_id, pipeline_statuses in statuses.items():
            if isinstance(pipeline_statuses, dict):
                if not pipeline_statuses:
                    fmt.echo(f"{ds_id}: <no pipeline runs found>")
                    continue
                formatted = ", ".join(
                    f"{pipeline}={status}" for pipeline, status in pipeline_statuses.items()
                )
                fmt.echo(f"{ds_id}: {formatted}")
            else:
                fmt.echo(f"{ds_id}: {pipeline_statuses}")

    elif action == "graph":
        graph = client.datasets_graph(args.dataset_id)
        output = json.dumps(graph, indent=2, default=str)
        if getattr(args, "output", None):
            with open(args.output, "w") as f:
                f.write(output)
            fmt.success(f"Graph exported to {args.output}")
        else:
            fmt.echo(output)

    elif action == "delete":
        if not getattr(args, "force", False) and not fmt.confirm(
            f"Delete dataset {args.dataset_id}? This cannot be undone"
        ):
            fmt.echo("Cancelled.")
            return
        client.datasets_delete(args.dataset_id)
        fmt.success(f"Dataset {args.dataset_id} deleted.")


def _dispatch_delete(client: CogneeApiClient, args: argparse.Namespace) -> None:
    if getattr(args, "all", False):
        if not getattr(args, "force", False) and not fmt.confirm("Delete ALL data?"):
            fmt.echo("Cancelled.")
            return
        client.datasets_delete_all()
        fmt.success("All data deleted.")
    elif getattr(args, "dataset_name", None):
        # Resolve dataset name → ID via the list endpoint, then delete
        ds = client.datasets_list()
        match = [d for d in ds if d["name"] == args.dataset_name]
        if not match:
            fmt.error(f"No dataset found with name '{args.dataset_name}'.")
            return
        if not getattr(args, "force", False) and not fmt.confirm(
            f"Delete dataset '{args.dataset_name}'?"
        ):
            fmt.echo("Cancelled.")
            return
        client.datasets_delete(match[0]["id"])
        fmt.success(f"Dataset '{args.dataset_name}' deleted.")
    else:
        fmt.error("Specify --dataset-name or --all for deletion.")


def _dispatch_remember(client: CogneeApiClient, args: argparse.Namespace) -> None:
    fmt.echo(f"Remembering {len(args.data)} item(s) in dataset '{args.dataset_name}'...")
    if getattr(args, "chunker", None) is not None:
        fmt.warning(
            f"--chunker={args.chunker} is ignored in --api-url mode; "
            f"the server selects the chunker."
        )
    result = client.remember(
        data_items=args.data,
        dataset_name=args.dataset_name,
        chunk_size=getattr(args, "chunk_size", None),
        chunks_per_batch=getattr(args, "chunks_per_batch", None),
        data_per_batch=getattr(args, "data_per_batch", None),
        processing_mode=getattr(args, "processing_mode", None),
        run_in_background=getattr(args, "background", False),
    )
    if getattr(args, "background", False):
        fmt.success("Data ingested and cognification started in background!")
    else:
        fmt.success("Data ingested and knowledge graph built successfully!")
    if isinstance(result, dict):
        for key in ("dataset_id", "items_processed", "content_hash", "elapsed_seconds"):
            value = result.get(key)
            if value is not None:
                fmt.echo(f"  {key}: {value}")


def _dispatch_recall(client: CogneeApiClient, args: argparse.Namespace) -> None:
    # Same normalization as the in-process lane, applied before anything reads
    # it: `-d` with no names parses to [], which the server would resolve and
    # pin rather than leave unscoped. See recall_command.py.
    args.datasets = args.datasets or None

    # Session-only mode: -s without -d and without explicit -t. Mirrors the
    # local recall_command behaviour so --api-url users get the same UX.
    session_only = args.session_id is not None and not args.datasets and args.query_type is None
    # No -t means "let the server route"; the label is refined from the results.
    effective_query_type = args.query_type or AUTO_QUERY_TYPE

    if session_only:
        fmt.echo(f"Searching session '{args.session_id}': '{args.query_text}'")
    else:
        datasets_msg = f" in datasets {args.datasets}" if args.datasets else " across all datasets"
        fmt.echo(f"Recalling: '{args.query_text}' (type: {effective_query_type}){datasets_msg}")

    results = client.recall(
        query=args.query_text,
        search_type=args.query_type,
        datasets=args.datasets,
        top_k=args.top_k,
        system_prompt=getattr(args, "system_prompt", None),
        session_id=args.session_id,
    )

    output_format = getattr(args, "output_format", "pretty")
    if output_format == "json":
        fmt.echo(json.dumps(results, indent=2, default=str))
        return
    if output_format == "simple":
        for i, result in enumerate(results, 1):
            fmt.echo(f"{i}. {result}")
        return

    if not results:
        fmt.warning("No results found for your query.")
        return

    print_recall_results(results, effective_query_type)


def _dispatch_improve(client: CogneeApiClient, args: argparse.Namespace) -> None:
    from cognee.cli.commands.improve_command import print_improve_result

    dataset = args.dataset_id or args.dataset_name
    if getattr(args, "node_name", None) is not None:
        fmt.warning("--node-name is deprecated and ignored.")
    fmt.echo(f"Improving knowledge graph for dataset '{dataset}'...")
    result = client.improve(
        dataset_name=args.dataset_name if not args.dataset_id else None,
        dataset_id=args.dataset_id,
        session_ids=getattr(args, "session_ids", None),
        run_in_background=getattr(args, "background", False),
        build_global_context_index=getattr(args, "build_global_context_index", False),
        build_truth_subspace=getattr(args, "build_truth_subspace", False),
        review_conflicts=getattr(args, "review_conflicts", None),
        feedback_alpha=getattr(args, "feedback_alpha", None),
    )
    if isinstance(result, dict) and "stages" in result:
        # The server returned an ImproveResult: same per-stage lines as
        # in-process. "started in background" only when the run is actually
        # running — a lost lock claim comes back finished with every stage
        # skipped, and must print as skipped, not started (the local path
        # makes the same status check).
        still_running = getattr(args, "background", False) and result.get("status") == "running"
        print_improve_result(result, background=still_running)
        return
    if getattr(args, "background", False):
        fmt.success("Improvement started in background!")
    else:
        fmt.success("Knowledge graph improved successfully!")
    if result:
        # An older server returns the legacy memify run mapping.
        fmt.echo(json.dumps(result, indent=2, default=str))


def _dispatch_forget(client: CogneeApiClient, args: argparse.Namespace) -> None:
    everything = getattr(args, "everything", False)
    # ForgetCommand's own flag is --dataset (-> args.dataset), not --dataset-name;
    # reading dataset_name here always returned None, silently dropping --dataset
    # in --api-url mode.
    dataset = getattr(args, "dataset", None)
    dataset_id = getattr(args, "dataset_id", None)
    data_id = getattr(args, "data_id", None)
    memory_only = getattr(args, "memory_only", False)
    if dataset and dataset_id:
        fmt.error("Provide either --dataset or --dataset-id, not both.")
        return
    if not everything and not dataset and not dataset_id and not data_id:
        fmt.error("Specify --dataset or --dataset-id, --data-id with dataset, or --everything.")
        return
    if data_id and not dataset and not dataset_id:
        fmt.error("Specify --dataset or --dataset-id when using --data-id.")
        return
    if everything and memory_only:
        fmt.error(
            "--memory-only has no effect with --everything: everything deletes all "
            "datasets and data outright. Specify --dataset or --dataset-id with "
            "--memory-only instead."
        )
        return
    result = client.forget(
        dataset=dataset,
        dataset_id=dataset_id,
        data_id=data_id,
        everything=everything,
        memory_only=memory_only,
    )
    fmt.success(f"Done: {result}")


def _dispatch_cancel(client: CogneeApiClient, args: argparse.Namespace) -> None:
    dataset = getattr(args, "dataset", None)
    dataset_id = getattr(args, "dataset_id", None)
    if bool(dataset) == bool(dataset_id):
        raise RuntimeError("Specify exactly one of --dataset or --dataset-id.")
    if dataset:
        matches = [ds["id"] for ds in client.datasets_list() if ds.get("name") == dataset]
        if len(matches) != 1:
            raise RuntimeError(
                f"Dataset '{dataset}' matched {len(matches)} datasets; use --dataset-id."
            )
        dataset_id = matches[0]
    result = client.cancel_cognify(dataset_id)
    fmt.success(
        f"Cancel requested for cognify run {result['pipeline_run_id']} on dataset "
        f"{result['dataset_id']}. The run closes once it has rolled back its unfinished items; "
        "follow it with `cognee-cli datasets status`."
    )
