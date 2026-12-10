"""Translate ``DATABASE_CONNECT_ARGS`` for PostgreSQL staging (dlt sync + asyncpg readback)."""

from __future__ import annotations

import ssl
from collections.abc import Mapping, Sequence
from typing import Any

_VALID_SSLMODES = frozenset({"disable", "allow", "prefer", "require", "verify-ca", "verify-full"})
_LIBPQ_TLS_KEYS = ("sslrootcert", "sslcert", "sslkey", "sslcrl", "sslpassword")
_ASYNCPG_ONLY_KEYS = frozenset(
    {
        "command_timeout",
        "server_settings",
        "statement_cache_size",
        "max_cached_statement_lifetime",
        "max_cacheable_statement_size",
        "prepared_statement_cache_size",
        "prepared_statement_name_func",
        "timeout",
    }
)


def _to_dict(connect_args: Mapping[str, Any] | Sequence[tuple[str, Any]] | None) -> dict[str, Any]:
    if not connect_args:
        return {}
    return dict(connect_args)


def _normalize_sslmode(value: Any, *, key_name: str) -> str:
    if isinstance(value, bool):
        return "require" if value else "disable"
    if isinstance(value, str):
        mode = value.strip().lower()
        if mode in _VALID_SSLMODES:
            return mode
        raise ValueError(f"Unsupported PostgreSQL {key_name} value: {value!r}")
    raise ValueError(
        f"Unsupported PostgreSQL {key_name} type {type(value).__name__}: expected str or bool"
    )


def _resolve_sslmode(args: dict[str, Any]) -> str | None:
    has_ssl = "ssl" in args and args["ssl"] is not None
    has_sslmode = "sslmode" in args and args["sslmode"] is not None

    if not has_ssl and not has_sslmode:
        return None

    ssl_mode = _normalize_sslmode(args["ssl"], key_name="ssl") if has_ssl else None
    libpq_mode = _normalize_sslmode(args["sslmode"], key_name="sslmode") if has_sslmode else None

    if ssl_mode is not None and libpq_mode is not None and ssl_mode != libpq_mode:
        raise ValueError(
            f"Conflicting PostgreSQL TLS settings: ssl={args['ssl']!r} vs sslmode={args['sslmode']!r}"
        )
    return ssl_mode if ssl_mode is not None else libpq_mode


def dlt_postgres_query_args(
    database_connect_args: Mapping[str, Any] | Sequence[tuple[str, Any]] | None,
) -> dict[str, str]:
    """Translate ``DATABASE_CONNECT_ARGS`` to libpq URL query params for dlt's SQLAlchemy backend.

    Translates ``ssl`` -> ``sslmode``, forwards libpq TLS parameters, drops asyncpg-only
    options such as ``command_timeout``, and fails explicitly on conflicting or
    untranslatable TLS settings instead of weakening verification.
    """
    args = _to_dict(database_connect_args)
    if not args:
        return {}

    query: dict[str, str] = {}
    if "ssl" in args and isinstance(args["ssl"], ssl.SSLContext):
        raise ValueError(
            "Cannot translate an ssl.SSLContext object for synchronous PostgreSQL dlt staging; "
            "configure string ssl/sslmode and sslrootcert/sslcert/sslkey instead."
        )

    sslmode = _resolve_sslmode(args)
    if sslmode is not None:
        query["sslmode"] = sslmode

    if args.get("direct_tls"):
        raise ValueError(
            "Unsupported asyncpg-only 'direct_tls' option for synchronous PostgreSQL dlt staging."
        )

    for key in _LIBPQ_TLS_KEYS:
        if key in args and args[key] is not None:
            val = args[key]
            if not isinstance(val, str):
                raise ValueError(f"PostgreSQL '{key}' must be a string path, got {type(val).__name__}")
            query[key] = val

    if "sslkey" in query and "sslcert" not in query:
        raise ValueError("PostgreSQL 'sslkey' requires 'sslcert'")

    if sslmode == "disable" and any(k in query for k in _LIBPQ_TLS_KEYS):
        raise ValueError("Conflicting PostgreSQL TLS settings: sslmode='disable' with certificate options")

    for key, val in args.items():
        if key in _ASYNCPG_ONLY_KEYS or key in {"ssl", "sslmode", "direct_tls", *_LIBPQ_TLS_KEYS}:
            continue
        if isinstance(val, bool):
            query[key] = "true" if val else "false"
        elif isinstance(val, (str, int, float)):
            query[key] = str(val)

    return query


def _build_ssl_context(
    sslmode: str,
    *,
    sslrootcert: str | None,
    sslcert: str | None,
    sslkey: str | None,
    sslcrl: str | None = None,
    sslpassword: str | None = None,
) -> ssl.SSLContext:
    if sslmode in {"disable", "allow", "prefer"}:
        raise ValueError(
            f"Conflicting PostgreSQL TLS settings: sslmode={sslmode!r} cannot be combined with "
            "certificate paths for asyncpg"
        )
    if sslkey and not sslcert:
        raise ValueError("PostgreSQL 'sslkey' requires 'sslcert'")
    if sslpassword and not sslcert:
        raise ValueError("PostgreSQL 'sslpassword' requires 'sslcert'")

    ctx = ssl.create_default_context(cafile=sslrootcert)
    if sslmode == "require" and not sslrootcert:
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
    elif sslmode in {"require", "verify-ca"}:
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_REQUIRED
    else:  # verify-full
        ctx.check_hostname = True
        ctx.verify_mode = ssl.CERT_REQUIRED
    if sslcrl:
        ctx.load_verify_locations(cafile=sslcrl)
        ctx.verify_flags |= ssl.VERIFY_CRL_CHECK_LEAF
    if sslcert:
        ctx.load_cert_chain(certfile=sslcert, keyfile=sslkey, password=sslpassword)
    return ctx


def asyncpg_connect_args(
    database_connect_args: Mapping[str, Any] | Sequence[tuple[str, Any]] | None,
) -> dict[str, Any]:
    """Return ``connect_args`` for ``create_async_engine('postgresql+asyncpg://...')``."""
    args = _to_dict(database_connect_args)
    if not args:
        return {}

    out = dict(args)
    ssl_val = out.get("ssl")
    sslmode_val = out.pop("sslmode", None)

    if isinstance(ssl_val, ssl.SSLContext):
        if sslmode_val is not None:
            raise ValueError("Conflicting PostgreSQL TLS settings: both ssl.SSLContext and sslmode set")
    elif ssl_val is not None or sslmode_val is not None:
        resolved = _resolve_sslmode(args)
        if resolved is not None:
            out["ssl"] = resolved

    sslrootcert = out.pop("sslrootcert", None)
    sslcert = out.pop("sslcert", None)
    sslkey = out.pop("sslkey", None)
    sslcrl = out.pop("sslcrl", None)
    sslpassword = out.pop("sslpassword", None)

    if any(p is not None for p in (sslrootcert, sslcert, sslkey, sslcrl, sslpassword)):
        if isinstance(out.get("ssl"), ssl.SSLContext):
            raise ValueError("Conflicting PostgreSQL TLS settings: SSLContext with sslrootcert/sslcert")
        mode = out.get("ssl")
        if not isinstance(mode, str):
            mode = "verify-full" if sslrootcert else "require"
        out["ssl"] = _build_ssl_context(
            mode,
            sslrootcert=sslrootcert,
            sslcert=sslcert,
            sslkey=sslkey,
            sslcrl=sslcrl,
            sslpassword=sslpassword,
        )

    return out
