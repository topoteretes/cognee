#!/usr/bin/env bash
# Prepare macOS environment variables required to build psycopg2 from source
# when using `uv sync --all-extras` in this repository.


if [[ "${OSTYPE:-}" != darwin* ]]; then
  echo "This helper is for macOS only. Current OSTYPE: ${OSTYPE:-unknown}"
  return 0 2>/dev/null || exit 0
fi

if ! command -v brew >/dev/null 2>&1; then
  echo "Homebrew is required. Install from https://brew.sh first."
  return 1 2>/dev/null || exit 1
fi

brew install libpq openssl@3 readline

libpq_prefix="$(brew --prefix libpq)"
openssl_prefix="$(brew --prefix openssl@3)"
readline_prefix="$(brew --prefix readline)"

export PATH="${libpq_prefix}/bin:${PATH}"
export PG_CONFIG="${libpq_prefix}/bin/pg_config"

# Preserve any existing flags while prepending the required library/include paths.
export LDFLAGS="-L${openssl_prefix}/lib -L${libpq_prefix}/lib -L${readline_prefix}/lib ${LDFLAGS:-}"
export CPPFLAGS="-I${openssl_prefix}/include -I${libpq_prefix}/include -I${readline_prefix}/include ${CPPFLAGS:-}"
export PKG_CONFIG_PATH="${openssl_prefix}/lib/pkgconfig:${libpq_prefix}/lib/pkgconfig:${readline_prefix}/lib/pkgconfig${PKG_CONFIG_PATH:+:${PKG_CONFIG_PATH}}"

if ! command -v pg_config >/dev/null 2>&1; then
  echo "pg_config is still not on PATH after setup."
  return 1 2>/dev/null || exit 1
fi

echo "Configured psycopg2 build environment for macOS:"
echo "  PG_CONFIG=${PG_CONFIG}"
echo "  pg_config version: $(pg_config --version)"
