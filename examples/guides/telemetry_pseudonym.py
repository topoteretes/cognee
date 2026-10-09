"""Generate telemetry pseudonyms locally for incident triage.

This helper shows how to convert a sensitive value into the exact pseudonym
format used by telemetry (`hmac:<32 hex>`). Operators can use it to match a
known dataset name or filename against telemetry records without storing a
reverse map.

Run:
  uv run python examples/guides/telemetry_pseudonym.py
"""

import cognee


def main() -> None:
    sensitive_value = "Q3_layoff_plan_FINAL.docx"
    pseudonym = cognee.telemetry_pseudonym(sensitive_value)

    print(f"value: {sensitive_value}")
    print(f"telemetry pseudonym: {pseudonym}")


if __name__ == "__main__":
    main()
