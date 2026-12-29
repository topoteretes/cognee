"""A string column whose values stay out of database errors and logs."""

from sqlalchemy import String, TypeDecorator


class _RedactedStr(str):
    """The real string for the driver, ``[redacted]`` for anything that prints its repr."""

    def __repr__(self) -> str:
        return "'[redacted]'"


class SecretString(TypeDecorator):
    """``String`` for secrets such as API keys.

    SQLAlchemy prints the repr of every bound value in its errors, so a failed
    statement would otherwise put the secret in the log. The column's database
    type is unchanged, and values read back are plain strings.
    """

    impl = String
    cache_ok = True

    def process_bind_param(self, value, dialect):
        return None if value is None else _RedactedStr(value)
