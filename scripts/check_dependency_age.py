"""Check every artifact in the SDK release lock before installing it (Python 3.11+)."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

MINIMUM_AGE = timedelta(days=2)


def check_dependency_age(packages: list[dict], now: datetime) -> int:
    """Return the verified file count, rejecting unverified or too recent uploads."""
    cutoff = now - MINIMUM_AGE
    count = 0
    for package in packages:
        source = package["source"]
        if package["name"] == "cognee" and source == {"editable": "."}:
            continue
        label = f"{package['name']}=={package['version']}"
        if source != {"registry": "https://pypi.org/simple"}:
            raise ValueError(f"{label} has no verifiable PyPI source")
        files = list(package.get("wheels", []))
        if "sdist" in package:
            files.append(package["sdist"])
        if not files:
            raise ValueError(f"{label} has no locked files")
        for file in files:
            stamp = file.get("upload-time")
            if not stamp:
                raise ValueError(f"{label} is missing an upload time")
            uploaded = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
            if uploaded.tzinfo is None or uploaded > cutoff:
                raise ValueError(f"{label} uploaded at {stamp}, expected at or before {cutoff}")
            count += 1
    if not count:
        raise ValueError("No PyPI files found in the lockfile")
    return count


if __name__ == "__main__":
    import tomllib

    with (Path(__file__).resolve().parents[1] / "uv.lock").open("rb") as lockfile:
        lock = tomllib.load(lockfile)
    count = check_dependency_age(lock["package"], datetime.now(timezone.utc))
    print(f"Verified {count} PyPI files aged at least {MINIMUM_AGE.days} days.")
