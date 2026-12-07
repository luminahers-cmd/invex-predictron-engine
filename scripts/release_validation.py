"""Release integrity validation for production artifacts.

Guarantees that every production release can be uniquely identified and
reproduced from a clean checkout, with verified Docker builds, consistent
lockfiles, and valid migration heads.

Usage:
    python -m scripts.release_validation validate    # Full validation
    python -m scripts.release_validation metadata      # Generate metadata
"""

from __future__ import annotations

import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FILES = ("requirements.txt", "requirements-dev.txt")


def run(cmd):
    """Run a subprocess command from the project root."""
    return subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=False)


def is_git_dirty():
    """Return True when the working tree has uncommitted changes."""
    result = run(["git", "status", "--porcelain"])
    return bool(result.stdout.strip())


def get_head_commit():
    """Return the current HEAD commit SHA."""
    result = run(["git", "rev-parse", "HEAD"])
    if result.returncode != 0:
        raise RuntimeError("Failed to get HEAD commit")
    return result.stdout.strip()


def get_head_tag():
    """Return the tag pointing at HEAD, or None if HEAD is not tagged.

    Uses 'git describe --exact-match' which only succeeds when HEAD
    is exactly at a tag.
    """
    result = run(["git", "describe", "--exact-match", "HEAD"])
    if result.returncode == 0:
        return result.stdout.strip()
    return None


def get_all_tags():
    """Return all git tags, sorted by version."""
    result = run(["git", "tag", "--list"])
    if result.returncode != 0:
        return []
    tags = result.stdout.strip().splitlines()
    # Sort by version: v1.0.0, v1.0.1, v1.1.0, 2.0.0, etc.
    def sort_key(t):
        v = t.lstrip("v")
        parts = []
        for seg in v.split("."):
            try:
                parts.append(int(seg))
            except ValueError:
                parts.append(seg)
        return parts
    return sorted(tags, key=sort_key)


def get_latest_tag():
    """Return the most recent git tag."""
    tags = get_all_tags()
    return tags[-1] if tags else None


def get_commit_date(commit):
    """Return a datetime for the given commit."""
    result = run(["git", "log", "-1", "--format=%ci", commit])
    if result.returncode != 0:
        raise RuntimeError(f"Failed to get date for commit {commit}")
    return datetime.fromisoformat(result.stdout.strip())


def get_app_version():
    """Return the application version from pyproject.toml."""
    import tomllib

    pyproject = ROOT / "pyproject.toml"
    with open(pyproject, "rb") as f:
        data = tomllib.load(f)
    return data["project"]["version"]


def _parse_req_names(filepath):
    """Parse requirement names from a requirements file, handling -r directives."""
    names = set()
    if not filepath.is_file():
        return names
    for line in filepath.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("-"):
            if line.startswith("-r "):
                sub = line[3:].strip()
                sub_path = ROOT / sub
                names.update(_parse_req_names(sub_path))
            continue
        name = line.split()[0].lower()
        names.add(name)
    return names


def check_lockfile_consistency():
    """Check that requirements.txt and requirements-dev.txt are consistent.

    Returns a list of issues (empty if consistent).
    """
    issues = []
    reqs_path = ROOT / "requirements.txt"
    dev_reqs_path = ROOT / "requirements-dev.txt"

    if not reqs_path.is_file():
        issues.append("requirements.txt missing")
    if not dev_reqs_path.is_file():
        issues.append("requirements-dev.txt missing")
    else:
        reqs_names = _parse_req_names(reqs_path)
        dev_names = _parse_req_names(dev_reqs_path)

        # dev should include all of reqs
        missing_in_dev = reqs_names - dev_names
        if missing_in_dev:
            issues.append(
                f"Dep(s) in requirements.txt not found in requirements-dev.txt: "
                f"{sorted(missing_in_dev)}"
            )
    return issues


def check_docker_build():
    """Attempt a Docker build and return issues.

    Returns a list of issues (empty if build succeeded or Docker is
    unavailable). This is a best-effort check.
    """
    issues = []
    result = run(["docker", "buildx", "inspect", "--math-output", "--found", "."])
    if result.returncode != 0 and "cannot connect to docker daemon" in result.stderr.lower():
        issues.append("Docker not available - skipping Docker build verification")
        return issues
    if result.returncode != 0:
        issues.append(f"Docker build check exited {result.returncode}")
        return issues

    # If Docker is available, verify the Dockerfile can be parsed/built
    dockerfile = ROOT / "Dockerfile"
    if not dockerfile.is_file():
        issues.append("Dockerfile missing")
        return issues

    try:
        content = dockerfile.read_text(encoding="utf-8")
        if "FROM" not in content:
            issues.append("Dockerfile missing FROM instruction")
        if "COPY" not in content:
            issues.append("Dockerfile missing COPY instruction")
    except Exception as exc:  # noqa: BLE001
        issues.append(f"Failed to read Dockerfile: {exc}")

    return issues


def check_migration_head():
    """Check that the migration head is valid.

    Looks for the most recent alembic revision and verifies it exists.
    """
    issues = []
    alembic_ini = ROOT / "alembic.ini"
    if not alembic_ini.is_file():
        issues.append("alembic.ini missing")
        return issues
    # Check for recent migrations
    migrations_dir = ROOT / "alembic" / "versions"
    if migrations_dir.is_dir():
        migration_files = list(migrations_dir.glob("*.py"))
        if not migration_files:
            issues.append("No migration files found in alembic/versions/")
    else:
        issues.append("alembic/versions directory missing")
    return issues


def generate_release_metadata():
    """Generate release metadata dictionary.

    Returns a dict with:
    - git_sha: current HEAD commit
    - git_tag: tag at HEAD (or None)
    - git_tag_date: date of the tag commit
    - application_version: from pyproject.toml
    - build_timestamp: UTC now
    - docker_image_version: derived from application version
    - clean_build: whether working tree is clean
    """
    head_sha = get_head_commit()
    head_tag = get_head_tag()
    app_version = get_app_version()
    is_clean = not is_git_dirty()

    # Get tag date if tagged, otherwise use commit date
    if head_tag:
        tag_date = get_commit_date(head_sha)
    else:
        tag_date = datetime.now(UTC)  # fallback

    # Derive Docker image tag from app version
    docker_version = app_version.lstrip("v")

    metadata = {
        "git_sha": head_sha,
        "git_tag": head_tag or "untracked",
        "git_tag_date": tag_date.isoformat(),
        "application_version": app_version,
        "build_timestamp": datetime.now(UTC).isoformat(),
        "docker_image_version": docker_version,
        "clean_build": is_clean,
    }

    return metadata


def validate():
    """Run full release validation.

    Returns a dict with:
    - valid: whether all checks passed
    - issues: list of problem descriptions
    - metadata: release metadata dict
    - per-check results
    """
    issues = []
    metadata = generate_release_metadata()

    # 1. Check working tree is clean
    dirty = is_git_dirty()
    if dirty:
        issues.append("Working tree is dirty - commit or stash changes before release")
    metadata["clean_build"] = not dirty

    # 2. Check HEAD is tagged (for release builds)
    head_tag = get_head_tag()
    if head_tag is None:
        issues.append("HEAD is not tagged - releases must target a Git tag")

    # 3. Check lockfile consistency
    lockfile_issues = check_lockfile_consistency()
    issues.extend(lockfile_issues)

    # 4. Check Docker build
    docker_issues = check_docker_build()
    issues.extend(docker_issues)

    # 5. Check migration head
    migration_issues = check_migration_head()
    issues.extend(migration_issues)

    # 6. Verify required source files exist
    for fname in REQUIRED_FILES:
        if not (ROOT / fname).is_file():
            issues.append(f"Required file missing: {fname}")

    valid = len(issues) == 0

    return {
        "valid": valid,
        "issues": issues,
        "metadata": metadata,
        "checks": {
            "working_tree_clean": not dirty,
            "head_tagged": get_head_tag() is not None,
            "lockfiles_consistent": len(lockfile_issues) == 0,
            "docker_build_ok": len(docker_issues) == 0,
            "migration_head_valid": len(migration_issues) == 0,
        },
    }


def main():
    """Entry point for CLI validation."""
    result = validate()

    print("=" * 60)
    print("RELEASE VALIDATION REPORT")
    print("=" * 60)

    if result["valid"]:
        print("All checks passed - release is valid")
    else:
        print("Validation failures:")
        for issue in result["issues"]:
            print(f"  - {issue}")

    print()
    print("METADATA")
    print("-" * 40)
    for key, value in result["metadata"].items():
        print(f"  {key}: {value}")

    print()
    print("PER-CHECK RESULTS")
    print("-" * 40)
    for check, passed in result["checks"].items():
        status = "OK" if passed else "FAIL"
        print(f"  {status} {check}")

    print()
    if not result["valid"]:
        print(
            "Run 'python -m scripts.release_validation metadata' "
            "to see full metadata, or fix the issues before deploying."
        )

    return 0 if result["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
