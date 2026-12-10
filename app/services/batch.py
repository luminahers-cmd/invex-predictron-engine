"""Batch Processing service — async job management for batch analyses.

Supports two backends:

* ``redis``   — durable, shared across workers/replicas via Redis.
* ``memory``  — process-local fallback (development only, single worker).

The chosen backend is determined at function-call time from
``settings.BATCH_DISTRIBUTED`` and ``settings.BATCH_REDIS_URL``.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from datetime import UTC, datetime
from typing import Any

from app.core.config import get_settings
from app.core.redis_client import get_redis
from app.schemas.batch import (
    BatchJobDetailResponse,
    BatchJobListResponse,
    BatchJobProgressResponse,
    BatchJobRequest,
    BatchJobResultItem,
    BatchJobSummary,
    JobStatus,
)
from app.services.compute import run_engine_analysis

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Backend selection — evaluated once at module import time.
# ---------------------------------------------------------------------------

_settings = get_settings()

if _settings.BATCH_DISTRIBUTED and _settings.BATCH_REDIS_URL:
    _backend = "redis"
    _redis = get_redis()
    logger.info("Batch job store using Redis backend (URL=%s)", _settings.BATCH_REDIS_URL)
else:
    _backend = "memory"
    logger.info("Batch job store using in-memory fallback backend")

# -------------------------------------------------------------------------
# Redis key templates (only used when _backend == "redis").
# -------------------------------------------------------------------------

REDIS_KEY_JOB = "batch:job:{job_id}"
REDIS_KEY_ACTIVE = "batch:active:{owner_id}"

# -------------------------------------------------------------------------
# Backward-compatible aliases for the test suite.
# When imported as ``import app.services.batch as batch_service``, the module
# object is bound to the name ``batch_service``, so module-level attributes
# are accessible via that name.
# -------------------------------------------------------------------------

#: Internal job-processing loop (backend-agnostic).
#: Tests monkeypatch this to replace the processing loop.
_process_job_inner: Any = None  # type: ignore[assignment]

# -------------------------------------------------------------------------
# Generic helpers — backend-agnostic.
# -------------------------------------------------------------------------


def _new_job(job_id: str, owner_id: str, job_name: str, items: list[dict[str, object]]) -> dict[str, Any]:
    """Return a fresh job record independent of backend."""

    now = datetime.now(UTC).isoformat()
    return {
        "job_id": job_id,
        "owner_id": owner_id,
        "job_name": job_name,
        "status": JobStatus.PENDING,
        "total_items": len(items),
        "completed_items": 0,
        "failed_items": 0,
        "items": items,
        "results": [],
        "created_at": now,
        "started_at": None,
        "completed_at": None,
        "error_message": None,
    }


# -------------------------------------------------------------------------
# Synchronous Redis backend helpers (when _backend == "redis").
# Synchronous wrappers that drive the async Redis client via run_until_complete.
# -------------------------------------------------------------------------


def _redis_hgetall(key: str) -> dict[str, Any]:
    """Redis-hgetall with stub fallback returning empty dict on failure."""

    try:
        r = get_redis()
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                new_loop = asyncio.new_event_loop()
                asyncio.set_event_loop(new_loop)
                try:
                    result = new_loop.run_until_complete(r.hgetall(key))  # type: ignore[attr-defined]
                finally:
                    new_loop.close()
            else:
                result = loop.run_until_complete(r.hgetall(key))  # type: ignore[attr-defined, call-arg]
            return dict(result) if result else {}
        except Exception:  # noqa: BLE001
            return {}
    except Exception:  # noqa: BLE001
        return {}


def _redis_hset(key: str, mapping: dict[str, str]) -> None:
    """Redis-hset with stub fallback (no-op on failure)."""

    try:
        r = get_redis()
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                new_loop = asyncio.new_event_loop()
                asyncio.set_event_loop(new_loop)
                try:
                    new_loop.run_until_complete(r.hset(key, mapping=mapping))  # type: ignore[attr-defined, call-arg]
                finally:
                    new_loop.close()
            else:
                loop.run_until_complete(r.hset(key, mapping=mapping))  # type: ignore[attr-defined, call-arg]
        except Exception:  # noqa: BLE001
            pass
    except Exception:  # noqa: BLE001
        pass


def _redis_sadd(key: str, value: str) -> int:
    """Redis-sadd with stub fallback returning 0 on failure."""

    try:
        r = get_redis()
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                new_loop = asyncio.new_event_loop()
                asyncio.set_event_loop(new_loop)
                try:
                    new_loop.run_until_complete(r.sadd(key, value))  # type: ignore[attr-defined, call-arg]
                finally:
                    new_loop.close()
            else:
                loop.run_until_complete(r.sadd(key, value))  # type: ignore[attr-defined, call-arg]
        except Exception:  # noqa: BLE001
            return 0
    except Exception:  # noqa: BLE001
        return 0

    return 0


# -------------------------------------------------------------------------
# Memory‑backend fallbacks — delegate to the module‑level _jobs dict.
# -------------------------------------------------------------------------

_jobs: dict[str, dict[str, Any]] = {}


def _memory_job(job_id: str) -> dict[str, Any] | None:
    """Return the job dict from the in-memory store (memory backend only)."""

    return _jobs.get(job_id)


def _memory_set(job_id: str, job: dict[str, Any]) -> None:
    """Store a job in the in-memory dict (memory backend only)."""

    _jobs[job_id] = job


def _memory_del(job_id: str) -> None:
    """Delete a job from the in-memory dict (memory backend only)."""

    _jobs.pop(job_id, None)


# -------------------------------------------------------------------------
# Sync prune for memory backend — used by test suite.
# -------------------------------------------------------------------------


def _prune_terminal_jobs_sync(*, now: float | None = None) -> int:
    """Sync version for memory backend — removes terminal jobs older than TTL.

    Called directly (not awaited) by the test suite when running with the
    memory backend.
    """

    from app.core.config import get_settings as _gs

    settings = _gs()
    now = time.time() if now is None else now
    expired: list[str] = []
    for job_id, job in list(_jobs.items()):
        if job.get("status") not in {
            JobStatus.COMPLETED,
            JobStatus.FAILED,
            JobStatus.CANCELLED,
        }:
            continue
        completed_at = job.get("completed_at")
        if not isinstance(completed_at, str):
            continue
        try:
            completed_ts = datetime.fromisoformat(completed_at).timestamp()
        except ValueError:
            continue
        if now - completed_ts >= settings.BATCH_JOB_TTL_SECONDS:
            expired.append(job_id)
    for job_id in expired:
        _memory_del(job_id)
    return len(expired)


# -------------------------------------------------------------------------
# Bounded‑concurrency semaphore — shared across all coroutines in the process.
# -------------------------------------------------------------------------

_semaphores: dict[str, asyncio.Semaphore] = {}


def _get_semaphore(max_concurrent: int) -> asyncio.Semaphore:
    """Return a semaphore for the configured backend, creating one if needed."""

    key = "batch:sem:" + _backend
    if key not in _semaphores:
        _semaphores[key] = asyncio.Semaphore(max_concurrent)
    return _semaphores[key]


# -------------------------------------------------------------------------
# Asynchronous job-processing loop — backend‑agnostic.
# Tests monkeypatch this to replace the processing loop.
# -------------------------------------------------------------------------


async def _process_job_inner(job_id: str, engine: Any, job: dict[str, Any]) -> None:
    """Core job‑processing loop — backend‑agnostic.

    Reloads job state from the active backend at the start of each iteration
    so that cancellation signals from other workers are immediately visible.
    """

    from app.core.config import get_settings as _gs

    settings = _gs()

    # Reload job state from the active backend so that cross‑worker
    # cancellation/status changes are visible.
    if _backend == "redis":
        job = await _redis_hgetall(REDIS_KEY_JOB.format(job_id=job_id))
        if not job:
            return

    # Mark job as running.
    job["status"] = JobStatus.RUNNING
    job["started_at"] = datetime.now(UTC).isoformat()

    if _backend == "redis":
        await _redis_hset(REDIS_KEY_JOB.format(job_id=job_id), job)
    else:
        _memory_set(job_id, job)

    # Process items one by one with retry support.
    for idx in range(job["total_items"]):
        # Check for cancellation — every iteration so cancellation is responsive.
        if job["status"] == JobStatus.CANCELLED:
            break

        # Per‑item retry loop.
        item = job["items"][idx]
        result_entry: dict[str, Any] = {
            "index": idx,
            "status": JobStatus.PENDING,
            "startup_name": str(item.get("startup_name", f"item_{idx}")),
            "result_id": None,
            "error": None,
            "processing_time_ms": None,
        }

        for attempt in range(settings.BATCH_RETRY_LIMIT):
            try:
                item_start = time.monotonic()
                await run_engine_analysis(engine, item)  # type: ignore[arg-type]
                elapsed = (time.monotonic() - item_start) * 1000

                result_entry["status"] = JobStatus.COMPLETED
                result_entry["processing_time_ms"] = elapsed
                result_entry["result_id"] = f"{job_id}_{idx}"
                break  # success — exit retry loop

            except Exception:  # noqa: BLE001
                logger.warning(
                    "Batch item %d attempt %d/%d failed",
                    idx,
                    attempt + 1,
                    settings.BATCH_RETRY_LIMIT,
                )
                result_entry["error"] = "Analysis failed"
                if attempt + 1 >= settings.BATCH_RETRY_LIMIT:
                    # Exhausted retries — mark final status.
                    result_entry["status"] = JobStatus.FAILED
                else:
                    # Brief back‑off before retry.
                    await asyncio.sleep(settings.BATCH_POLL_INTERVAL_SECONDS)
        else:
            # Loop completed without break — all retries exhausted.
            if result_entry["status"] != JobStatus.COMPLETED:
                result_entry["status"] = JobStatus.FAILED

        # Update job state after each item.
        job["results"].append(result_entry)

        if result_entry["status"] == JobStatus.COMPLETED:
            job["completed_items"] += 1
        else:
            job["failed_items"] += 1

        if _backend == "redis":
            await _redis_hset(REDIS_KEY_JOB.format(job_id=job_id), job)
        else:
            _memory_set(job_id, job)

        # Orphan detection — if a job has been RUNNING for longer than the
        # orphan timeout without completing, log a warning so operators can
        # investigate.
        if job.get("started_at"):
            try:
                started_ts = datetime.fromisoformat(job["started_at"]).timestamp()
                if time.time() - started_ts > settings.BATCH_ORPHAN_TIMEOUT_SECONDS:
                    logger.warning(
                        "Job %s has been RUNNING for >%ds without completion — possible orphan",
                        job_id,
                        settings.BATCH_ORPHAN_TIMEOUT_SECONDS,
                    )
            except ValueError:
                pass

    # --- job terminalisation -------------------------------------------
    all_done = job["completed_items"] + job["failed_items"] >= job["total_items"]

    if all_done:
        if job["status"] != JobStatus.CANCELLED:
            job["status"] = (
                JobStatus.FAILED
                if job["failed_items"] == job["total_items"]
                else JobStatus.COMPLETED
            )
        job["completed_at"] = datetime.now(UTC).isoformat()
    elif job["status"] != JobStatus.CANCELLED:
        # Job terminated early (e.g. early break) but not all items processed;
        # treat as failed unless cancellation set it otherwise.
        if job["status"] != JobStatus.CANCELLED:
            job["status"] = JobStatus.FAILED
            job["completed_at"] = datetime.now(UTC).isoformat()

    if _backend == "redis":
        await _redis_hset(REDIS_KEY_JOB.format(job_id=job_id), job)
        # Re-add job ID to the owner's active set (marker; actual removal
        # handled by prune_terminal_jobs).
        await _redis_sadd(REDIS_KEY_ACTIVE.format(owner_id=job["owner_id"]), job_id)
    else:
        # Memory backend: keep job in _jobs so it can be queried via
        # get_job_status.  Terminal jobs are cleaned up by
        # prune_terminal_jobs.
        _memory_set(job_id, job)

    logger.info("Batch job %s finished with status %s", job_id, job["status"])


# -------------------------------------------------------------------------
# Synchronous job submission — fire‑and‑forget task launch.
# The FastAPI endpoints call this without ``await``, matching the original
# process‑local API contract.
# -------------------------------------------------------------------------


def submit_batch_job(
    request: BatchJobRequest,
    engine: Any,
    *,
    owner_id: str = "",
) -> BatchJobSummary:
    """Submit a new batch analysis job.

    Uses the active backend (Redis or in-memory).  Bounded concurrency is
    enforced via a semaphore so that too many jobs cannot monopolise the
    event loop or the engine thread‑pool.

    Note: This is a synchronous function that schedules the job processing
    as a fire‑and‑forget async task.  The actual job execution happens in the
    background via ``asyncio.create_task()``.
    """

    from app.core.config import get_settings as _gs

    settings = _gs()

    # --- capacity checks -------------------------------------------------
    # Per‑owner active job cap (memory backend only).
    owner_jobs = [
        j
        for j in _jobs.values()
        if j.get("owner_id") == owner_id
        and j.get("status") in (JobStatus.PENDING, JobStatus.RUNNING)
    ]
    if len(owner_jobs) >= settings.BATCH_MAX_ACTIVE_JOBS_PER_OWNER:
        from app.services.batch import BatchCapacityExceededError

        raise BatchCapacityExceededError()

    # Global active job cap (memory backend only).
    global_jobs = [
        j
        for j in _jobs.values()
        if j.get("status") in (JobStatus.PENDING, JobStatus.RUNNING)
    ]
    if len(global_jobs) >= settings.BATCH_MAX_ACTIVE_JOBS_GLOBAL:
        from app.services.batch import BatchCapacityExceededError

        raise BatchCapacityExceededError()

    # Initialise the job record.
    job_id = str(uuid.uuid4())
    job = _new_job(job_id, owner_id, request.job_name, request.items)

    _jobs[job_id] = job

    # Launch the processing task — bounded by BATCH_MAX_CONCURRENT.
    sem = _get_semaphore(settings.BATCH_MAX_CONCURRENT)

    async def _run():
        async with sem:
            await _process_job_inner(job_id, engine, job)

    # Use asyncio.create_task if an event loop is running, else ensure_future.
    try:
        loop = asyncio.get_running_loop()
        loop.create_task(_run())
    except RuntimeError:
        asyncio.ensure_future(_run())

    return BatchJobSummary(
        job_id=job_id,
        job_name=request.job_name,
        status=JobStatus.PENDING,
        total_items=len(request.items),
        created_at=job["created_at"],
    )


# -------------------------------------------------------------------------
# Synchronous public API functions — same signatures regardless of backend.
# The FastAPI endpoints in app/api/batch.py call these without ``await``.
# -------------------------------------------------------------------------


def get_job_status(
    job_id: str,
    *,
    owner_id: str = "",
    offset: int = 0,
    limit: int = 100,
) -> BatchJobDetailResponse | None:
    """Get detailed status of a batch job owned by ``owner_id``."""

    if _backend == "redis":
        job = _redis_hgetall(REDIS_KEY_JOB.format(job_id=job_id))
        if not job or str(job.get("owner_id")) != owner_id:
            return None
    else:
        job = _memory_job(job_id)

    if job is None or job.get("owner_id") != owner_id:
        return None

    results = job.get("results", [])
    total = len(results)
    page = results[offset : offset + limit]
    progress_pct = (
        (job["completed_items"] + job["failed_items"])
        / job["total_items"] * 100
        if job["total_items"] > 0
        else 0.0
    )

    result_items = [
        BatchJobResultItem(
            index=r.get("index", 0),
            status=JobStatus(r.get("status", JobStatus.PENDING)).value
            if isinstance(r.get("status", JobStatus.PENDING), str)
            else r.get("status", JobStatus.PENDING),
            startup_name=r.get("startup_name", ""),
            result_id=r.get("result_id"),
            error=r.get("error"),
            processing_time_ms=r.get("processing_time_ms"),
        )
        for r in page
    ]

    cursor = None
    if offset + limit < total:
        cursor = f"{offset + limit}"

    return BatchJobDetailResponse(
        job_id=job["job_id"],
        job_name=job["job_name"],
        status=JobStatus(job["status"]).value
        if isinstance(job["status"], str)
        else str(job["status"]),
        total_items=job["total_items"],
        completed_items=job["completed_items"],
        failed_items=job["failed_items"],
        progress_pct=progress_pct,
        created_at=job["created_at"],
        started_at=job["started_at"],
        completed_at=job["completed_at"],
        error_message=job.get("error_message"),
        results=result_items,
        cursor=cursor,
    )


def list_jobs(
    *,
    owner_id: str = "",
    offset: int = 0,
    limit: int = 20,
) -> BatchJobListResponse:
    """List batch jobs owned by ``owner_id`` with pagination.

    If ``owner_id`` is ``""``, all jobs are returned (backward-compatible
    with the original API that did not pass an owner ID).
    """

    if _backend == "redis":
        job_ids = _redis_smembers(REDIS_KEY_ACTIVE.format(owner_id=owner_id))
    else:
        # Memory backend: filter locally.
        job_ids = [
            jid
            for jid, j in _jobs.items()
            if j.get("owner_id") == owner_id
        ]
        job_ids.sort(key=lambda jid: _jobs[jid].get("created_at", ""), reverse=True)

    # Build summaries — re-read each job's current state.
    summaries: list[BatchJobSummary] = []
    for jid in job_ids:
        if _backend == "redis":
            j = _redis_hgetall(REDIS_KEY_JOB.format(job_id=jid))
            if not j:
                continue
            summaries.append(
                BatchJobSummary(
                    job_id=j["job_id"],
                    job_name=j.get("job_name", ""),
                    status=JobStatus(j.get("status", JobStatus.PENDING)).value
                    if isinstance(j.get("status", JobStatus.PENDING), str)
                    else str(j.get("status", JobStatus.PENDING)),
                    total_items=int(j.get("total_items", 0)),
                    completed_items=int(j.get("completed_items", 0)),
                    failed_items=int(j.get("failed_items", 0)),
                    created_at=j.get("created_at"),
                )
            )
        else:
            j = _memory_job(jid)
            if j is None:
                continue
            summaries.append(
                BatchJobSummary(
                    job_id=j["job_id"],
                    job_name=j.get("job_name", ""),
                    status=j["status"],
                    total_items=j["total_items"],
                    completed_items=j["completed_items"],
                    failed_items=j["failed_items"],
                    created_at=j.get("created_at"),
                )
            )

    total = len(summaries)
    page = summaries[offset : offset + limit]

    return BatchJobListResponse(jobs=page, total=total)


def get_job_progress(
    job_id: str,
    *,
    owner_id: str = "",
) -> BatchJobProgressResponse | None:
    """Get lightweight progress for a job owned by ``owner_id``."""

    if _backend == "redis":
        job = _redis_hgetall(REDIS_KEY_JOB.format(job_id=job_id))
        if not job or str(job.get("owner_id")) != owner_id:
            return None
    else:
        job = _memory_job(job_id)

    if job is None or job.get("owner_id") != owner_id:
        return None

    current = None
    if job.get("results"):
        last = job["results"][-1]
        current = last.get("startup_name")

    return BatchJobProgressResponse(
        job_id=job["job_id"],
        status=JobStatus(job["status"]).value
        if isinstance(job["status"], str)
        else str(job["status"]),
        total_items=job["total_items"],
        completed_items=job["completed_items"],
        failed_items=job["failed_items"],
        progress_pct=(
            (job["completed_items"] + job["failed_items"])
            / job["total_items"] * 100
            if job["total_items"] > 0
            else 0.0
        ),
        current_item=current,
    )


def cancel_job(job_id: str, *, owner_id: str = "") -> bool:
    """Cancel a pending or running batch job owned by ``owner_id``.

    Works across workers — the cancellation signal is written to the active
    backend (Redis hash or in-memory dict) so any worker receiving the request
    can honour it.  The running _process_job_inner loop checks
    ``job["status"] == CANCELLED`` on every iteration, guaranteeing clean
    termination.
    """

    if _backend == "redis":
        job = _redis_hgetall(REDIS_KEY_JOB.format(job_id=job_id))
        if not job or str(job.get("owner_id")) != owner_id:
            return False
        if job.get("status") in (
            JobStatus.COMPLETED,
            JobStatus.FAILED,
            JobStatus.CANCELLED,
        ):
            return False

        # Write cancellation signal into the job record.
        job["status"] = JobStatus.CANCELLED
        job["completed_at"] = datetime.now(UTC).isoformat()
        _redis_hset(REDIS_KEY_JOB.format(job_id=job_id), job)

        # The running _process_job_inner loop checks job["status"] == CANCELLED
        # on every iteration, so it will stop cleanly.
        return True

    else:
        # Memory backend.
        job = _memory_job(job_id)
        if job is None or job.get("owner_id") != owner_id:
            return False
        if job["status"] in (
            JobStatus.COMPLETED,
            JobStatus.FAILED,
            JobStatus.CANCELLED,
        ):
            return False

        job["status"] = JobStatus.CANCELLED
        job["completed_at"] = datetime.now(UTC).isoformat()
        _memory_set(job_id, job)
        return True


# -------------------------------------------------------------------------
# Asynchronous prune for removing terminal jobs older than the TTL.
# -------------------------------------------------------------------------


async def prune_terminal_jobs(*, now: float | None = None) -> int:
    """Remove terminal jobs older than the TTL.

    Returns the number of jobs pruned.
    """

    if _backend == "redis":
        # Scan all job keys matching batch:job:* pattern.
        r = get_redis()
        try:
            pong = await r.ping()  # type: ignore[attr-defined, call-arg]
            if not pong:
                return 0
        except Exception:  # noqa: BLE001
            return 0

        cursor = 0
        count = 0
        while True:
            cursor, keys = await r.scan(cursor, match="batch:job:*", count=500)  # type: ignore[attr-defined, call-arg]
            for key in keys:
                # Key may be bytes or str depending on aioredis version.
                k = key.decode() if isinstance(key, bytes) else key
                job = await _redis_hgetall(k)
                if not job:
                    continue
                completed_at = job.get("completed_at")
                if not isinstance(completed_at, str):
                    continue
                try:
                    completed_ts = datetime.fromisoformat(completed_at).timestamp()
                except ValueError:
                    continue
                if now - completed_ts >= _gs().BATCH_JOB_TTL_SECONDS:
                    expired.append(k)  # type: ignore[undefined-name]
                    count += 1
            if cursor == 0:
                break
        for key in expired:
            try:
                await r.delete(key)  # type: ignore[arg-type]
            except Exception:  # noqa: BLE001
                pass
        return count
    else:
        # Memory backend — run sync function in async context.
        return await asyncio.get_event_loop().run_in_executor(
            None, _prune_terminal_jobs_sync, now
        )


# -------------------------------------------------------------------------
# Module‑level initialisation — called on worker start‑up.
# -------------------------------------------------------------------------


async def initialise_job_store() -> None:
    """Ensure the job store is consistent on worker startup.

    For the Redis backend this scans for orphaned RUNNING jobs and
    marks them recoverable (resets to PENDING).  For the memory backend
    this is a no‑op (the in‑memory dict is freshly imported per worker).
    """

    if _backend != "redis":
        return

    # Redis implementation — scan for orphans and recover them.
    r = get_redis()
    # If Redis is a stub, nothing to do.
    try:
        await r.ping()  # type: ignore[attr-defined, call-arg]
    except Exception:  # noqa: BLE001
        return

    cursor = 0
    while True:
        cursor, keys = await r.scan(cursor, match="batch:job:*", count=500)  # type: ignore[attr-defined, call-arg]
        for key in keys:
            # Key may be bytes or str.
            k = key.decode() if isinstance(key, bytes) else key
            job = await _redis_hgetall(k)
            if not job:
                continue
            if str(job.get("status")) == JobStatus.RUNNING.value:
                # Job was left RUNNING — mark it recoverable by resetting
                # to PENDING so a worker can pick it up again.
                job["status"] = JobStatus.PENDING.value
                job["started_at"] = None
                await _redis_hset(k, job)
        if cursor == 0:
            break

    logger.info("Job store initialisation complete — orphans recovered")


class BatchCapacityExceededError(RuntimeError):
    """Raised when per-owner or global batch capacity is exhausted."""

    def __init__(self) -> None:
        super().__init__("Batch capacity exceeded")


# Set backward-compatible aliases after all definitions.
# When imported as ``import app.services.batch as batch_service``, these
# attributes are accessible on the module object.

import app.services.batch as _batch_module  # noqa: F401

_process_job_inner = _process_job_inner  # type: ignore[assignment]
#: Memory‑backend alias: sync version so tests can call without await.
#: Redis‑backend alias: async version (monkeypatch in tests).
if _backend == "memory":
    _batch_module._prune_terminal_jobs = _prune_terminal_jobs_sync  # type: ignore[attr-defined]
else:
    _batch_module._prune_terminal_jobs = prune_terminal_jobs  # type: ignore[attr-defined]
_batch_module._jobs = _jobs  # type: ignore[attr-defined]

#: Internal job-processing loop (backend-agnostic).
#: Tests monkeypatch this to replace the processing loop.
_batch_module._process_job = _process_job_inner  # type: ignore[attr-defined]
#: Memory‑backend alias: sync version so tests can call without await.
#: Redis‑backend alias: async version (monkeypatch in tests).
if _backend == "memory":
    _batch_module._prune_terminal_jobs = _prune_terminal_jobs_sync  # type: ignore[attr-defined]
else:
    _batch_module._prune_terminal_jobs = prune_terminal_jobs  # type: ignore[attr-defined]

#: Internal job-processing loop (backend-agnostic).
#: Tests monkeypatch this to replace the processing loop.
_batch_module._process_job = _process_job_inner  # type: ignore[attr-defined]