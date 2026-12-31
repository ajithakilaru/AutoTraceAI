"""Background jobs that survive Streamlit reruns and are never started twice.

Streamlit runs a page again after every click. A job therefore lives in one process-wide
:class:`JobRunner`. While a job is active, submitting the same request returns it instead of
starting another. One worker runs all jobs in turn, so simulations never compete.
"""

import logging
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Final

from autotrace_ai.dashboard.services import WorkbenchError
from autotrace_ai.schemas.agent import AgentConfig, ApprovalRequest

APPROVAL_LIMIT: Final = AgentConfig().approval_per_call
"""A job that may use more simulations than this needs the user's approval."""

HARD_LIMIT: Final = 100
"""No job may use more simulations than this, approved or not."""

MAX_ACTIVE_JOBS: Final = 5
MAX_KEPT_JOBS: Final = 50
ANSWER_TIMEOUT_S: Final = 600.0
"""How long a job waits for an approval before it counts as denied."""

_LOG: Final = logging.getLogger(__name__)


class JobRefusedError(Exception):
    """The job was not started. The message is written for the user."""


class JobStatus(StrEnum):
    """State of a job."""

    QUEUED = "queued"
    RUNNING = "running"
    WAITING = "waiting for approval"
    DONE = "done"
    FAILED = "failed"


ACTIVE: Final = frozenset({JobStatus.QUEUED, JobStatus.RUNNING, JobStatus.WAITING})


@dataclass
class Job:
    """One unit of work and its progress."""

    job_id: str
    key: str
    kind: str
    title: str
    status: JobStatus = JobStatus.QUEUED
    done: int = 0
    total: int = 0
    log: list[str] = field(default_factory=list)
    result: Any = None
    error: str = ""
    approval: ApprovalRequest | None = None
    submitted_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    _answered: threading.Event = field(default_factory=threading.Event, repr=False)
    _answer: bool = False

    @property
    def active(self) -> bool:
        """Whether the job has not ended yet."""
        return self.status in ACTIVE

    def progress(self, text: str, done: int, total: int) -> None:
        """Record progress. Called by the worker."""
        self.done, self.total = done, total
        if text and (not self.log or self.log[-1] != text):
            self.log.append(text)

    def ask(self, request: ApprovalRequest) -> bool:
        """Wait for a person to approve an experiment. No answer in time means no."""
        self._answered.clear()
        self._answer = False
        self.approval, self.status = request, JobStatus.WAITING
        self._answered.wait(ANSWER_TIMEOUT_S)
        self.approval, self.status = None, JobStatus.RUNNING
        return self._answer

    def answer(self, approved: bool) -> None:
        """Answer the open approval request. Called by the page."""
        if self.approval is not None:
            self._answer = approved
            self._answered.set()


class JobRunner:
    """Runs jobs one after the other."""

    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="autotrace-job")
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def submit(
        self,
        kind: str,
        title: str,
        parameters: str,
        work: Callable[[Job], Any],
        *,
        simulations: int,
        approved: bool = False,
    ) -> Job:
        """Start a job, or return the active one with the same kind and parameters.

        Args:
            kind: Page or experiment type.
            title: Shown to the user.
            parameters: Everything that identifies the request, as text.
            work: Does the work; its return value becomes the result.
            simulations: Most simulations the job may run.
            approved: Whether the user approved a large job.

        Raises:
            JobRefusedError: If the job is too large, not approved, or the queue is full.
        """
        if simulations > HARD_LIMIT:
            raise JobRefusedError(
                f"{simulations} simulations are more than the dashboard's limit of {HARD_LIMIT}. "
                "Use the command line for larger experiments."
            )
        if simulations > APPROVAL_LIMIT and not approved:
            raise JobRefusedError(
                f"This may run up to {simulations} simulations. More than {APPROVAL_LIMIT} "
                "need your approval."
            )
        key = f"{kind}\n{parameters}"
        with self._lock:
            active = [job for job in self._jobs.values() if job.active]
            for job in active:
                if job.key == key:
                    return job
            if len(active) >= MAX_ACTIVE_JOBS:
                raise JobRefusedError(f"{len(active)} jobs are waiting already. Let one finish.")
            job = Job(job_id=uuid.uuid4().hex[:12], key=key, kind=kind, title=title)
            self._jobs[job.job_id] = job
            ended = [j.job_id for j in self._jobs.values() if not j.active]
            for job_id in ended[: max(0, len(self._jobs) - MAX_KEPT_JOBS)]:
                del self._jobs[job_id]
        self._pool.submit(self._run, job, work)
        return job

    @staticmethod
    def _run(job: Job, work: Callable[[Job], Any]) -> None:
        job.status = JobStatus.RUNNING
        try:
            job.result = work(job)
            job.status = JobStatus.DONE
        except WorkbenchError as exc:
            job.error, job.status = str(exc), JobStatus.FAILED
        except Exception as exc:
            # The text of an unexpected error can hold hidden settings or local paths.
            _LOG.exception("job %s failed", job.kind)
            job.error = (
                f"Unexpected error ({type(exc).__name__}). The details are in the terminal "
                "that runs the dashboard."
            )
            job.status = JobStatus.FAILED

    def get(self, job_id: str | None) -> Job | None:
        """Return a job, or ``None`` if there is none with this identifier."""
        return None if job_id is None else self._jobs.get(job_id)
