"""JSON-only queue boundary for the local analysis service."""

import ipaddress
from urllib.parse import urlsplit
from uuid import UUID

from redis import Redis
from rq import Callback, Queue
from rq.serializers import JSONSerializer

QUEUE_NAME = "groovemirror"
JOB_TIMEOUT_SECONDS = 120
_WORKER = "groovemirror_ml.phase5_worker"


def analysis_uuid(value: str) -> UUID:
    """Accept only the canonical form used by RQ, PostgreSQL and private uploads."""
    if isinstance(value, str):
        try:
            parsed = UUID(value)
        except ValueError:
            pass
        else:
            if str(parsed) == value:
                return parsed
    raise ValueError("Expected a canonical analysis UUID")


class AnalysisQueue:
    def __init__(self, redis_url: str):
        try:
            parsed = urlsplit(redis_url)
            allowed = (
                parsed.scheme in {"redis", "rediss"}
                and parsed.hostname is not None
                and ipaddress.ip_address(parsed.hostname).is_loopback
                and parsed.port != 0
                and not parsed.query
                and not parsed.fragment
            )
        except ValueError:
            allowed = False
        if not allowed:
            raise ValueError("Expected a numeric loopback Redis URL with no query or fragment")
        self.connection = Redis.from_url(redis_url, socket_connect_timeout=3)
        self.queue = Queue(QUEUE_NAME, connection=self.connection, serializer=JSONSerializer)

    def ping(self) -> bool:
        return bool(self.connection.ping())

    def enqueue(self, analysis_id: str):
        analysis_uuid(analysis_id)
        return self.queue.enqueue_call(
            f"{_WORKER}.process_analysis",
            args=(analysis_id,),
            job_id=analysis_id,
            timeout=JOB_TIMEOUT_SECONDS,
            result_ttl=300,
            failure_ttl=86400,
            unique=True,
            on_failure=Callback(f"{_WORKER}.record_rq_failure", timeout=10),
            on_stopped=Callback(f"{_WORKER}.record_rq_stop", timeout=10),
        )
