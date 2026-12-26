"""PostgreSQL persistence for Phase 5 analysis jobs (optional psycopg 3)."""

from uuid import UUID

_INITIALIZE = """
CREATE TABLE IF NOT EXISTS groovemirror_analyses (
    analysis_id uuid PRIMARY KEY,
    status text NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'queued', 'running', 'succeeded', 'failed')),
    created_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
    pattern jsonb NOT NULL CHECK (jsonb_typeof(pattern) = 'object'),
    audio_key text NOT NULL,
    model_pin jsonb NOT NULL CHECK (jsonb_typeof(model_pin) = 'object'),
    scoring_config jsonb NOT NULL CHECK (jsonb_typeof(scoring_config) = 'object'),
    recording_offset_seconds double precision NOT NULL DEFAULT 0.0,
    attempts integer NOT NULL DEFAULT 0 CHECK (attempts BETWEEN 0 AND 3),
    predictions jsonb,
    report jsonb,
    lineage jsonb,
    error jsonb,
    CHECK (
        (status = 'succeeded'
            AND predictions IS NOT NULL AND jsonb_typeof(predictions) = 'object'
            AND report IS NOT NULL AND jsonb_typeof(report) = 'object'
            AND lineage IS NOT NULL AND jsonb_typeof(lineage) = 'object')
        OR (status <> 'succeeded' AND predictions IS NULL AND report IS NULL AND lineage IS NULL)
    ),
    CHECK (error IS NULL OR jsonb_typeof(error) = 'object'),
    CHECK (status <> 'failed' OR error IS NOT NULL),
    CHECK (status IN ('queued', 'failed') OR error IS NULL)
)
"""


class AnalysisStore:
    """Store immutable inputs and perform atomic, status-guarded transitions.

    Each operation uses its own committed transaction. A concurrent delivery can
    only claim a queued row once: PostgreSQL rechecks the status predicate after
    another update releases the row lock.
    """

    def __init__(self, database_url: str) -> None:
        self._database_url = database_url

    def _connect(self):
        from psycopg import connect
        from psycopg.rows import dict_row

        return connect(self._database_url, row_factory=dict_row)

    def initialize(self) -> None:
        """Create the schema objects once, including under concurrent startup."""
        with self._connect() as connection:
            # Serialize the table DDL: IF NOT EXISTS alone can race on PostgreSQL catalogs.
            connection.execute("SELECT pg_advisory_xact_lock(2035550132, 5)")
            connection.execute(_INITIALIZE)

    def ping(self) -> None:
        """Check PostgreSQL connectivity, letting failures propagate."""
        with self._connect() as connection:
            connection.execute("SELECT 1").fetchone()

    def create(
        self,
        analysis_id: UUID,
        *,
        pattern: dict,
        audio_key: str,
        model_pin: dict,
        scoring_config: dict,
        recording_offset_seconds: float = 0.0,
    ) -> dict:
        """Insert a pending job. A reused ID raises rather than replacing inputs."""
        from psycopg.types.json import Jsonb

        with self._connect() as connection:
            row = connection.execute(
                """
                INSERT INTO groovemirror_analyses
                    (analysis_id, pattern, audio_key, model_pin, scoring_config,
                     recording_offset_seconds)
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING *
                """,
                (
                    analysis_id,
                    Jsonb(pattern),
                    audio_key,
                    Jsonb(model_pin),
                    Jsonb(scoring_config),
                    recording_offset_seconds,
                ),
            ).fetchone()
            return _public_row(row)

    def get(self, analysis_id: UUID) -> dict | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM groovemirror_analyses WHERE analysis_id = %s",
                (analysis_id,),
            ).fetchone()
            return _public_row(row) if row is not None else None

    def mark_queued(self, analysis_id: UUID) -> bool:
        return self._changed(
            """
            UPDATE groovemirror_analyses SET status = 'queued'
            WHERE analysis_id = %s AND status = 'pending'
            """,
            (analysis_id,),
        )

    def claim(self, analysis_id: UUID) -> dict | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                UPDATE groovemirror_analyses
                SET status = 'running', attempts = attempts + 1, error = NULL
                WHERE analysis_id = %s AND status = 'queued' AND attempts < 3
                RETURNING *
                """,
                (analysis_id,),
            ).fetchone()
            return _public_row(row) if row is not None else None

    def retry(self, analysis_id: UUID, *, code: str, message: str) -> bool:
        from psycopg.types.json import Jsonb

        return self._changed(
            """
            UPDATE groovemirror_analyses SET status = 'queued', error = %s
            WHERE analysis_id = %s AND status = 'running' AND attempts < 3
            """,
            (Jsonb({"code": code, "message": message}), analysis_id),
        )

    def succeed(self, analysis_id: UUID, *, predictions: dict, report: dict, lineage: dict) -> bool:
        from psycopg.types.json import Jsonb

        return self._changed(
            """
            UPDATE groovemirror_analyses
            SET status = 'succeeded', predictions = %s, report = %s, lineage = %s
            WHERE analysis_id = %s AND status = 'running'
            """,
            (Jsonb(predictions), Jsonb(report), Jsonb(lineage), analysis_id),
        )

    def fail(self, analysis_id: UUID, *, code: str, message: str) -> bool:
        from psycopg.types.json import Jsonb

        return self._changed(
            """
            UPDATE groovemirror_analyses SET status = 'failed', error = %s
            WHERE analysis_id = %s AND status IN ('pending', 'queued', 'running')
            """,
            (Jsonb({"code": code, "message": message}), analysis_id),
        )

    def _changed(self, statement: str, parameters: tuple) -> bool:
        with self._connect() as connection:
            return connection.execute(statement, parameters).rowcount == 1


def _public_row(row: dict) -> dict:
    row["analysis_id"] = str(row["analysis_id"])
    return row
