"""Durable memory for Duality's recurrent attractor state.

The native model already carries working memory between forward passes.  This
module adds the missing process boundary: attractor state, autobiographical
records, and a small explicit self-model can be checkpointed to SQLite and
restored by a later process.

SQLite is used deliberately.  It is inspectable, transactional, available in
the Python standard library, and keeps this research layer independent from a
particular vector database.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch

from .memory import MemoryState

LayerState = Optional[MemoryState]
ModelMemoryState = Tuple[LayerState, ...]
MAX_MODEL_STATE_BYTES = 128 * 1024 * 1024
MAX_MODEL_STATE_LAYERS = 1024
MAX_MODEL_STATE_VALUES = 16_000_000
SUPPORTED_STATE_DTYPES = frozenset({"float16", "float32", "float64", "bfloat16"})


class MemoryKind(str, Enum):
    """Long-term memory channels kept separate for evaluation and recall."""

    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    SELF = "self"


@dataclass
class MemoryRecord:
    """One durable memory and the signals used for resonance recall."""

    content: str
    vector: List[float]
    resonance_vector: List[float]
    kind: MemoryKind = MemoryKind.EPISODIC
    importance: float = 0.5
    novelty: float = 0.5
    salience: float = 0.0
    associations: List[str] = field(default_factory=list)
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    activation_count: int = 0
    created_at: float = field(default_factory=time.time)
    last_activated: float = field(default_factory=time.time)
    decay_rate: float = 0.01
    score: float = 0.0


@dataclass(frozen=True)
class ClaimRecord:
    """One immutable, sourced observation used for contradiction review.

    A claim records what a caller observed. It does not assert that the value
    is true. Differing values for the same subject and predicate are surfaced
    as candidates for review rather than resolved automatically.
    """

    subject: str
    predicate: str
    value: Any
    provenance: Dict[str, str]
    confidence: float = 0.5
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: float = field(default_factory=time.time)


@dataclass(frozen=True)
class ContradictionCandidate:
    """A pair of stored observations whose canonical JSON values differ."""

    subject: str
    predicate: str
    left_id: str
    right_id: str
    left_value: Any
    right_value: Any


@dataclass
class SelfModel:
    """Inspectable identity continuity rather than an implicit persona claim."""

    identity: str
    version: int = 1
    goals: List[str] = field(default_factory=list)
    unresolved_questions: List[str] = field(default_factory=list)
    beliefs: Dict[str, float] = field(default_factory=dict)
    capabilities: List[str] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)
    cycle_count: int = 0
    last_reflection: Optional[str] = None
    updated_at: float = field(default_factory=time.time)


def _validate_unit_interval(name: str, value: float) -> float:
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    return value


def _validate_vector(vector: Sequence[float], name: str = "vector") -> List[float]:
    values = [float(value) for value in vector]
    if not values:
        raise ValueError(f"{name} cannot be empty")
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"{name} must contain only finite values")
    return values


def _validate_identity(identity: str) -> str:
    if not isinstance(identity, str):
        raise ValueError("identity must be a string")
    if not identity.strip():
        raise ValueError("identity cannot be empty")
    return identity


def _snapshot_provenance_checksum(serialized_provenance: str) -> str:
    return hashlib.sha256(serialized_provenance.encode("utf-8")).hexdigest()


def _verify_snapshot_provenance(
    serialized_provenance: str, expected_checksum: Optional[str]
) -> str:
    if expected_checksum is None:
        return "legacy_unverified"
    if _snapshot_provenance_checksum(serialized_provenance) != expected_checksum:
        raise ValueError("snapshot provenance checksum mismatch")
    return "verified"


def _validate_decay_rate(value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("decay_rate must be finite and >= 0")
    return value


def _validate_timestamp(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _validate_activation_count(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("activation_count must be a nonnegative integer")
    return value


def _validate_memory_metadata(record: MemoryRecord) -> None:
    record.created_at = _validate_timestamp("created_at", record.created_at)
    record.last_activated = _validate_timestamp("last_activated", record.last_activated)
    record.activation_count = _validate_activation_count(record.activation_count)


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("memory and query vectors must have the same dimension")
    left_scale = max(abs(value) for value in left)
    right_scale = max(abs(value) for value in right)
    if left_scale == 0.0 or right_scale == 0.0:
        return 0.0

    # Scale before multiplication so finite vectors near the float limit do
    # not overflow while computing their dot product or norms.
    scaled_left = [value / left_scale for value in left]
    scaled_right = [value / right_scale for value in right]
    dot = sum(a * b for a, b in zip(scaled_left, scaled_right))
    left_norm = math.sqrt(sum(value * value for value in scaled_left))
    right_norm = math.sqrt(sum(value * value for value in scaled_right))
    cosine = dot / (left_norm * right_norm)
    return max(-1.0, min(1.0, cosine))


class PersistentMemoryStore:
    """SQLite store for attractor checkpoints and long-term memories."""

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(self.path))
        self.connection.row_factory = sqlite3.Row
        self._migrate()

    def __enter__(self) -> "PersistentMemoryStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self.connection.close()

    def reset_identity(self, identity: str, *, include_snapshots: bool = False) -> Dict[str, int]:
        """Atomically remove an identity's mutable persisted cognition state.

        Named snapshots are retained by default as reproducibility evidence.
        Callers must explicitly opt in to deleting those immutable checkpoints.
        The returned row counts make reset behavior directly auditable.
        """

        _validate_identity(identity)

        tables = ["memory", "memory_claim", "model_state", "self_model"]
        if include_snapshots:
            tables.append("model_snapshot")
        deleted = {
            "memory": 0,
            "memory_claim": 0,
            "model_state": 0,
            "self_model": 0,
            "model_snapshot": 0,
        }
        with self.connection:
            for table in tables:
                cursor = self.connection.execute(
                    f"DELETE FROM {table} WHERE identity = ?", (identity,)
                )
                deleted[table] = cursor.rowcount
        return deleted

    def _migrate(self) -> None:
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS model_snapshot (
                identity TEXT NOT NULL,
                label TEXT NOT NULL,
                payload TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                provenance TEXT NOT NULL,
                created_at REAL NOT NULL,
                provenance_sha256 TEXT,
                PRIMARY KEY (identity, label)
            );
            CREATE TABLE IF NOT EXISTS model_state (
                identity TEXT PRIMARY KEY,
                payload TEXT NOT NULL,
                updated_at REAL NOT NULL,
                payload_sha256 TEXT
            );
            CREATE TABLE IF NOT EXISTS self_model (
                identity TEXT PRIMARY KEY,
                payload TEXT NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS memory (
                id TEXT PRIMARY KEY,
                identity TEXT NOT NULL,
                kind TEXT NOT NULL,
                content TEXT NOT NULL,
                vector TEXT NOT NULL,
                resonance_vector TEXT NOT NULL,
                importance REAL NOT NULL,
                novelty REAL NOT NULL,
                salience REAL NOT NULL,
                associations TEXT NOT NULL,
                activation_count INTEGER NOT NULL,
                created_at REAL NOT NULL,
                last_activated REAL NOT NULL,
                decay_rate REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_memory_identity_kind
            ON memory(identity, kind);
            CREATE TABLE IF NOT EXISTS memory_claim (
                id TEXT PRIMARY KEY,
                identity TEXT NOT NULL,
                subject TEXT NOT NULL,
                predicate TEXT NOT NULL,
                value_json TEXT NOT NULL,
                provenance_json TEXT NOT NULL,
                confidence REAL NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_memory_claim_identity_key
            ON memory_claim(identity, subject, predicate, created_at);
            """)
        snapshot_columns = {
            row["name"] for row in self.connection.execute("PRAGMA table_info(model_snapshot)")
        }
        if "provenance_sha256" not in snapshot_columns:
            self.connection.execute("ALTER TABLE model_snapshot ADD COLUMN provenance_sha256 TEXT")
        model_state_columns = {
            row["name"] for row in self.connection.execute("PRAGMA table_info(model_state)")
        }
        if "payload_sha256" not in model_state_columns:
            self.connection.execute("ALTER TABLE model_state ADD COLUMN payload_sha256 TEXT")
        self.connection.commit()

    def remember(self, identity: str, record: MemoryRecord) -> str:
        """Persist an episodic, semantic, or self memory."""

        _validate_identity(identity)
        record.vector = _validate_vector(record.vector)
        record.resonance_vector = _validate_vector(record.resonance_vector, "resonance_vector")
        if len(record.vector) != len(record.resonance_vector):
            raise ValueError("vector and resonance_vector must have the same dimension")
        record.importance = _validate_unit_interval("importance", record.importance)
        record.novelty = _validate_unit_interval("novelty", record.novelty)
        record.salience = _validate_unit_interval("salience", record.salience)
        record.decay_rate = _validate_decay_rate(record.decay_rate)
        _validate_memory_metadata(record)

        with self.connection:
            owner = self.connection.execute(
                "SELECT identity FROM memory WHERE id = ?", (record.id,)
            ).fetchone()
            if owner is not None and owner["identity"] != identity:
                raise ValueError("memory id already belongs to another identity")
            self.connection.execute(
                """
                INSERT OR REPLACE INTO memory VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    identity,
                    record.kind.value,
                    record.content,
                    json.dumps(record.vector),
                    json.dumps(record.resonance_vector),
                    record.importance,
                    record.novelty,
                    record.salience,
                    json.dumps(record.associations),
                    record.activation_count,
                    record.created_at,
                    record.last_activated,
                    record.decay_rate,
                ),
            )
        return record.id

    def record_claim(self, identity: str, claim: ClaimRecord) -> str:
        """Store one immutable observation with caller-supplied provenance."""

        _validate_identity(identity)
        if not isinstance(claim.subject, str) or not claim.subject.strip():
            raise ValueError("claim subject cannot be empty")
        if not isinstance(claim.predicate, str) or not claim.predicate.strip():
            raise ValueError("claim predicate cannot be empty")
        if not isinstance(claim.id, str) or not claim.id.strip():
            raise ValueError("claim id cannot be empty")
        if not isinstance(claim.provenance, dict) or not claim.provenance:
            raise ValueError("claim provenance must be a nonempty string mapping")
        if not all(
            isinstance(key, str) and key.strip() and isinstance(value, str) and value.strip()
            for key, value in claim.provenance.items()
        ):
            raise ValueError("claim provenance must be a nonempty string mapping")
        confidence = _validate_unit_interval("confidence", claim.confidence)
        created_at = float(claim.created_at)
        if not math.isfinite(created_at):
            raise ValueError("claim created_at must be finite")
        try:
            value_json = json.dumps(
                claim.value, sort_keys=True, separators=(",", ":"), allow_nan=False
            )
            provenance_json = json.dumps(
                claim.provenance, sort_keys=True, separators=(",", ":"), allow_nan=False
            )
        except (TypeError, ValueError) as error:
            raise ValueError("claim value and provenance must be strict JSON") from error
        with self.connection:
            owner = self.connection.execute(
                "SELECT identity FROM memory_claim WHERE id = ?", (claim.id,)
            ).fetchone()
            if owner is not None:
                if owner["identity"] != identity:
                    raise ValueError("claim id already belongs to another identity")
                raise ValueError("claim id already exists")
            self.connection.execute(
                "INSERT INTO memory_claim VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    claim.id,
                    identity,
                    claim.subject.strip(),
                    claim.predicate.strip(),
                    value_json,
                    provenance_json,
                    confidence,
                    created_at,
                ),
            )
        return claim.id

    def list_claims(
        self,
        identity: str,
        *,
        subject: Optional[str] = None,
        predicate: Optional[str] = None,
    ) -> List[ClaimRecord]:
        """List identity-scoped claims without changing or ranking them."""

        _validate_identity(identity)
        parameters: List[Any] = [identity]
        sql = "SELECT * FROM memory_claim WHERE identity = ?"
        for column, value in (("subject", subject), ("predicate", predicate)):
            if value is not None:
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{column} cannot be empty")
                sql += f" AND {column} = ?"
                parameters.append(value.strip())
        sql += " ORDER BY created_at, id"
        rows = self.connection.execute(sql, parameters).fetchall()
        return [
            ClaimRecord(
                id=row["id"],
                subject=row["subject"],
                predicate=row["predicate"],
                value=json.loads(row["value_json"]),
                provenance=json.loads(row["provenance_json"]),
                confidence=float(row["confidence"]),
                created_at=float(row["created_at"]),
            )
            for row in rows
        ]

    def find_contradictions(
        self,
        identity: str,
        *,
        subject: Optional[str] = None,
        predicate: Optional[str] = None,
    ) -> List[ContradictionCandidate]:
        """Return differing values for matching keys as review candidates.

        Equality uses canonical strict JSON, so dictionary key order does not
        create a conflict. The method does not infer truth, entailment,
        negation, units, or whether two sources describe the same time period.
        """

        claims = self.list_claims(identity, subject=subject, predicate=predicate)
        candidates: List[ContradictionCandidate] = []
        for index, left in enumerate(claims):
            left_json = json.dumps(
                left.value, sort_keys=True, separators=(",", ":"), allow_nan=False
            )
            for right in claims[index + 1 :]:
                if (left.subject, left.predicate) != (right.subject, right.predicate):
                    continue
                right_json = json.dumps(
                    right.value, sort_keys=True, separators=(",", ":"), allow_nan=False
                )
                if left_json != right_json:
                    candidates.append(
                        ContradictionCandidate(
                            subject=left.subject,
                            predicate=left.predicate,
                            left_id=left.id,
                            right_id=right.id,
                            left_value=left.value,
                            right_value=right.value,
                        )
                    )
        return candidates

    def save_reflection_cycle(
        self,
        identity: str,
        record: MemoryRecord,
        self_model: SelfModel,
        model_state: Optional[ModelMemoryState] = None,
    ) -> str:
        """Atomically persist a reflection memory, self-model, and optional state.

        Payload preparation and validation happen before the transaction. If
        any database write fails, none of the cycle's three outputs are kept.
        """
        _validate_identity(identity)
        if self_model.identity != identity:
            raise ValueError("self-model identity does not match reflection identity")
        record.vector = _validate_vector(record.vector)
        record.resonance_vector = _validate_vector(record.resonance_vector, "resonance_vector")
        if len(record.vector) != len(record.resonance_vector):
            raise ValueError("vector and resonance_vector must have the same dimension")
        record.importance = _validate_unit_interval("importance", record.importance)
        record.novelty = _validate_unit_interval("novelty", record.novelty)
        record.salience = _validate_unit_interval("salience", record.salience)
        record.decay_rate = _validate_decay_rate(record.decay_rate)
        _validate_memory_metadata(record)
        memory_values = (
            record.id,
            identity,
            record.kind.value,
            record.content,
            json.dumps(record.vector, allow_nan=False),
            json.dumps(record.resonance_vector, allow_nan=False),
            record.importance,
            record.novelty,
            record.salience,
            json.dumps(record.associations, allow_nan=False),
            record.activation_count,
            record.created_at,
            record.last_activated,
            record.decay_rate,
        )
        state_payload = self._encode_state(model_state) if model_state is not None else None
        state_checksum = (
            hashlib.sha256(state_payload.encode("utf-8")).hexdigest()
            if state_payload is not None
            else None
        )
        if state_payload is not None:
            self._decode_state(state_payload)
        timestamp = time.time()
        self_model.updated_at = timestamp
        self_payload = json.dumps(asdict(self_model), sort_keys=True, allow_nan=False)

        with self.connection:
            owner = self.connection.execute(
                "SELECT identity FROM memory WHERE id = ?", (record.id,)
            ).fetchone()
            if owner is not None and owner["identity"] != identity:
                raise ValueError("memory id already belongs to another identity")
            self.connection.execute(
                "INSERT OR REPLACE INTO memory VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                memory_values,
            )
            self.connection.execute(
                "INSERT OR REPLACE INTO self_model VALUES (?, ?, ?)",
                (identity, self_payload, timestamp),
            )
            if state_payload is not None:
                self.connection.execute(
                    "INSERT OR REPLACE INTO model_state "
                    "(identity, payload, updated_at, payload_sha256) VALUES (?, ?, ?, ?)",
                    (identity, state_payload, timestamp, state_checksum),
                )
        return record.id

    def recall(
        self,
        identity: str,
        query_vector: Sequence[float],
        limit: int = 5,
        kinds: Optional[Iterable[MemoryKind]] = None,
        association_ids: Sequence[str] = (),
        now: Optional[float] = None,
    ) -> List[MemoryRecord]:
        """Recall records by similarity, resonance, importance, and recency.

        Scoring is intentionally explicit so experiments can ablate each term.
        A memory must first be directionally similar to the current state.  Its
        resonance vector, importance, salience, associations, and temporal
        decay then modulate that base activation.
        """

        _validate_identity(identity)
        query = _validate_vector(query_vector, "query_vector")
        if limit <= 0:
            return []
        parameters: List[Any] = [identity]
        sql = "SELECT * FROM memory WHERE identity = ?"
        if kinds is not None:
            kind_values = [MemoryKind(kind).value for kind in kinds]
            if not kind_values:
                return []
            sql += " AND kind IN ({})".format(",".join("?" for _ in kind_values))
            parameters.extend(kind_values)

        rows = self.connection.execute(sql, parameters).fetchall()
        timestamp = _validate_timestamp("recall timestamp", time.time() if now is None else now)
        association_set = set(association_ids)
        ranked: List[MemoryRecord] = []
        for row in rows:
            record = self._record_from_row(row)
            similarity = max(0.0, _cosine(query, record.vector))
            resonance = max(0.0, _cosine(query, record.resonance_vector))
            age_days = max(0.0, timestamp - record.last_activated) / 86400.0
            temporal_weight = math.exp(-record.decay_rate * age_days)
            association_matches = len(association_set.intersection(record.associations))
            association_weight = 1.0 + min(association_matches, 4) * 0.15
            importance_weight = 0.25 + 0.75 * record.importance
            salience_weight = 1.0 + 0.20 * record.salience + 0.10 * record.novelty
            record.score = (
                math.sqrt(similarity)
                * (0.5 + 0.5 * resonance)
                * importance_weight
                * salience_weight
                * association_weight
                * temporal_weight
            )
            ranked.append(record)

        ranked.sort(key=lambda item: (item.score, item.importance), reverse=True)
        recalled = ranked[:limit]
        if recalled:
            self.connection.executemany(
                "UPDATE memory SET activation_count = activation_count + 1, "
                "last_activated = ? WHERE id = ?",
                [(timestamp, record.id) for record in recalled],
            )
            self.connection.commit()
            for record in recalled:
                record.activation_count += 1
                record.last_activated = timestamp
        return recalled

    @staticmethod
    def _record_from_row(row: sqlite3.Row) -> MemoryRecord:
        return MemoryRecord(
            id=row["id"],
            kind=MemoryKind(row["kind"]),
            content=row["content"],
            vector=json.loads(row["vector"]),
            resonance_vector=json.loads(row["resonance_vector"]),
            importance=float(row["importance"]),
            novelty=float(row["novelty"]),
            salience=float(row["salience"]),
            associations=json.loads(row["associations"]),
            activation_count=int(row["activation_count"]),
            created_at=float(row["created_at"]),
            last_activated=float(row["last_activated"]),
            decay_rate=float(row["decay_rate"]),
        )

    def save_model_state(self, identity: str, state: ModelMemoryState) -> None:
        """Serialize all memory-enabled transformer layers transactionally."""

        _validate_identity(identity)
        payload = self._encode_state(state)
        checksum = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        timestamp = time.time()
        self.connection.execute(
            "INSERT OR REPLACE INTO model_state "
            "(identity, payload, updated_at, payload_sha256) VALUES (?, ?, ?, ?)",
            (identity, payload, timestamp, checksum),
        )
        self.connection.commit()

    def load_model_state(
        self,
        identity: str,
        device: Optional[Union[str, torch.device]] = None,
    ) -> Optional[ModelMemoryState]:
        """Restore a saved attractor state after checking its stored checksum.

        Rows created before checksum support remain readable after migration,
        but their missing checksum cannot detect payload corruption.
        """

        _validate_identity(identity)
        row = self.connection.execute(
            "SELECT payload, payload_sha256 FROM model_state WHERE identity = ?", (identity,)
        ).fetchone()
        if row is None:
            return None
        expected_checksum = row["payload_sha256"]
        if expected_checksum is not None:
            actual_checksum = hashlib.sha256(row["payload"].encode("utf-8")).hexdigest()
            if actual_checksum != expected_checksum:
                raise ValueError("model state checksum mismatch")
        return self._decode_state(row["payload"], device)

    @staticmethod
    def _encode_state(state: ModelMemoryState) -> str:
        layers: List[Optional[Dict[str, Any]]] = []
        for layer in state:
            if layer is None:
                layers.append(None)
                continue
            detached = layer.detach()
            layers.append(
                {
                    "attractors": detached.attractors.cpu().tolist(),
                    "strengths": detached.strengths.cpu().tolist(),
                    "timestep": detached.timestep.cpu().tolist(),
                    "dtype": str(detached.attractors.dtype).replace("torch.", ""),
                }
            )
        return json.dumps(
            {"version": 1, "layers": layers}, sort_keys=True, separators=(",", ":"), allow_nan=False
        )

    @staticmethod
    def _decode_state(serialized: str, device=None) -> ModelMemoryState:
        if not isinstance(serialized, str):
            raise ValueError("persistent model state must be JSON text")
        if len(serialized.encode("utf-8")) > MAX_MODEL_STATE_BYTES:
            raise ValueError("persistent model state exceeds the size limit")

        def reject_constant(value: str) -> None:
            raise ValueError(f"invalid numeric constant {value}")

        try:
            payload = json.loads(serialized, parse_constant=reject_constant)
        except (json.JSONDecodeError, RecursionError, TypeError) as error:
            raise ValueError("persistent model state is not valid JSON") from error
        if not isinstance(payload, dict):
            raise ValueError("persistent model state must be a JSON object")
        if payload.get("version") != 1:
            raise ValueError("unsupported persistent model-state version")
        encoded_layers = payload.get("layers")
        if not isinstance(encoded_layers, list):
            raise ValueError("persistent model-state layers must be a list")
        if len(encoded_layers) > MAX_MODEL_STATE_LAYERS:
            raise ValueError("persistent model state contains too many layers")

        layers: List[LayerState] = []
        total_values = 0
        for layer_index, layer in enumerate(encoded_layers):
            if layer is None:
                layers.append(None)
                continue
            if not isinstance(layer, dict):
                raise ValueError(f"memory layer {layer_index} must be an object or null")
            dtype_name = layer.get("dtype")
            if dtype_name not in SUPPORTED_STATE_DTYPES:
                raise ValueError(f"unsupported tensor dtype {dtype_name}")
            dtype = getattr(torch, dtype_name)

            attractors = layer.get("attractors")
            strengths = layer.get("strengths")
            timestep = layer.get("timestep")
            if not isinstance(attractors, list) or not attractors:
                raise ValueError(
                    f"memory layer {layer_index} attractors must have a batch dimension"
                )
            if not isinstance(strengths, list) or not isinstance(timestep, list):
                raise ValueError(f"memory layer {layer_index} has invalid tensor containers")

            batch_size = len(attractors)
            if len(strengths) != batch_size or len(timestep) != batch_size:
                raise ValueError(f"memory layer {layer_index} batch dimensions do not match")
            if not isinstance(attractors[0], list) or not attractors[0]:
                raise ValueError(f"memory layer {layer_index} attractors must contain slots")
            slot_count = len(attractors[0])
            first_vector = attractors[0][0]
            if not isinstance(first_vector, list) or not first_vector:
                raise ValueError(f"memory layer {layer_index} attractors must contain vectors")
            hidden_size = len(first_vector)

            def finite_number(value: Any) -> bool:
                return (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(float(value))
                )

            for batch in attractors:
                if not isinstance(batch, list) or len(batch) != slot_count:
                    raise ValueError(f"memory layer {layer_index} has ragged attractor slots")
                for vector in batch:
                    if (
                        not isinstance(vector, list)
                        or len(vector) != hidden_size
                        or not all(finite_number(value) for value in vector)
                    ):
                        raise ValueError(
                            f"memory layer {layer_index} has invalid attractor vectors"
                        )
            for batch in strengths:
                if (
                    not isinstance(batch, list)
                    or len(batch) != slot_count
                    or not all(finite_number(value) for value in batch)
                ):
                    raise ValueError(f"memory layer {layer_index} has invalid strengths")
            if not all(finite_number(value) for value in timestep):
                raise ValueError(f"memory layer {layer_index} has an invalid timestep")

            total_values += batch_size * (slot_count * hidden_size + slot_count + 1)
            if total_values > MAX_MODEL_STATE_VALUES:
                raise ValueError("persistent model state contains too many tensor values")
            layers.append(
                MemoryState(
                    attractors=torch.tensor(attractors, dtype=dtype, device=device),
                    strengths=torch.tensor(strengths, dtype=dtype, device=device),
                    timestep=torch.tensor(timestep, dtype=dtype, device=device),
                )
            )
        return tuple(layers)

    def save_snapshot(
        self,
        identity: str,
        label: str,
        state: ModelMemoryState,
        provenance: Optional[Dict[str, str]] = None,
    ) -> str:
        """Save a named, immutable attractor checkpoint; return its SHA-256.

        Labels are unique within an identity. Capture weights/config/input and
        RNG separately when replaying model output; this stores only memory.
        """
        _validate_identity(identity)
        if not isinstance(label, str) or not label.strip():
            raise ValueError("label cannot be empty")
        metadata = {} if provenance is None else dict(provenance)
        if not all(isinstance(k, str) and isinstance(v, str) for k, v in metadata.items()):
            raise ValueError("provenance must map strings to strings")
        payload = self._encode_state(state)
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        serialized_provenance = json.dumps(metadata, sort_keys=True, separators=(",", ":"))
        provenance_digest = _snapshot_provenance_checksum(serialized_provenance)
        with self.connection:
            self.connection.execute(
                "INSERT INTO model_snapshot "
                "(identity, label, payload, sha256, provenance, created_at, provenance_sha256) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    identity,
                    label,
                    payload,
                    digest,
                    serialized_provenance,
                    time.time(),
                    provenance_digest,
                ),
            )
        return digest

    def list_snapshots(self, identity: str) -> List[Dict[str, Any]]:
        """List checkpoint metadata without loading tensors or changing state."""
        _validate_identity(identity)
        rows = self.connection.execute(
            "SELECT label, sha256, provenance, provenance_sha256, created_at "
            "FROM model_snapshot "
            "WHERE identity = ? ORDER BY created_at, label",
            (identity,),
        ).fetchall()
        snapshots = []
        for row in rows:
            integrity = _verify_snapshot_provenance(row["provenance"], row["provenance_sha256"])
            snapshots.append(
                {
                    "label": row["label"],
                    "sha256": row["sha256"],
                    "provenance": json.loads(row["provenance"]),
                    "created_at": row["created_at"],
                    "provenance_integrity": integrity,
                }
            )
        return snapshots

    def load_snapshot(self, identity: str, label: str, device=None) -> ModelMemoryState:
        """Read an independent state after checking payload integrity.

        The checksum detects corruption, not malicious modification of both
        the database payload and checksum. The active checkpoint is untouched.
        """
        _validate_identity(identity)
        row = self.connection.execute(
            "SELECT payload, sha256, provenance, provenance_sha256 FROM model_snapshot "
            "WHERE identity = ? AND label = ?",
            (identity, label),
        ).fetchone()
        if row is None:
            raise KeyError("snapshot not found for this identity and label")
        _verify_snapshot_provenance(row["provenance"], row["provenance_sha256"])
        actual = hashlib.sha256(row["payload"].encode("utf-8")).hexdigest()
        if actual != row["sha256"]:
            raise ValueError("snapshot checksum mismatch")
        return self._decode_state(row["payload"], device)

    def compare_snapshots(self, identity: str, left: str, right: str) -> Dict[str, Any]:
        """Compare verified CPU snapshots without changing active or saved state.

        Report structural/tensor equality only, not semantic recall or consciousness.
        No tensor values or provenance content are included in this summary.
        """
        before = self.load_snapshot(identity, left, device="cpu")
        after = self.load_snapshot(identity, right, device="cpu")
        layers = []
        for index in range(max(len(before), len(after))):
            a = before[index] if index < len(before) else None
            b = after[index] if index < len(after) else None
            changes = []
            if index >= len(before) or index >= len(after):
                changes.append("layer_presence")
            elif (a is None) != (b is None):
                changes.append("memory_presence")
            elif a is not None and b is not None:
                for field in ("attractors", "strengths", "timestep"):
                    x, y = getattr(a, field), getattr(b, field)
                    if x.shape != y.shape or x.dtype != y.dtype or not torch.equal(x, y):
                        changes.append(field)
            if changes:
                layers.append({"index": index, "changed_fields": changes})
        return {"equal": not layers, "left_layers": len(before),
                "right_layers": len(after), "changed_layers": layers}

    def save_self_model(self, model: SelfModel) -> None:
        _validate_identity(model.identity)
        timestamp = time.time()
        payload = asdict(model)
        payload["updated_at"] = timestamp
        serialized = json.dumps(payload, sort_keys=True, allow_nan=False)
        with self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO self_model VALUES (?, ?, ?)",
                (model.identity, serialized, timestamp),
            )
        model.updated_at = timestamp

    def load_self_model(self, identity: str) -> SelfModel:
        _validate_identity(identity)
        row = self.connection.execute(
            "SELECT payload FROM self_model WHERE identity = ?", (identity,)
        ).fetchone()
        if row is None:
            return SelfModel(identity=identity)
        payload = json.loads(row["payload"])
        if payload.get("identity") != identity:
            raise ValueError("stored self-model identity does not match lookup identity")
        return SelfModel(**payload)
