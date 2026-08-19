# SPDX-License-Identifier: Apache-2.0
"""HTTP request/response schemas for the mp coordinator REST API.

These Pydantic models are the wire contract between the coordinator and mp
servers: both sides import them, so the schema is defined in one place.
"""

# Standard
from typing import Annotated
import base64

# Third Party
from pydantic import (
    BaseModel,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)
import numpy as np

# First Party
from lmcache.v1.distributed.api import EncodedObjectKey  # noqa: F401  re-exported
from lmcache.v1.distributed.api import Tier
from lmcache.v1.mp_coordinator.api import CacheEventBatch
from lmcache.v1.mp_coordinator.key_directory import Placement


def encode_tokens(tokens: "list[int] | np.ndarray") -> str:
    """Encode token ids into a compact base64 wire string.

    Args:
        tokens: Token ids (a ``list[int]`` or any array castable to ``uint32``).

    Returns:
        Base64 of the little-endian ``uint32`` token buffer.
    """
    arr = np.ascontiguousarray(np.asarray(tokens, dtype="<u4"))
    return base64.b64encode(arr.tobytes()).decode("ascii")


def decode_tokens(tokens_b64: str) -> np.ndarray:
    """Decode a base64 token string produced by :func:`encode_tokens`.

    Args:
        tokens_b64: Base64 of a little-endian ``uint32`` token buffer.

    Returns:
        A ``uint64`` array of token ids, widened to feed the hashers directly.

    Raises:
        ValueError: If ``tokens_b64`` is not valid base64 or not a multiple of
            4 bytes.
    """
    try:
        raw = base64.b64decode(tokens_b64, validate=True)
    except Exception as exc:
        raise ValueError(f"tokens_b64 is not valid base64: {exc}") from exc
    if len(raw) % 4 != 0:
        raise ValueError(
            f"tokens_b64 byte length {len(raw)} is not a multiple of 4 "
            "(malformed uint32 token buffer)"
        )
    return np.frombuffer(raw, dtype="<u4").astype(np.uint64)


# -- Server memory configuration ---------------------------------------------


class ModuleCapacityModel(BaseModel):
    """One memory compartment's declared capacity, sent at registration.

    A compartment is the L1 pool or one L2 adapter, keyed on the same
    ``(tier, backend)`` axis cache events report placements on.

    Attributes:
        tier: ``l1`` or ``l2``. ``all`` is rejected -- it names no single
            compartment.
        backend: Storage backend within the tier (``"dram"``, ``"s3"``, ...).
            Non-empty.
        capacity_bytes: Declared capacity. ``0`` means undeclared, reported as
            unknown rather than as full.
        shared: ``True`` when several instances mount this same pool, so its
            capacity is fleet-scoped and must not be summed.
    """

    tier: Tier
    backend: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    capacity_bytes: int = Field(default=0, ge=0)
    shared: bool = False

    @field_validator("tier")
    @classmethod
    def _reject_tier_all(cls, value: Tier) -> Tier:
        """Reject ``Tier.ALL``.

        Args:
            value: The submitted tier.

        Returns:
            The validated tier.

        Raises:
            ValueError: If ``value`` is ``Tier.ALL``.
        """
        if value not in (Tier.L1, Tier.L2):
            raise ValueError("tier must be 'l1' or 'l2'")
        return value


class RegisterRequest(BaseModel):
    """Body of a ``POST /instances`` registration request.

    Attributes:
        instance_id: Identifier of the mp server. Empty means the coordinator
            generates one and returns it.
        ip: IP/host of the mp server's HTTP server. Non-empty.
        http_port: Port of the mp server's HTTP server.
        metadata: Free-form registration hints.
        p2p_advertised_url: URL advertised for peer-to-peer transfers. Empty
            when the instance does not participate in P2P.
        mq_port: Port of the instance's ZMQ server for P2P lookup/unlock RPCs,
            reachable at the instance's ``ip``. 0 when P2P is disabled.
        memory_modules: Per-compartment memory capacities (L1 pool, one entry
            per L2 adapter). Empty means nothing was declared, and usage is
            then reported without a pressure ratio. A re-registration replaces
            the previous declaration wholesale.
    """

    instance_id: Annotated[str, StringConstraints(strip_whitespace=True)] = ""
    ip: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    http_port: int = Field(ge=1, le=65535)
    metadata: dict[str, str] = Field(default_factory=dict)
    p2p_advertised_url: Annotated[str, StringConstraints(strip_whitespace=True)] = ""
    mq_port: int = Field(default=0, ge=0, le=65535)
    memory_modules: list[ModuleCapacityModel] = Field(default_factory=list)


class RegisterResponse(BaseModel):
    """Reply to a successful ``POST /instances``.

    Attributes:
        instance_id: The registered instance's id.
        re_registered: ``True`` if this replaced an existing registration.
    """

    instance_id: str
    re_registered: bool


class HeartbeatResponse(BaseModel):
    """Reply to a successful ``PUT /instances/{id}/heartbeat``.

    Attributes:
        instance_id: The instance whose heartbeat was recorded.
    """

    instance_id: str


# -- Quota management --------------------------------------------------------


class SetQuotaRequest(BaseModel):
    """Body of ``PUT /quota/{cache_salt}``.

    Attributes:
        limit_gb: Non-negative byte budget in GiB.
        tier: Cache tier the quota applies to (only ``l2`` today).
    """

    limit_gb: float = Field(ge=0.0)
    tier: Tier = Tier.L2


class QuotaResponse(BaseModel):
    """Reply to ``PUT`` or ``DELETE /quota/{cache_salt}``.

    Attributes:
        cache_salt: The tenant identifier (``_default`` for empty salt).
        limit_gb: The current limit in GiB (0.0 after deletion).
        status: ``"ok"`` or ``"removed"`` or ``"not_found"``.
    """

    cache_salt: str
    limit_gb: float
    status: str


class QuotaConfigRequest(BaseModel):
    """Body of ``PUT /quota/config``.

    Attributes:
        default_limit_gb: Byte budget in GiB for salts with no explicit quota
            entry. ``None`` leaves unquota'd salts exempt from eviction.
        tier: Cache tier the config applies to (only ``l2`` today).
    """

    default_limit_gb: float | None = Field(default=None, ge=0.0)
    tier: Tier = Tier.L2


class QuotaConfigResponse(BaseModel):
    """Reply to ``GET`` / ``PUT /quota/config``.

    Attributes:
        default_limit_gb: Current default limit in GiB, or ``None`` when
            unquota'd salts are exempt from eviction.
    """

    default_limit_gb: float | None


# -- Usage / quota status ----------------------------------------------------


class StatusResponse(BaseModel):
    """Combined quota and usage for a single ``cache_salt``.

    Attributes:
        cache_salt: The tenant identifier.
        quota_limit_gb: The byte budget in GiB (0.0 if no quota set).
        quota_exists: Whether an explicit quota is registered.
        usage_gb: Current usage in GiB.
    """

    cache_salt: str
    quota_limit_gb: float
    quota_exists: bool
    usage_gb: float


class StatusListResponse(BaseModel):
    """Reply to ``GET /quota``.

    Attributes:
        total_gb: Aggregate usage in GiB.
        by_cache_salt: Per-tenant breakdown with quota and usage.
    """

    total_gb: float
    by_cache_salt: list[StatusResponse]


# -- Memory pressure ---------------------------------------------------------


class ModuleMemoryStatus(BaseModel):
    """Usage joined to declared capacity for one memory compartment.

    Attributes:
        tier: ``l1`` or ``l2``.
        backend: Storage backend within the tier.
        shared: ``True`` for a fleet-shared pool, whose bytes are counted once
            for the fleet, not once per mounting instance.
        used_bytes: Bytes currently held, derived from the admitted cache-event
            stream.
        capacity_bytes: Declared capacity, or ``0`` when undeclared.
        usage_ratio: ``used_bytes / capacity_bytes``, or ``None`` when no
            capacity was declared -- unknown, not empty. Not clamped: a value
            above ``1.0`` exposes a cap smaller than what the tier admitted.
    """

    tier: Tier
    backend: str
    shared: bool
    used_bytes: int
    capacity_bytes: int
    usage_ratio: float | None = None


class InstanceMemoryStatus(BaseModel):
    """One MP server's memory compartments.

    Attributes:
        instance_id: The server this describes.
        registered: ``True`` when the server is currently in the instance
            registry. A deregistered server can still hold L2 bytes.
        declared_capacity: ``True`` when the server declared any module
            capacity at registration. When ``False`` every module's
            ``usage_ratio`` is ``None``.
        modules: Its privately-owned compartments, sorted by tier then backend.
            Shared pools are reported at the fleet level instead.
    """

    instance_id: str
    registered: bool
    declared_capacity: bool
    modules: list[ModuleMemoryStatus] = Field(default_factory=list)


class FleetMemoryResponse(BaseModel):
    """Fleet-wide memory view: every server plus the shared pools.

    Attributes:
        instances: Per-server status, sorted by ``instance_id``.
        shared_modules: Fleet-shared compartments, counted once. Capacity is
            reported only when every declaring server agrees on it; a
            disagreement is reported as undeclared.
    """

    instances: list[InstanceMemoryStatus] = Field(default_factory=list)
    shared_modules: list[ModuleMemoryStatus] = Field(default_factory=list)


# -- Key directory -----------------------------------------------------------


class CacheEventsRequest(BaseModel):
    """Body of ``POST /events``.

    Attributes:
        batches: Event batches to apply, in emission order per instance.
    """

    batches: list[CacheEventBatch] = Field(default_factory=list)

    @field_validator("batches")
    @classmethod
    def _validate_batches(cls, value: list[CacheEventBatch]) -> list[CacheEventBatch]:
        """Enforce encoding-level constraints on every entry.

        Args:
            value: The hydrated batches.

        Returns:
            The unchanged batches.

        Raises:
            ValueError: If an entry's key cannot convert into an
                ``ObjectKey`` (surfaced as 422).
        """
        for batch in value:
            for entry in batch.entries:
                entry.key.to_object_key()
        return value


class CacheEventsResponse(BaseModel):
    """Reply to ``POST /events``.

    Attributes:
        applied: Batches applied to the directory.
        duplicates: Batches dropped as already-applied replays.
        stale: Batches dropped for carrying an outdated incarnation.
    """

    applied: int = 0
    duplicates: int = 0
    stale: int = 0


class DirectoryLookupRequest(BaseModel):
    """Body of ``POST /directory/lookup``.

    Supply exactly one of ``keys`` (resolve directly) or ``token_ids`` (resolve
    a token sequence to its complete chunks' keys). Chunk hashes are
    prefix-chained, so the tokens form needs the request's **full** sequence
    from position 0; trailing incomplete chunks are ignored.

    Attributes:
        keys: The keys to resolve (keys form).
        token_ids: The request's full token sequence (tokens form).
        model_name: Model whose rank fan-out to use (tokens form).
        world_size: World size selecting the per-rank fan-out (tokens form).
        cache_salt: Per-tenant isolation salt applied to produced keys
            (tokens form).
    """

    keys: list[EncodedObjectKey] = Field(default_factory=list)
    token_ids: list[int] = Field(default_factory=list)
    model_name: str = ""
    world_size: int = Field(default=1, ge=1)
    cache_salt: str = ""

    @field_validator("keys")
    @classmethod
    def _validate_keys(cls, value: list[EncodedObjectKey]) -> list[EncodedObjectKey]:
        """Reject undecodable keys at request validation (surfaced as 422).

        Args:
            value: The hydrated keys.

        Returns:
            The unchanged keys.

        Raises:
            ValueError: If a key cannot convert into an ``ObjectKey``.
        """
        for encoded in value:
            encoded.to_object_key()
        return value

    @model_validator(mode="after")
    def _validate_one_form(self) -> "DirectoryLookupRequest":
        """Enforce that exactly one lookup form is supplied.

        Returns:
            The unchanged request.

        Raises:
            ValueError: If both or neither of ``keys`` / ``token_ids``
                is supplied, or the tokens form omits ``model_name``.
        """
        if bool(self.keys) == bool(self.token_ids):
            raise ValueError("supply exactly one of 'keys' or 'token_ids'")
        if self.token_ids and not self.model_name:
            raise ValueError("'model_name' is required with 'token_ids'")
        return self


class DirectoryKeyPlacements(BaseModel):
    """Placements and token ids for one resolved key.

    Attributes:
        key: The resolved key, echoed back.
        placements: Known placements; empty when the directory knows nothing
            about the key.
        token_ids: The chunk's token ids; empty when unknown.
    """

    key: EncodedObjectKey
    placements: list[Placement] = Field(default_factory=list)
    token_ids: list[int] = Field(default_factory=list)


class DirectoryLookupResponse(BaseModel):
    """Reply to ``POST /directory/lookup``.

    Attributes:
        chunks: Complete chunks the request resolved to -- the sequence's chunk
            count (tokens form) or the number of requested keys (keys form).
        results: One entry per resolved key, in request order (tokens form:
            ``chunks`` x per-rank fan-out).
    """

    chunks: int = 0
    results: list[DirectoryKeyPlacements] = Field(default_factory=list)


class DirectoryKeyInfo(BaseModel):
    """One listed directory key.

    Attributes:
        key: The listed key.
        placements: The key's placements that matched the listing filters.
        num_tokens: Token ids known for the key's chunk (``0`` = unknown).
    """

    key: EncodedObjectKey
    placements: list[Placement] = Field(default_factory=list)
    num_tokens: int = 0


class DirectoryListResponse(BaseModel):
    """Reply to ``GET /directory/keys``.

    Attributes:
        total: Keys with at least one placement matching the filters.
        keys: The requested page of them, in directory iteration order.
    """

    total: int = 0
    keys: list[DirectoryKeyInfo] = Field(default_factory=list)


class BlendLookupRequest(BaseModel):
    """Body of ``POST /directory/blend-lookup``.

    Unlike ``/directory/lookup`` the query need not be a prefix.

    Attributes:
        tokens_b64: The query tokens, packed via :func:`encode_tokens`
            (base64 little-endian ``uint32``).
    """

    tokens_b64: str = ""

    @field_validator("tokens_b64")
    @classmethod
    def _validate_tokens_b64(cls, value: str) -> str:
        """Reject a malformed token buffer here (422, not a handler-side 500).

        Args:
            value: The base64 ``tokens_b64`` field.

        Returns:
            The unchanged value.

        Raises:
            ValueError: If ``value`` is not valid base64 or not a whole
                number of ``uint32`` tokens.
        """
        decode_tokens(value)
        return value


class BlendMatchModel(BaseModel):
    """Wire form of one blend match (see ``BlendMatch``).

    Attributes:
        chunk_hash: Hex of the matched chunk's ``ObjectKey.chunk_hash``.
        old_st: Its position in the sequence it was stored under
            (re-RoPE source).
        cur_st: Its position in the query (re-RoPE target).
    """

    chunk_hash: str
    old_st: int
    cur_st: int


class BlendLookupResponse(BaseModel):
    """Reply to ``POST /directory/blend-lookup``.

    Attributes:
        matches: Matched chunks, ascending by ``cur_st``. They may overlap in
            the query; the caller resolves overlaps.
    """

    matches: list[BlendMatchModel] = Field(default_factory=list)


class PrefetchRequest(BaseModel):
    """Body of ``POST /cache/prefetches`` on the coordinator.

    Warms one MP server's L1 with the chunks of a token sequence. The
    coordinator forwards the request verbatim to that server, which hashes the
    tokens into per-rank keys.

    Attributes:
        instance_id: Identifier of the target MP server (must be registered).
        model_name: Model whose layout the target uses to allocate L1 buffers.
        world_size: World size selecting the layout and the per-rank fan-out.
        token_ids: Prompt tokens whose complete chunks should be warmed.
        cache_salt: Per-tenant isolation salt applied to the produced keys.
    """

    instance_id: str
    model_name: str
    world_size: int = Field(ge=1)
    token_ids: list[int] = Field(default_factory=list)
    cache_salt: str = ""


class PrefetchResponse(BaseModel):
    """Reply to ``POST /cache/prefetches`` on the coordinator.

    Attributes:
        instance_id: The target MP server the prefetch was submitted to.
        request_id: The server's job id to poll via
            ``GET /cache/prefetches/{instance_id}/{request_id}``. Empty when
            ``status`` is ``"noop"``.
        chunks: Number of whole chunks submitted to warm.
        status: ``"submitted"`` (a job is in flight) or ``"noop"`` (the
            sequence was shorter than one chunk).
    """

    instance_id: str
    request_id: str = ""
    chunks: int = 0
    status: str


class PinRequest(BaseModel):
    """Body of ``POST`` / ``DELETE /cache/pins`` on the coordinator.

    Pinning protects the resolved keys from L2 eviction until unpinned. L2 pins
    are fleet-wide per ``cache_salt``, so no target instance is needed.

    Attributes:
        model_name: Model whose rank fan-out to use when resolving keys.
        world_size: World size selecting the per-rank fan-out.
        token_ids: Prompt tokens whose complete chunks should be (un)pinned.
        cache_salt: Per-tenant isolation salt applied to the produced keys.
    """

    model_name: str
    world_size: int = Field(ge=1)
    token_ids: list[int] = Field(default_factory=list)
    cache_salt: str = ""


class PinResponse(BaseModel):
    """Reply to ``POST`` / ``DELETE /cache/pins`` on the coordinator.

    Attributes:
        requested: Number of whole chunks the token sequence resolved to.
        affected: Number of L2 keys pinned or unpinned; disambiguated by
            ``status``.
        status: ``"pinned"`` / ``"unpinned"``.
    """

    requested: int = 0
    affected: int = 0
    status: str


class DeleteRequest(BaseModel):
    """Body of ``POST /cache/delete`` on the coordinator.

    Attributes:
        instance_id: Identifier of the target MP server (must be registered).
        model_name: Model whose layout the target uses to resolve keys.
        world_size: World size selecting the layout and the per-rank fan-out.
        token_ids: Prompt tokens whose complete chunks should be deleted.
        cache_salt: Per-tenant isolation salt applied to the produced keys.
        tier: Which tier(s) to delete: ``l1``, ``l2``, or ``all`` (both).
        force: When True, delete even locked/pinned keys -- bypasses L1
            locks/pins on the node and the coordinator's L2 pin filter.
    """

    instance_id: str
    model_name: str
    world_size: int = Field(ge=1)
    token_ids: list[int] = Field(default_factory=list)
    cache_salt: str = ""
    tier: Tier = Tier.ALL
    force: bool = False


class DeleteResponse(BaseModel):
    """Reply to ``POST /cache/delete`` on the coordinator.

    Attributes:
        instance_id: The target MP server the request was dispatched to.
        requested: Number of whole chunks the token sequence resolved to.
        affected: Total keys removed across the tiers acted on. A chunk
            resident in both tiers (``tier=all``) counts in each, so this can
            exceed ``requested``, which counts chunks.
        skipped: Total keys refused as locked/pinned (non-force only) -- L1
            keys the node refused plus L2 keys held back for an L2 pin.
        status: ``"deleted"`` / ``"noop"``.
    """

    instance_id: str
    requested: int = 0
    affected: int = 0
    skipped: int = 0
    status: str
