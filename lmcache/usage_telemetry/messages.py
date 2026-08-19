# SPDX-License-Identifier: Apache-2.0
"""Wire schema for usage-telemetry messages.

One dataclass per message: the class name is the wire ``message_type``,
``ENDPOINT`` names the stats-server endpoint, and fields are the flat,
JSON-serializable payload keys (lists joined into delimited strings).
Identity keys and ``deployment_mode`` are stamped by
:func:`lmcache.usage_telemetry.transport.build_usage_payload`. See
``README.md`` for the schema contract.
"""

# Future
from __future__ import annotations

# Standard
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, ClassVar

# Third Party
import torch

# First Party
from lmcache import torch_device_type

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.config import LMCacheEngineConfig
    from lmcache.v1.distributed.config import StorageManagerConfig
    from lmcache.v1.metadata import LMCacheMetadata
    from lmcache.v1.multiprocess.config import MPServerConfig


USAGE_SCHEMA_VERSION = 1
"""Stamped on every payload; bump only when an existing field changes meaning."""


class DeploymentMode(Enum):
    """Which deployment mode produced a payload; sent as ``deployment_mode``."""

    SINGLE_PROCESS = "single_process"
    """LMCache runs inside the serving engine."""

    MP_SERVER = "mp_server"
    """LMCache runs as a standalone multiprocess cache server."""


@dataclass
class UsageMessage:
    """Base of every wire message; subclasses set :attr:`ENDPOINT`."""

    ENDPOINT: ClassVar[str] = "context"
    """Stats-server endpoint this message POSTs to."""


@dataclass
class EnvMessage(UsageMessage):
    """Hardware and platform environment, sent once at startup.

    Integer fields use ``0`` for unknown.
    """

    provider: str
    num_cpu: int
    cpu_type: str
    cpu_family_model_stepping: str
    total_memory: int
    architecture: tuple[str, str]
    platforms: str
    gpu_count: int
    gpu_type: str
    gpu_memory_per_device: int
    source: str


@dataclass
class EngineMessage(UsageMessage):
    """Config snapshot of a single-process engine, sent at startup."""

    chunksize: int
    local_device: str
    max_local_cache_size: int
    remote_url: str | None
    remote_serde: str | None
    pipelined_backend: bool
    save_decode_cache: bool
    enable_blending: bool
    blend_recompute_ratio: float
    blend_min_tokens: int
    model_name: str
    world_size: int
    worker_id: int
    kv_dtype: torch.dtype
    kv_shape: tuple[int, int, int, int, int]

    @classmethod
    def from_config(
        cls, config: LMCacheEngineConfig, metadata: LMCacheMetadata
    ) -> EngineMessage:
        """Build the message from engine config and metadata.

        Args:
            config: Engine configuration to snapshot.
            metadata: Engine metadata (model, world size, kv layout).

        Returns:
            The populated message.
        """
        return cls(
            chunksize=config.chunk_size,
            local_device="cpu" if config.local_cpu else torch_device_type,
            max_local_cache_size=int(config.max_local_cpu_size),
            remote_url=config.remote_url,
            remote_serde=config.remote_serde,
            pipelined_backend=False,
            save_decode_cache=config.save_decode_cache,
            enable_blending=config.enable_blending,
            blend_recompute_ratio=0.15,
            blend_min_tokens=config.blend_min_tokens,
            model_name=metadata.model_name,
            world_size=metadata.world_size,
            worker_id=metadata.worker_id,
            kv_dtype=metadata.kv_dtype,
            kv_shape=metadata.kv_shape,
        )


@dataclass
class MetadataMessage(UsageMessage):
    """Process start time and uptime, sent once at single-process startup."""

    start_time: str
    duration: float


@dataclass
class MPServerMessage(UsageMessage):
    """Config snapshot of an MP cache server, sent once at startup.

    The operator-facing ``instance_id`` is omitted: it can be identifying.
    """

    lmcache_version: str
    chunk_size: int
    hash_algorithm: str
    engine_type: str
    enable_segmented_prefix: bool
    supported_transfer_mode: str
    separate_object_groups: bool
    max_gpu_workers: int
    max_cpu_workers: int
    p2p_enabled: bool
    l1_size_bytes: int
    l1_medium: str
    l1_shm_enabled: bool
    eviction_policy: str
    l2_adapter_types: str
    l2_serde_types: str
    l2_store_policy: str
    l2_prefetch_policy: str

    @classmethod
    def from_configs(
        cls,
        mp_config: MPServerConfig,
        storage_manager_config: StorageManagerConfig,
    ) -> MPServerMessage:
        """Build the message from the MP server and storage configurations.

        Args:
            mp_config: MP server configuration.
            storage_manager_config: Storage manager configuration.

        Returns:
            The populated message. ``l1_medium`` is ``"dram"``, ``"gds"``, or
            ``"dram+devdax"``; ``l2_adapter_types`` is comma-joined adapter
            type names (empty when no L2 is configured); ``l2_serde_types``
            is comma-joined and positionally aligned with it, empty where an
            adapter has no serde.
        """
        # Imported lazily: single-process deployments never load this stack.
        # First Party
        from lmcache import __version__
        from lmcache.v1.distributed.config import configured_l1_capacity_bytes
        from lmcache.v1.distributed.l2_adapters.config import (
            get_type_name_for_config,
        )

        l1_config = storage_manager_config.l1_manager_config
        memory_config = l1_config.memory_config
        # Shared derivation keeps this and the fleet memory view in agreement.
        l1_size_bytes = sum(configured_l1_capacity_bytes(l1_config).values())
        if l1_config.gds_l1_config is not None:
            l1_medium = "gds"
        else:
            l1_medium = "dram+devdax" if memory_config.devdax_path else "dram"
        adapter_configs = storage_manager_config.l2_adapter_config.adapters
        l2_adapter_types = ",".join(
            get_type_name_for_config(adapter_config)
            for adapter_config in adapter_configs
        )
        l2_serde_types = ",".join(
            adapter_config.serde_config.type
            if adapter_config.serde_config is not None
            else ""
            for adapter_config in adapter_configs
        )
        return cls(
            lmcache_version=__version__,
            chunk_size=mp_config.chunk_size,
            hash_algorithm=mp_config.hash_algorithm,
            engine_type=mp_config.engine_type,
            enable_segmented_prefix=mp_config.enable_segmented_prefix,
            supported_transfer_mode=mp_config.supported_transfer_mode,
            separate_object_groups=mp_config.separate_object_groups,
            max_gpu_workers=mp_config.max_gpu_workers,
            max_cpu_workers=mp_config.max_cpu_workers,
            p2p_enabled=mp_config.p2p_config.enabled,
            l1_size_bytes=l1_size_bytes,
            l1_medium=l1_medium,
            l1_shm_enabled=bool(memory_config.shm_name),
            eviction_policy=storage_manager_config.eviction_config.eviction_policy,
            l2_adapter_types=l2_adapter_types,
            l2_serde_types=l2_serde_types,
            l2_store_policy=storage_manager_config.store_policy,
            l2_prefetch_policy=storage_manager_config.prefetch_policy,
        )


@dataclass
class L2ConnectorUsageMessage(UsageMessage):
    """Interval usage of one L2 adapter type on an MP cache server.

    One message per adapter type per flush interval; all messages of a flush
    share a ``sequence_number``. Key counts are chunks, not tokens.
    """

    ENDPOINT: ClassVar[str] = "l2-usage"

    l2_name: str
    """Adapter type name from the factory registry (e.g. ``"dax"``)."""
    active_seconds: float
    """Seconds of this interval the type was active; a sub-interval
    add/remove rounds to the full interval."""
    interval_stored_bytes: int
    interval_store_succeeded_keys: int
    interval_store_failed_keys: int
    interval_load_submitted_keys: int
    interval_load_submitted_bytes: int
    """Bytes requested from L2; load completions carry no byte count."""
    bytes_used: int
    """Bytes held by this type; ``-1`` when the probe was unavailable."""
    capacity_bytes: int
    """Summed capacity of capacity-bounded adapters; ``0`` when all are
    unbounded or unknown."""
    unbounded_adapters: int
    """Adapters of this type with unknown capacity; nonzero means
    ``bytes_used / capacity_bytes`` is not a meaningful ratio."""
    sequence_number: int
    uptime_seconds: float
    """Seconds since the reporting process started."""


@dataclass
class L1UsageMessage(UsageMessage):
    """Interval occupancy of an MP cache server's L1 pool, probed at flush."""

    ENDPOINT: ClassVar[str] = "l1-usage"

    active_seconds: float
    """Seconds covered by this interval."""
    bytes_used: int
    """Bytes held in L1; ``-1`` when the probe failed."""
    capacity_bytes: int
    """L1 pool capacity in bytes; ``0`` when the probe failed."""
    sequence_number: int
    uptime_seconds: float
    """Seconds since the reporting process started."""


@dataclass
class ContinuousContextMessage(UsageMessage):
    """Interval counters flushed by the continuous reporters.

    Sent by both deployment modes. ``interval_num_hit_tokens`` counts tokens
    actually served from LMCache; ``interval_stored_kv_size`` is exact bytes
    in MP mode and a kv-bytes-per-token estimate in single-process mode.
    """

    ENDPOINT: ClassVar[str] = "cache-usage"

    interval_num_stored_tokens: int
    interval_num_hit_tokens: int
    interval_stored_kv_size: int
    sequence_number: int
    uptime_seconds: float
    """Seconds since the reporting process started."""


@dataclass
class CacheLifespanMessage(UsageMessage):
    """Cache-entry lifespan histogram, flushed with each continuous report.

    Single-process mode only; measures the store-to-reuse gap per reused chunk.
    """

    ENDPOINT: ClassVar[str] = "cache-lifespan"

    cache_lifespan_histogram: dict[float, int]
    """Bucket lower bound (minutes) to sample count; numeric keys become
    strings on the wire."""
    sequence_number: int
    uptime_seconds: float
    """Seconds since the reporting process started."""
