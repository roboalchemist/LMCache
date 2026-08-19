# SPDX-License-Identifier: Apache-2.0
"""Typed per-app context for the coordinator's HTTP handlers.

Handlers resolve a single :class:`CoordinatorContext` via :func:`get_context`;
``create_app`` builds it complete. The outbound HTTP client is not part of it
because it must bind to the running event loop: the lifespan parks it on
``app.state``, reachable via :func:`get_outbound_client`.
"""

# Standard
from dataclasses import dataclass

# Third Party
from fastapi import Request
import httpx

# First Party
from lmcache.v1.mp_coordinator.controllers.eviction_controller import (
    FleetEvictionController,
)
from lmcache.v1.mp_coordinator.controllers.memory_usage import MemoryUsageTracker
from lmcache.v1.mp_coordinator.controllers.prefetch_manager import PrefetchManager
from lmcache.v1.mp_coordinator.ingest.event_gate import EventGate
from lmcache.v1.mp_coordinator.key_directory import KeyDirectory
from lmcache.v1.mp_coordinator.registry import InstanceRegistry
from lmcache.v1.mp_coordinator.server_config import ServerConfigRegistry
from lmcache.v1.multiprocess.token_hasher import TokenHasher


@dataclass
class CoordinatorContext:
    """Shared collaborators the coordinator's HTTP handlers operate on.

    Attributes:
        registry: Fleet membership (``MPInstance`` by ``instance_id``).
        eviction_controller: Fleet L2 eviction loop; owns ``.quota``,
            ``.usage``, and the L2 pin set.
        prefetch_manager: Warm-prefetch proxy to MP servers.
        token_hasher: Resolves ``token_ids`` to object keys, configured to
            match the fleet's ``chunk_size`` / ``hash_algorithm``.
        key_directory: Fleet-wide key → placements directory, eventually
            consistent with MP-server cache events.
        event_gate: Ingest entry point for the fleet cache-event stream.
        memory_usage: Per-``(instance, tier, backend)`` byte usage; the
            numerator of a memory-pressure reading.
        server_config: Declared module capacities per MP server, the
            denominator. Populated at registration.
    """

    registry: InstanceRegistry
    eviction_controller: FleetEvictionController
    prefetch_manager: PrefetchManager
    token_hasher: TokenHasher
    key_directory: KeyDirectory
    event_gate: EventGate
    memory_usage: MemoryUsageTracker
    server_config: ServerConfigRegistry


def get_context(request: Request) -> CoordinatorContext:
    """Return the per-app :class:`CoordinatorContext`.

    Args:
        request: The FastAPI request whose ``app.state`` carries the context.

    Returns:
        The shared :class:`CoordinatorContext`.

    Raises:
        RuntimeError: If the context is not initialized.
    """
    ctx = getattr(request.app.state, "ctx", None)
    if ctx is None:
        raise RuntimeError("coordinator context not initialized")
    return ctx


def get_outbound_client(request: Request) -> httpx.AsyncClient:
    """Return the lifespan-bound outbound client.

    Args:
        request: The FastAPI request.

    Returns:
        The shared outbound :class:`httpx.AsyncClient`.

    Raises:
        RuntimeError: If accessed before the lifespan filled it in.
    """
    client = getattr(request.app.state, "outbound_client", None)
    if client is None:
        raise RuntimeError("outbound client not initialized")
    return client
