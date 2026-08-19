# SPDX-License-Identifier: Apache-2.0
"""mp-server-side coordinator registration helpers.

An MP server joins the coordinator over plain HTTP with a caller-provided
``httpx.AsyncClient`` and the shared :mod:`schemas` models; there is no client
object. The MP server's FastAPI lifespan runs :func:`keep_registered` as a task
and cancels it on shutdown. It is best-effort and never fatal to the server.
"""

# Standard
from collections.abc import Callable, Sequence
import asyncio
import contextlib

# Third Party
from pydantic import ValidationError
import httpx

# First Party
from lmcache.logging import init_logger
from lmcache.v1.distributed.api import ModuleMemoryCapacity
from lmcache.v1.mp_coordinator.schemas import (
    ModuleCapacityModel,
    RegisterRequest,
    RegisterResponse,
)
from lmcache.v1.rpc_utils import get_ip

logger = init_logger(__name__)

_DEFAULT_HEARTBEAT_INTERVAL = 5.0


def _no_memory_capacities() -> Sequence[ModuleMemoryCapacity]:
    """Default capacity probe: declares nothing."""
    return ()


async def register(
    client: httpx.AsyncClient,
    base_url: str,
    *,
    http_port: int,
    advertise_ip: str,
    instance_id: str = "",
    p2p_advertised_url: str = "",
    mq_port: int = 0,
    memory_capacities: Sequence[ModuleMemoryCapacity] = (),
) -> str:
    """Register an MP server with the coordinator and return its id.

    Args:
        client: The HTTP client to send with.
        base_url: Coordinator base URL (e.g. ``http://host:9300``).
        http_port: This MP server's HTTP port to advertise.
        advertise_ip: IP the coordinator should reach this server at.
        instance_id: Desired id; empty lets the coordinator assign one.
        p2p_advertised_url: Transfer-channel URL for P2P; empty when disabled.
        mq_port: ZMQ message-queue port for P2P lookup RPCs; 0 when disabled.
        memory_capacities: Per-compartment memory capacities. Empty declares
            nothing, so the coordinator reports usage with no pressure ratio.

    Returns:
        The registered instance id (coordinator-assigned if ``instance_id`` was
        empty).

    Raises:
        httpx.HTTPError: If the request fails or returns a non-2xx status.
    """
    body = RegisterRequest(
        instance_id=instance_id,
        ip=advertise_ip,
        http_port=http_port,
        p2p_advertised_url=p2p_advertised_url,
        mq_port=mq_port,
        memory_modules=[
            ModuleCapacityModel(
                tier=capacity.tier,
                backend=capacity.backend,
                capacity_bytes=capacity.capacity_bytes,
                shared=capacity.shared,
            )
            for capacity in memory_capacities
        ],
    )
    response = await client.post(
        f"{base_url}/instances", json=body.model_dump(mode="json")
    )
    response.raise_for_status()
    return RegisterResponse.model_validate(response.json()).instance_id


async def keep_registered(
    client: httpx.AsyncClient,
    coordinator_url: str,
    *,
    http_port: int,
    instance_id: str = "",
    advertise_ip: str = "",
    heartbeat_interval: float = _DEFAULT_HEARTBEAT_INTERVAL,
    p2p_advertised_url: str = "",
    mq_port: int = 0,
    memory_capacities: Callable[[], Sequence[ModuleMemoryCapacity]] = (
        _no_memory_capacities
    ),
) -> None:
    """Register, heartbeat on a timer, and deregister on cancellation.

    Run as an asyncio task and cancelled on shutdown. Transient failures are
    logged and retried on the next tick with the current id kept, so no
    duplicate registrations. The id is rebuilt only on a ``404`` or after a
    failed initial registration.

    Args:
        client: The HTTP client to send with.
        coordinator_url: Coordinator base URL.
        http_port: This MP server's HTTP port to advertise.
        instance_id: Desired id; empty lets the coordinator assign one.
        advertise_ip: IP the coordinator should reach this server at; defaults to
            the machine's outbound IP.
        heartbeat_interval: Seconds between heartbeats.
        p2p_advertised_url: Transfer-channel URL for P2P; empty when disabled.
        mq_port: ZMQ message-queue port for P2P lookup RPCs; 0 when disabled.
        memory_capacities: Probe for per-compartment memory capacities, called
            once per registration so re-registration republishes the topology
            as it is then. An empty sequence declares nothing.
    """
    base_url = coordinator_url.rstrip("/")
    ip = advertise_ip or get_ip()
    assigned_id: str | None = None
    try:
        while True:
            try:
                if assigned_id is None:
                    assigned_id = await register(
                        client,
                        base_url,
                        http_port=http_port,
                        advertise_ip=ip,
                        instance_id=instance_id,
                        p2p_advertised_url=p2p_advertised_url,
                        mq_port=mq_port,
                        memory_capacities=memory_capacities(),
                    )
                    logger.info("Registered with coordinator as %s", assigned_id)
                else:
                    response = await client.put(
                        f"{base_url}/instances/{assigned_id}/heartbeat"
                    )
                    if response.status_code == 404:
                        # Coordinator forgot us; re-register next tick.
                        logger.info(
                            "Coordinator no longer knows %s; re-registering",
                            assigned_id,
                        )
                        assigned_id = None
                    else:
                        response.raise_for_status()
            except (httpx.HTTPError, ValueError, ValidationError) as e:
                # Keep the id so the next tick retries and shutdown can still
                # deregister. ValueError/ValidationError cover schema skew.
                logger.warning("Coordinator registration/heartbeat failed: %s", e)
            await asyncio.sleep(heartbeat_interval)
    finally:
        if assigned_id is not None:
            with contextlib.suppress(httpx.HTTPError, asyncio.CancelledError):
                await client.delete(f"{base_url}/instances/{assigned_id}")
