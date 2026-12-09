"""Optional controlled-example endpoints; evaluation uses normal Studio routes."""

import asyncio
import logging
from fastapi import APIRouter, HTTPException
from pydantic import Field
from starlette.concurrency import run_in_threadpool

from studio_data.contracts import Contract
from studio_data.generation import (GenerationSpec, generation_capabilities, preview_generation,
                                    publish_generation, stop_generations)

router = APIRouter(prefix="/api/generation", tags=["generation"])
LOGGER = logging.getLogger(__name__)
UNAVAILABLE_DETAIL = (
    "The controlled-example generator is unavailable or busy. Retry after the current operation finishes; "
    "check the Studio server log and the optional environment installed by python3 scripts/studio.py setup --generation."
)


class PublishGeneration(Contract):
    spec: GenerationSpec
    expected_fingerprint: str = Field(pattern=r"^[a-f0-9]{64}$")


async def _call(function, *args):
    try:
        return await run_in_threadpool(function, *args)
    except asyncio.CancelledError:
        await run_in_threadpool(stop_generations, closing=False)
        raise
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (RuntimeError, OSError) as exc:
        LOGGER.warning("Controlled-example operation could not complete", exc_info=exc)
        raise HTTPException(status_code=409, detail=UNAVAILABLE_DETAIL) from exc


@router.get("/capabilities")
async def capabilities():
    result = await _call(generation_capabilities)
    if not result["available"]:
        LOGGER.warning("Controlled-example capability unavailable: %s", result.get("reason"))
        result = dict(result, reason=UNAVAILABLE_DETAIL)
    return result


@router.post("/preview")
async def preview(body: GenerationSpec):
    return await _call(preview_generation, body)


@router.post("/publish")
async def publish(body: PublishGeneration):
    return await _call(publish_generation, body.spec, body.expected_fingerprint)
