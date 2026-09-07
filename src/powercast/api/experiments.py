"""Read-only benchmark endpoints, independent of the inference and run store."""

import logging
from functools import lru_cache

from fastapi import APIRouter, HTTPException

from powercast.serving.experiment_data import ExperimentStore
from powercast.serving.regional_ridge import utc_origin

LOGGER = logging.getLogger(__name__)


def experiment_router(path):
    router = APIRouter(prefix="/experiments", tags=["Development benchmark"])

    @lru_cache(maxsize=1)
    def store():
        return ExperimentStore(path)

    def unavailable(exc):
        LOGGER.error("Experiment snapshot unavailable", exc_info=exc)
        return HTTPException(
            503,
            "Regional experiments unavailable. "
            "Prepare the experiment snapshot and restart the API.",
        )

    @router.get("/catalog")
    def catalog():
        try:
            return store().catalog()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise unavailable(exc) from exc

    @router.get("/forecast")
    def forecast(origin: str):
        try:
            origin = utc_origin(origin).isoformat()
        except (ValueError, TypeError) as exc:
            raise HTTPException(422, str(exc)) from exc
        try:
            return store().forecast(origin)
        except LookupError as exc:
            if isinstance(exc, KeyError):
                raise unavailable(exc) from exc
            raise HTTPException(422, str(exc)) from exc
        except (OSError, ValueError, TypeError) as exc:
            raise unavailable(exc) from exc

    return router
