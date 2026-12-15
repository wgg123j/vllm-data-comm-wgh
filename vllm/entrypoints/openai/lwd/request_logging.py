# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Log unsupported edge requests that never reach EngineCore."""

from fastapi import FastAPI
from starlette.routing import get_route_path
from starlette.types import Receive, Scope, Send

from vllm.lwd_logger import lwd_logger


def install_lwd_route_logging(app: FastAPI) -> None:
    # Only unmatched routes reach this fallback. Keep the original 404 response.
    fallback = app.router.default

    async def log_unmatched(scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] == "http"
            and scope["method"] == "POST"
            and get_route_path(scope) == "/v1/embeddings"
        ):
            lwd_logger.error(
                "[Lwd][edge-api] POST /v1/embeddings rejected: route not "
                "registered (404); pooling request did not reach EngineCore"
            )
        await fallback(scope, receive, send)

    app.router.default = log_unmatched
