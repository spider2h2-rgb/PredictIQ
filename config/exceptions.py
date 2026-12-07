"""Consistent DRF exception handling and structured error logging."""

import logging

from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import exception_handler

logger = logging.getLogger("predictiq.api")


def custom_exception_handler(exc, context):
    """Wrap DRF exceptions in a consistent JSON envelope and log server errors."""
    response = exception_handler(exc, context)
    view_name = context.get("view").__class__.__name__ if context.get("view") else "UnknownView"

    if response is not None:
        return Response(
            {
                "error": True,
                "status_code": response.status_code,
                "detail": response.data,
            },
            status=response.status_code,
            headers=getattr(response, "headers", None),
        )

    logger.exception("Unhandled API exception in %s: %s", view_name, exc)
    return Response(
        {
            "error": True,
            "status_code": status.HTTP_500_INTERNAL_SERVER_ERROR,
            "detail": "An internal server error occurred.",
        },
        status=status.HTTP_500_INTERNAL_SERVER_ERROR,
    )
