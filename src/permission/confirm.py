"""Human-in-the-loop permission confirmation."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Protocol, TypeAlias

from .types import ConfirmRequest, ConfirmResult

ConfirmationCallback: TypeAlias = Callable[
    [ConfirmRequest], ConfirmResult | Awaitable[ConfirmResult]
]


class ConfirmationHandler(Protocol):
    async def ask(self, request: ConfirmRequest) -> ConfirmResult: ...


class PermissionConfirm:
    """Console confirmation with a 30-second default timeout."""

    def __init__(
        self,
        timeout_ms: int = 30_000,
        callback: ConfirmationCallback | None = None,
    ) -> None:
        self.timeout_ms = timeout_ms
        self.callback = callback

    async def ask(self, request: ConfirmRequest) -> ConfirmResult:
        if self.callback is not None:
            result = self.callback(request)
            if isinstance(result, Awaitable):
                result = await result
            return result

        badges = {
            "low": "\033[32m[LOW]\033[0m",
            "medium": "\033[33m[MEDIUM]\033[0m",
            "high": "\033[31m[HIGH]\033[0m",
            "critical": "\033[41;37m[CRITICAL]\033[0m",
        }
        print(f"\n{badges[request.level]} 权限确认请求")
        print(f"原因: {request.reason}")
        print(request.details)
        print()

        try:
            answer = await asyncio.wait_for(
                asyncio.to_thread(input, "允许执行? (y/n): "),
                timeout=self.timeout_ms / 1000,
            )
        except TimeoutError:
            print("(超时，默认拒绝)")
            return "timeout"
        return "approved" if answer.lower().startswith("y") else "denied"


class CallbackConfirmation(PermissionConfirm):
    """Convenience adapter retained for programmatic confirmation."""

    def __init__(self, callback: ConfirmationCallback, timeout: float | None = None) -> None:
        super().__init__(
            timeout_ms=int(timeout * 1000) if timeout is not None else 30_000,
            callback=callback,
        )


class DenyConfirmation:
    async def ask(self, request: ConfirmRequest) -> ConfirmResult:
        return "denied"
