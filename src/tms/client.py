"""Resilient async client for the Dellivery TMS sandbox (M2).

Verified TMS behaviour (Part 1 probes): `GET /v1/ndr?page=&per_page=50`
returns `{data, page, per_page, total, next_page}` (`next_page` null at the
end); 30 req/min/key with `429 + Retry-After`; random 500s; writes accept an
`Idempotency-Key` header and dedupe on it.

Layers: (1) sliding-window rate limiter (default 28/min, buffer under 30),
(2) exponential backoff + jitter on 429/5xx/transport errors — never on
4xx client errors, (3) pagination generator, (4) single-attempt write
sends via `send_write`, whose retry policy is owned by
src.tms.writes.IdempotentWriter (read-before-retry), NOT by blind retries.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections import deque
from collections.abc import AsyncGenerator, Callable
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

RETRYABLE_STATUS = {429, 500, 502, 503, 504}
# TransportError covers ConnectError/ConnectTimeout, ReadTimeout,
# RemoteProtocolError, ReadError/WriteError, PoolTimeout.
RETRYABLE_EXCEPTIONS = (httpx.TransportError,)


class TMSClientError(Exception):
    """Non-retryable TMS rejection (400/401/403/404/422...)."""

    def __init__(self, message: str, *, status_code: int | None = None, body: Any = None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body


class TMSUnavailableError(TMSClientError):
    """Retryable failures exhausted all attempts."""


class SlidingWindowRateLimiter:
    """In-process limiter (single-instance use). For serverless fleets use
    src.db.rate_limit.DatabaseRateLimiter, which shares state via Postgres."""

    def __init__(
        self,
        max_requests: int = 28,
        window_seconds: float = 60.0,
        *,
        time_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], Any] = asyncio.sleep,
    ) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._time_fn = time_fn
        self._sleep_fn = sleep_fn
        self._hits: deque[float] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        while True:
            async with self._lock:
                now = self._time_fn()
                cutoff = now - self.window_seconds
                while self._hits and self._hits[0] <= cutoff:
                    self._hits.popleft()
                if len(self._hits) < self.max_requests:
                    self._hits.append(now)
                    return
                wait = (self._hits[0] + self.window_seconds) - now
            await self._sleep_fn(max(wait, 0.001))


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())


def _decode(resp: httpx.Response) -> dict:
    try:
        body = resp.json()
    except ValueError:
        return {"raw": resp.text[:500]}
    return body if isinstance(body, dict) else {"data": body}


class TMSClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        rate_limiter: Any = None,
        max_attempts: int = 5,
        base_delay: float = 0.5,
        max_delay: float = 30.0,
        timeout: httpx.Timeout | None = None,
        sleep_fn: Callable[[float], Any] = asyncio.sleep,
        jitter_fn: Callable[[float, float], float] = random.uniform,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.max_delay = max_delay
        self._sleep_fn = sleep_fn
        self._jitter_fn = jitter_fn
        self.rate_limiter = rate_limiter or SlidingWindowRateLimiter()
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=timeout or httpx.Timeout(connect=3.0, read=10.0, write=10.0, pool=3.0),
            transport=transport,
            headers={"Authorization": f"Bearer {api_key}"},
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> "TMSClient":
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()

    def _backoff(self, attempt: int) -> float:
        """attempt is 0-based: base * 2**attempt * U(0.5, 1.5), capped."""
        return min(self.max_delay, self.base_delay * (2**attempt)) * self._jitter_fn(0.5, 1.5)

    async def _send_once(
        self, method: str, path: str, *, params=None, json=None, headers=None
    ) -> httpx.Response:
        await self.rate_limiter.acquire()
        return await self._client.request(method, path, params=params, json=json, headers=headers)

    async def request(
        self, method: str, path: str, *, params=None, json=None, headers=None,
        max_attempts: int | None = None,
    ) -> dict:
        """Request with retries on 429/5xx/transport errors. 4xx (except 429)
        raises TMSClientError immediately — client bugs are not retried."""
        attempts = max_attempts or self.max_attempts
        last_exc: Exception | None = None
        for attempt in range(attempts):
            try:
                resp = await self._send_once(method, path, params=params, json=json, headers=headers)
            except RETRYABLE_EXCEPTIONS as exc:
                last_exc = exc
                if attempt + 1 < attempts:
                    await self._sleep_fn(self._backoff(attempt))
                    continue
                raise TMSUnavailableError(f"TMS unreachable after {attempts} attempts: {exc}") from exc
            if resp.status_code in RETRYABLE_STATUS:
                if attempt + 1 < attempts:
                    delay = _parse_retry_after(resp.headers.get("Retry-After"))
                    await self._sleep_fn(delay if delay is not None else self._backoff(attempt))
                    continue
                raise TMSUnavailableError(
                    f"TMS returned {resp.status_code} after {attempts} attempts",
                    status_code=resp.status_code, body=_decode(resp),
                )
            if resp.status_code >= 400:
                raise TMSClientError(
                    f"TMS {method} {path} -> {resp.status_code}",
                    status_code=resp.status_code, body=_decode(resp),
                )
            return _decode(resp)
        raise TMSUnavailableError(f"TMS request failed: {last_exc}")

    # ---- reads -----------------------------------------------------------

    async def aiter_ndrs(
        self, *, status: str = "open", per_page: int = 50, max_pages: int | None = None
    ) -> AsyncGenerator[list[dict], None]:
        """Yield NDR pages until `next_page` is null (actual TMS shape)."""
        page: int | None = 1
        fetched = 0
        while page is not None:
            data = await self.request(
                "GET", "/v1/ndr",
                params={"status": status, "page": page, "per_page": per_page},
            )
            items = data.get("data") or data.get("items") or []
            fetched += 1
            yield items
            nxt = data.get("next_page")
            if nxt is None or not items:
                break
            if max_pages is not None and fetched >= max_pages:
                break
            if nxt == page:  # defensive: no progress -> stop, don't spin
                break
            page = int(nxt)

    async def fetch_all_ndrs(self, **kwargs) -> list[dict]:
        all_ndrs: list[dict] = []
        async for items in self.aiter_ndrs(**kwargs):
            all_ndrs.extend(items)
        return all_ndrs

    async def get_shipment(self, awb: str) -> dict:
        return await self.request("GET", f"/v1/shipments/{awb}")

    async def get_pincode(self, pincode: str) -> dict:
        return await self.request("GET", f"/v1/pincodes/{pincode}")

    # ---- writes (single attempt; IdempotentWriter owns retries) ---------

    async def send_write(
        self, path: str, payload: dict, *, idempotency_key: str
    ) -> tuple[int, dict]:
        """One POST with the Idempotency-Key header. Returns (status, body)
        for any HTTP response; transport exceptions propagate to the caller
        so it can read-before-retry instead of blindly re-sending."""
        resp = await self._send_once(
            "POST", path, json=payload,
            headers={"Idempotency-Key": idempotency_key},
        )
        return resp.status_code, _decode(resp)

    async def schedule_reattempt(self, awb, date, slot, note, *, idempotency_key):
        return await self.send_write(
            f"/v1/shipments/{awb}/reattempt",
            {"date": date, "slot": slot, "note": note},
            idempotency_key=idempotency_key,
        )

    async def update_address(self, awb, *, line1, landmark, city, pincode, idempotency_key):
        return await self.send_write(
            f"/v1/shipments/{awb}/address",
            {"line1": line1, "landmark": landmark, "city": city, "pincode": pincode},
            idempotency_key=idempotency_key,
        )

    async def switch_prepaid(self, awb, *, idempotency_key):
        return await self.send_write(
            f"/v1/shipments/{awb}/payment-mode", {"mode": "prepaid"},
            idempotency_key=idempotency_key,
        )

    async def confirm_rto(self, awb, reason, *, idempotency_key):
        return await self.send_write(
            f"/v1/shipments/{awb}/rto", {"reason": reason},
            idempotency_key=idempotency_key,
        )

    async def opt_out(self, awb, *, idempotency_key):
        return await self.send_write(
            f"/v1/shipments/{awb}/opt-out", {}, idempotency_key=idempotency_key,
        )
