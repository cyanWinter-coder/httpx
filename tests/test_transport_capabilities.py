"""
Tests for the transport capability contract, idempotent closing, and
uniform mapping of transport exceptions to `httpx.TransportError`.
"""

from __future__ import annotations

import asyncio
import dataclasses
import typing

import anyio
import pytest

import httpx


def hello_world(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, text="Hello, world!")


# ---------------------------------------------------------------------------
# Capability declaration
# ---------------------------------------------------------------------------


def test_transport_capabilities_default_to_unsafe() -> None:
    assert httpx.BaseTransport.replayable is False
    assert httpx.BaseTransport.cancellable is False
    assert httpx.AsyncBaseTransport.replayable is False
    assert httpx.AsyncBaseTransport.cancellable is False

    assert httpx.BaseTransport().capabilities == httpx.TransportCapabilities()
    assert httpx.AsyncBaseTransport().capabilities == httpx.TransportCapabilities()


def test_transport_capabilities_value_object_is_frozen() -> None:
    capabilities = httpx.TransportCapabilities(replayable=True, cancellable=True)
    assert capabilities.replayable is True
    assert capabilities.cancellable is True
    with pytest.raises(dataclasses.FrozenInstanceError):
        capabilities.replayable = False  # type: ignore[misc]


def test_mock_transport_declares_replayable_and_cancellable() -> None:
    transport = httpx.MockTransport(hello_world)
    assert transport.replayable is True
    assert transport.cancellable is True
    assert transport.capabilities == httpx.TransportCapabilities(
        replayable=True, cancellable=True
    )


def test_default_transports_declare_capabilities() -> None:
    sync_transport = httpx.HTTPTransport()
    try:
        assert sync_transport.replayable is True
        assert sync_transport.cancellable is True
        assert sync_transport.capabilities == httpx.TransportCapabilities(
            replayable=True, cancellable=True
        )
    finally:
        sync_transport.close()

    async_transport = httpx.AsyncHTTPTransport()

    async def close_async() -> None:
        await async_transport.aclose()

    asyncio.run(close_async())
    assert async_transport.replayable is True
    assert async_transport.cancellable is True
    assert async_transport.capabilities.cancellable is True


def test_in_process_app_transports_keep_app_exception_passthrough() -> None:
    async def asgi_app(scope: object, receive: object, send: object) -> None:
        raise RuntimeError("asgi app failure")

    def wsgi_app(environ: object, start_response: object) -> typing.Iterable[bytes]:
        raise ValueError("wsgi app failure")
        yield b""  # pragma: no cover

    assert httpx.ASGITransport(app=asgi_app)._normalize_transport_exceptions is False
    assert httpx.WSGITransport(app=wsgi_app)._normalize_transport_exceptions is False


# ---------------------------------------------------------------------------
# Replayable request bodies
# ---------------------------------------------------------------------------


def test_mock_transport_buffers_body_and_allows_replay() -> None:
    seen: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.content)
        return httpx.Response(200, content=request.content)

    transport = httpx.MockTransport(handler)
    request = httpx.Request(
        "POST", "https://example.org/", content=iter([b"Example ", b"body"])
    )

    first = transport.handle_request(request)
    assert first.content == b"Example body"

    # The same request instance can be handled again because `read()` buffered
    # the consumed iterator and replaced the stream with a `ByteStream`.
    second = transport.handle_request(request)
    assert second.content == b"Example body"
    assert seen == [b"Example body", b"Example body"]


# ---------------------------------------------------------------------------
# Uniform exception mapping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "exc",
    [
        ValueError("value boom"),
        RuntimeError("runtime boom"),
        KeyError("key"),
        OSError("os"),
    ],
)
def test_custom_sync_transport_exception_is_mapped_to_transport_error(
    exc: Exception,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise exc

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(httpx.TransportError) as exc_info:
            client.get("https://example.org/")

        mapped = exc_info.value
        assert mapped.__cause__ is exc
        assert isinstance(mapped, httpx.RequestError)
        assert mapped.request.method == "GET"
        assert str(mapped) == str(exc)
    finally:
        client.close()


def test_custom_transport_exception_without_message_uses_class_name() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise RuntimeError()

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(httpx.TransportError) as exc_info:
            client.get("https://example.org/")

    assert str(exc_info.value) == "RuntimeError"
    assert isinstance(exc_info.value.__cause__, RuntimeError)


@pytest.mark.anyio
async def test_custom_async_transport_exception_is_mapped_to_transport_error() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise ValueError("async boom")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(httpx.TransportError) as exc_info:
            await client.get("https://example.org/")

    mapped = exc_info.value
    assert isinstance(mapped.__cause__, ValueError)
    assert str(mapped.__cause__) == "async boom"
    assert mapped.request.url == "https://example.org/"


def test_existing_httpx_transport_error_is_not_rewrapped() -> None:
    error = httpx.ConnectError("already an httpx error")

    def handler(request: httpx.Request) -> httpx.Response:
        raise error

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(httpx.ConnectError) as exc_info:
            client.get("https://example.org/")

    assert exc_info.value is error
    assert exc_info.value.request is not None


def test_stream_consumed_is_not_mapped_to_transport_error() -> None:
    # `StreamConsumed` is the contract for a request body that cannot be
    # replayed, and must retain its specific type.
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.StreamConsumed()

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(httpx.StreamConsumed):
            client.post(
                "https://example.org/",
                content=iter([b"one", b"two"]),
                follow_redirects=True,
            )


# ---------------------------------------------------------------------------
# Idempotent closing
# ---------------------------------------------------------------------------


def test_mock_transport_close_is_idempotent() -> None:
    transport = httpx.MockTransport(hello_world)
    transport.close()
    transport.close()

    async def close_async() -> None:
        await transport.aclose()
        await transport.aclose()

    asyncio.run(close_async())


def test_http_transport_close_is_idempotent_and_closes_pool_once() -> None:
    transport = httpx.HTTPTransport()
    close_calls = 0
    original_pool_close = transport._pool.close

    def counting_close() -> None:
        nonlocal close_calls
        close_calls += 1
        original_pool_close()

    transport._pool.close = counting_close  # type: ignore[method-assign]

    transport.close()
    transport.close()
    assert close_calls == 1


def test_async_http_transport_aclose_is_idempotent_and_closes_pool_once() -> None:
    transport = httpx.AsyncHTTPTransport()
    close_calls = 0
    original_pool_aclose = transport._pool.aclose

    async def counting_aclose() -> None:
        nonlocal close_calls
        close_calls += 1
        await original_pool_aclose()

    transport._pool.aclose = counting_aclose  # type: ignore[method-assign]

    async def run() -> None:
        await transport.aclose()
        await transport.aclose()

    asyncio.run(run())
    assert close_calls == 1


def test_client_close_is_idempotent() -> None:
    client = httpx.Client(transport=httpx.MockTransport(hello_world))
    assert client.get("https://example.org/").status_code == 200
    client.close()
    client.close()
    assert client.is_closed


async def _async_client_close_idempotent() -> None:
    client = httpx.AsyncClient(transport=httpx.MockTransport(hello_world))
    assert (await client.get("https://example.org/")).status_code == 200
    await client.aclose()
    await client.aclose()
    assert client.is_closed


def test_async_client_aclose_is_idempotent() -> None:
    asyncio.run(_async_client_close_idempotent())


# ---------------------------------------------------------------------------
# Closing cancels waiting requests
# ---------------------------------------------------------------------------


class _BlockingAsyncTransport(httpx.AsyncBaseTransport):
    def __init__(self) -> None:
        self.started = anyio.Event()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.started.set()
        # Block until the client close cancels the surrounding cancel scope.
        await anyio.Event().wait()
        return httpx.Response(200)  # pragma: no cover


def test_async_client_close_cancels_pending_request_asyncio() -> None:
    async def main() -> None:
        transport = _BlockingAsyncTransport()
        client = httpx.AsyncClient(transport=transport)
        task = asyncio.create_task(client.get("https://example.org/"))
        await transport.started.wait()
        await asyncio.sleep(0.05)

        await client.aclose()

        with pytest.raises(httpx.CloseError) as exc_info:
            await task
        assert isinstance(exc_info.value.__cause__, asyncio.CancelledError)

    asyncio.run(main())


@pytest.mark.anyio
async def test_close_cancels_pending_request_on_each_async_backend() -> None:
    transport = _BlockingAsyncTransport()
    client = httpx.AsyncClient(transport=transport)
    captured: list[BaseException] = []

    async def requester() -> None:
        try:
            await client.get("https://example.org/")
        except BaseException as exc:  # noqa: BLE001 - recorded for assertion
            captured.append(exc)

    async def closer() -> None:
        await transport.started.wait()
        await anyio.sleep(0.05)
        await client.aclose()

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(requester)
        task_group.start_soon(closer)

    assert len(captured) == 1
    assert isinstance(captured[0], httpx.CloseError)
    assert isinstance(captured[0].__cause__, anyio.get_cancelled_exc_class())

    # Closing again is a no-op.
    await client.aclose()
