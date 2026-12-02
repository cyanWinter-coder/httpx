"""
Regression tests for the in-process ASGI/WSGI test transports.

Covers the failure modes described for the test transports:

* invalid (non-HTTP(S) or relative) scope URLs are rejected up front with a
  clear `httpx.UnsupportedProtocol` instead of reaching the application;
* application cancellation and consumer/stream closure propagate to the
  single application invocation belonging to the request;
* response body messages sent in several chunks are collected in order and
  keep their chunk boundaries for streaming consumers;
* closing the client/transport only cancels the in-flight application call
  for that request, and the transport stays usable afterwards;
* the normal ASGI request/response/disconnect lifecycle and synchronous
  WSGI applications (including generators and early close) keep working.

The async tests run on both asyncio and trio via the `anyio` pytest plugin.
"""

from __future__ import annotations

import anyio
import pytest

import httpx

# ---------------------------------------------------------------------------
# Helpers / applications
# ---------------------------------------------------------------------------


async def _multi_chunk_app(scope, receive, send):
    chunks = [b"zero-", b"one-", b"two-", b"three"]
    await send(
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [(b"content-type", b"text/plain")],
        }
    )
    for index, chunk in enumerate(chunks):
        await send(
            {
                "type": "http.response.body",
                "body": chunk,
                "more_body": index < len(chunks) - 1,
            }
        )


def _blocking_after_first_chunk_app(
    started: anyio.Event, cancelled: anyio.Event, first_chunk: bytes = b"first"
):
    async def app(scope, receive, send):
        try:
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send(
                {
                    "type": "http.response.body",
                    "body": first_chunk,
                    "more_body": True,
                }
            )
            started.set()
            await anyio.sleep_forever()
        except anyio.get_cancelled_exc_class():
            cancelled.set()
            raise

    return app


async def _hello_app(scope, receive, send):
    await send(
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [(b"content-length", b"2")],
        }
    )
    await send({"type": "http.response.body", "body": b"hi"})


# ---------------------------------------------------------------------------
# Scope validation
# ---------------------------------------------------------------------------


@pytest.mark.anyio
@pytest.mark.parametrize(
    "url", ["ftp://example.org/", "ws://example.org/", "file:///etc/passwd"]
)
async def test_asgi_transport_rejects_unsupported_scheme(url: str) -> None:
    app_called = False

    async def app(scope, receive, send):
        nonlocal app_called
        app_called = True
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport) as client:
        with pytest.raises(httpx.UnsupportedProtocol):
            await client.get(url)

    assert app_called is False

    # Direct transport usage validates too.
    with pytest.raises(httpx.UnsupportedProtocol):
        await transport.handle_async_request(httpx.Request("GET", url))


@pytest.mark.anyio
@pytest.mark.parametrize("url", ["/relative/path", "example.com/path", ""])
async def test_asgi_transport_rejects_url_without_host(url: str) -> None:
    transport = httpx.ASGITransport(app=_hello_app)
    request = httpx.Request("GET", url if url else "")

    with pytest.raises(httpx.UnsupportedProtocol):
        await transport.handle_async_request(request)


def test_wsgi_transport_rejects_unsupported_scheme() -> None:
    app_called = False

    def app(environ, start_response):
        nonlocal app_called
        app_called = True
        start_response("200 OK", [("Content-Type", "text/plain")])
        return [b"ok"]

    transport = httpx.WSGITransport(app=app)
    with httpx.Client(transport=transport) as client:
        with pytest.raises(httpx.UnsupportedProtocol):
            client.get("ftp://example.org/")

    assert app_called is False

    with pytest.raises(httpx.UnsupportedProtocol):
        transport.handle_request(httpx.Request("GET", "/relative"))


# ---------------------------------------------------------------------------
# Ordered, bounded collection of multi-message responses
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_asgi_multi_chunk_body_is_concatenated_in_order() -> None:
    transport = httpx.ASGITransport(app=_multi_chunk_app)
    async with httpx.AsyncClient(transport=transport) as client:
        response = await client.get("http://example.org/")

    assert response.status_code == 200
    assert response.content == b"zero-one-two-three"


@pytest.mark.anyio
async def test_asgi_multi_chunk_stream_preserves_chunk_sequence() -> None:
    transport = httpx.ASGITransport(app=_multi_chunk_app)
    async with httpx.AsyncClient(transport=transport) as client:
        chunks: list[bytes] = []
        async with client.stream("GET", "http://example.org/") as response:
            async for chunk in response.aiter_raw():
                chunks.append(chunk)

    assert chunks == [b"zero-", b"one-", b"two-", b"three"]


def test_wsgi_multi_chunk_body_preserves_order() -> None:
    def app(environ, start_response):
        start_response("200 OK", [("Content-Type", "text/plain")])

        def generator():
            for chunk in [b"zero-", b"one-", b"two-", b"three"]:
                yield chunk

        return generator()

    transport = httpx.WSGITransport(app=app)
    with httpx.Client(transport=transport) as client:
        response = client.get("http://example.org/")
        assert response.content == b"zero-one-two-three"

        with client.stream("GET", "http://example.org/") as streamed:
            raw_chunks = list(streamed.iter_raw())

    assert raw_chunks == [b"zero-", b"one-", b"two-", b"three"]


# ---------------------------------------------------------------------------
# Cancellation propagation and per-call isolation (ASGI)
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_asgi_cancellation_of_consumer_scope_cancels_app() -> None:
    started = anyio.Event()
    cancelled = anyio.Event()
    app = _blocking_after_first_chunk_app(started, cancelled)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport) as client:

        async def consume() -> None:
            await client.get("http://example.org/")

        with anyio.CancelScope() as scope:
            async with anyio.create_task_group() as task_group:
                task_group.start_soon(consume)
                await started.wait()
                await anyio.sleep(0.05)
                scope.cancel()

        with anyio.move_on_after(5):
            await cancelled.wait()
        assert cancelled.is_set()

        # The transport and client remain usable for a new call.
        transport.app = _hello_app
        response = await client.get("http://example.org/")
        assert response.content == b"hi"


@pytest.mark.anyio
async def test_asgi_early_stream_close_cancels_only_this_call() -> None:
    started = anyio.Event()
    cancelled = anyio.Event()
    app = _blocking_after_first_chunk_app(started, cancelled)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport) as client:
        async with client.stream("GET", "http://example.org/") as response:
            async for chunk in response.aiter_raw():
                assert chunk == b"first"
                break

        with anyio.move_on_after(5):
            await cancelled.wait()
        assert cancelled.is_set()

        # A second, independent call on the same transport works.
        transport.app = _hello_app
        response = await client.get("http://example.org/")
        assert response.status_code == 200
        assert response.content == b"hi"


@pytest.mark.anyio
async def test_asgi_client_aclose_cancels_inflight_app_call() -> None:
    started = anyio.Event()
    cancelled = anyio.Event()
    app = _blocking_after_first_chunk_app(started, cancelled)

    transport = httpx.ASGITransport(app=app)
    client = httpx.AsyncClient(transport=transport)

    async def do_get() -> None:
        await client.get("http://example.org/")

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(do_get)
        await started.wait()
        await anyio.sleep(0.05)

        # Closing the client (which closes the transport) must cancel the
        # in-flight application invocation rather than waiting forever.
        await client.aclose()

        with anyio.move_on_after(5):
            await cancelled.wait()
        assert cancelled.is_set()

        task_group.cancel_scope.cancel()

    # Transport-level close is idempotent.
    await transport.aclose()
    await transport.aclose()


@pytest.mark.anyio
async def test_asgi_concurrent_calls_are_isolated() -> None:
    a_started = anyio.Event()
    a_cancelled = anyio.Event()

    async def app_a(scope, receive, send):
        try:
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"A", "more_body": True})
            a_started.set()
            await anyio.sleep_forever()
        except anyio.get_cancelled_exc_class():
            a_cancelled.set()
            raise

    async def app_b(scope, receive, send):
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-length", b"2")],
            }
        )
        await send({"type": "http.response.body", "body": b"BB"})

    async def dispatcher(scope, receive, send):
        if scope["path"] == "/a":
            await app_a(scope, receive, send)
        else:
            await app_b(scope, receive, send)

    transport = httpx.ASGITransport(app=dispatcher)
    async with httpx.AsyncClient(transport=transport) as client:

        async def get_a() -> None:
            await client.get("http://example.org/a")

        async with anyio.create_task_group() as task_group:
            task_group.start_soon(get_a)
            await a_started.wait()
            await anyio.sleep(0.05)

            # The concurrent call completes normally while A is blocked.
            response_b = await client.get("http://example.org/b")
            assert response_b.content == b"BB"

            task_group.cancel_scope.cancel()

        with anyio.move_on_after(5):
            await a_cancelled.wait()
        assert a_cancelled.is_set()


# ---------------------------------------------------------------------------
# Compatibility with the normal ASGI lifecycle and app exceptions
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_asgi_disconnect_after_response_complete_still_reported() -> None:
    disconnect_seen = False

    async def app(scope, receive, send):
        nonlocal disconnect_seen
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"text/plain")],
            }
        )
        more_body = True
        while more_body:
            message = await receive()
            more_body = message.get("more_body", False)
        await send({"type": "http.response.body", "body": b"", "more_body": False})
        message = await receive()
        disconnect_seen = message.get("type") == "http.disconnect"

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport) as client:
        response = await client.post("http://example.org/", content=b"example")

    assert response.status_code == 200
    assert disconnect_seen is True


@pytest.mark.anyio
async def test_asgi_app_exception_after_chunks_propagates() -> None:
    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send(
            {"type": "http.response.body", "body": b"partial", "more_body": True}
        )
        raise RuntimeError("app blew up after body chunks")

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport) as client:
        with pytest.raises(RuntimeError, match="app blew up after body chunks"):
            await client.get("http://example.org/")


@pytest.mark.anyio
async def test_asgi_app_exception_can_be_synthesized_to_500() -> None:
    async def app(scope, receive, send):
        raise ValueError("before headers")

    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport) as client:
        response = await client.get("http://example.org/")

    assert response.status_code == 500


# ---------------------------------------------------------------------------
# WSGI synchronous application / generator compatibility
# ---------------------------------------------------------------------------


def test_wsgi_early_stream_close_closes_generator() -> None:
    state = {"closes": 0}

    def app(environ, start_response):
        start_response("200 OK", [("Content-Type", "text/plain")])

        def generator():
            try:
                yield b"a"
                yield b"b"
                yield b"c"
            finally:
                state["closes"] += 1

        return generator()

    transport = httpx.WSGITransport(app=app)
    with httpx.Client(transport=transport) as client:
        with client.stream("GET", "http://example.org/") as response:
            iterator = response.iter_raw()
            assert next(iterator) == b"a"

    assert state["closes"] == 1


def test_wsgi_generator_chunks_are_streamed_in_order() -> None:
    def app(environ, start_response):
        start_response("200 OK", [("Content-Type", "text/plain")])

        def generator():
            for chunk in (b"", b"", b"Some content", b" and more"):
                yield chunk

        return generator()

    transport = httpx.WSGITransport(app=app)
    with httpx.Client(transport=transport) as client:
        response = client.get("http://example.org/")

    assert response.text == "Some content and more"
