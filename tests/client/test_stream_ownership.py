"""
Regression tests for unified request/response/stream ownership.

When a response is cancelled after its headers have arrived, or when the
caller only reads part of the body, the response stream must be closed
exactly once and the underlying connection must be released so that a
subsequent request does not reuse a connection carrying leftover body
bytes. Sync, async (asyncio + trio) and context-manager usage must all
keep working.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
import typing

import anyio
import pytest
from uvicorn.config import Config
from uvicorn.server import Server

import httpx

# ---------------------------------------------------------------------------
# Deterministic in-memory streams that record how often they are closed.
# ---------------------------------------------------------------------------


class CountingSyncStream(httpx.SyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks
        self.close_count = 0

    def __iter__(self) -> typing.Iterator[bytes]:
        for chunk in self._chunks:
            yield chunk

    def close(self) -> None:
        self.close_count += 1


class CountingAsyncStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes], delay: float = 0.0) -> None:
        self._chunks = chunks
        self._delay = delay
        self.close_count = 0

    async def __aiter__(self) -> typing.AsyncIterator[bytes]:
        for chunk in self._chunks:
            if self._delay:
                await anyio.sleep(self._delay)
            yield chunk

    async def aclose(self) -> None:
        self.close_count += 1


def _response(stream: httpx.SyncByteStream | httpx.AsyncByteStream) -> httpx.Response:
    return httpx.Response(
        200,
        headers={"Content-Length": "1000"},
        stream=stream,
        request=httpx.Request("GET", "http://example.org/"),
    )


# ---------------------------------------------------------------------------
# Sync ownership / close-once
# ---------------------------------------------------------------------------


def test_sync_iter_raw_early_generator_close_closes_stream_once():
    stream = CountingSyncStream([b"abc", b"def", b"ghi"])
    response = _response(stream)

    iterator = response.iter_raw()
    assert next(iterator) == b"abc"
    # Simulate the iterator being abandoned/closed (e.g. `break` + GC).
    iterator.close()

    assert response.is_closed
    assert stream.close_count == 1

    # Every additional close path is a no-op at the stream level.
    response.close()
    response.close()
    assert stream.close_count == 1


def test_sync_iter_bytes_partial_break_closes_stream():
    stream = CountingSyncStream([b"Hello, ", b"world!"])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=stream)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with client.stream("GET", "http://example.org/") as response:
            for chunk in response.iter_bytes():
                assert chunk == b"Hello, "
                break
        # Exiting the stream context manager closes the response.
        assert response.is_closed

    assert stream.close_count == 1


def test_sync_full_iteration_closes_stream_once_and_allows_reclose():
    stream = CountingSyncStream([b"a", b"b", b"c"])
    response = _response(stream)

    assert b"".join(response.iter_raw()) == b"abc"
    assert response.is_closed
    assert stream.close_count == 1

    response.close()
    assert stream.close_count == 1


def test_sync_context_manager_close_is_idempotent():
    stream = CountingSyncStream([b"abc"])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=stream)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with client.stream("GET", "http://example.org/") as response:
            response.read()
        response.close()
        response.close()

    assert stream.close_count == 1


class SelfIteratingSyncStream(httpx.SyncByteStream):
    """A stream whose `__iter__` returns itself (classic iterator protocol)."""

    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks
        self._index = 0
        self.close_count = 0

    def __iter__(self) -> "SelfIteratingSyncStream":
        return self

    def __next__(self) -> bytes:
        if self._index >= len(self._chunks):
            raise StopIteration
        chunk = self._chunks[self._index]
        self._index += 1
        return chunk

    def close(self) -> None:
        self.close_count += 1


def test_sync_self_iterating_stream_closed_exactly_once():
    stream = SelfIteratingSyncStream([b"abc", b"def"])
    response = _response(stream)

    iterator = response.iter_raw()
    assert next(iterator) == b"abc"
    iterator.close()

    # The iterator is the stream itself; the Response close owns the single
    # `close()` call (no second call from iterator finalization).
    assert response.is_closed
    assert stream.close_count == 1

    response.close()
    assert stream.close_count == 1


# ---------------------------------------------------------------------------
# Async ownership / close-once
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_async_iter_raw_early_generator_aclose_closes_stream_once():
    stream = CountingAsyncStream([b"abc", b"def", b"ghi"])
    response = _response(stream)

    iterator = response.aiter_raw()
    assert await iterator.__anext__() == b"abc"
    await iterator.aclose()

    assert response.is_closed
    assert stream.close_count == 1

    await response.aclose()
    await response.aclose()
    assert stream.close_count == 1


@pytest.mark.anyio
async def test_async_iter_bytes_partial_aclosing_closes_stream():
    stream = CountingAsyncStream([b"Hello", b", ", b"world!"])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=stream)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        async with client.stream("GET", "http://example.org/") as response:
            async with contextlib.aclosing(response.aiter_bytes()) as iterator:
                async for chunk in iterator:
                    assert chunk == b"Hello"
                    break
        assert response.is_closed

    assert stream.close_count == 1


@pytest.mark.anyio
async def test_async_full_iteration_closes_stream_once():
    stream = CountingAsyncStream([b"a", b"b", b"c"])
    response = _response(stream)

    chunks = [chunk async for chunk in response.aiter_raw()]
    assert b"".join(chunks) == b"abc"
    assert response.is_closed
    assert stream.close_count == 1

    await response.aclose()
    assert stream.close_count == 1


@pytest.mark.anyio
async def test_async_context_manager_close_is_idempotent():
    stream = CountingAsyncStream([b"abc"])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=stream)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        async with client.stream("GET", "http://example.org/") as response:
            await response.aread()
        await response.aclose()
        await response.aclose()

    assert stream.close_count == 1


class SelfIteratingAsyncStream(httpx.AsyncByteStream):
    """A stream whose `__aiter__` returns itself (iterator protocol)."""

    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks
        self._index = 0
        self.close_count = 0

    def __aiter__(self) -> "SelfIteratingAsyncStream":
        return self

    async def __anext__(self) -> bytes:
        if self._index >= len(self._chunks):
            raise StopAsyncIteration
        chunk = self._chunks[self._index]
        self._index += 1
        return chunk

    async def aclose(self) -> None:
        self.close_count += 1


@pytest.mark.anyio
async def test_async_self_iterating_stream_closed_exactly_once():
    stream = SelfIteratingAsyncStream([b"abc", b"def"])
    response = _response(stream)

    iterator = response.aiter_raw()
    assert await iterator.__anext__() == b"abc"
    await iterator.aclose()

    # `__aiter__()` returned the stream itself, so only the Response-level
    # `aclose()` must invoke the stream's `aclose()` exactly once.
    assert response.is_closed
    assert stream.close_count == 1

    await response.aclose()
    assert stream.close_count == 1


@pytest.mark.anyio
async def test_async_cancellation_during_iteration_closes_stream():
    """
    Cancelling the consuming task while the body is still streaming must run
    the response/stream close exactly once, and the cancellation must keep
    propagating with its original type (not be replaced by a close error).
    """
    closed = 0
    got_first = anyio.Event()
    release = anyio.Event()

    class CancellingStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> typing.AsyncIterator[bytes]:
            yield b"first-chunk"
            got_first.set()
            await release.wait()
            yield b"never"  # pragma: no cover

        async def aclose(self) -> None:
            nonlocal closed
            closed += 1

    response = httpx.Response(
        200, stream=CancellingStream(), request=httpx.Request("GET", "http://e/")
    )

    async def consume() -> None:
        async for _chunk in response.aiter_bytes():
            pass

    with anyio.CancelScope() as scope:
        async with anyio.create_task_group() as task_group:
            task_group.start_soon(consume)
            await got_first.wait()
            scope.cancel()
            release.set()

    # The generator/response cleanup ran through the cancellation unwind.
    assert closed == 1
    assert response.is_closed

    # A later explicit close is a no-op (close executes only once).
    await response.aclose()
    assert closed == 1


@pytest.mark.anyio
async def test_async_client_get_cancelled_after_headers_closes_stream():
    """
    Cancelling a default (non-streaming) `client.get` after the response
    headers arrived but while the body is still being read must close the
    transport stream exactly once, with the cancellation propagating.
    """
    closed = 0
    got_body_chunk = anyio.Event()
    release = anyio.Event()

    class BlockingStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> typing.AsyncIterator[bytes]:
            yield b"body-chunk"
            got_body_chunk.set()
            await release.wait()
            yield b"never"  # pragma: no cover

        async def aclose(self) -> None:
            nonlocal closed
            closed += 1

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=BlockingStream())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with anyio.CancelScope() as scope:
            async with anyio.create_task_group() as task_group:

                async def do_get() -> None:
                    await client.get("http://example.org/")

                task_group.start_soon(do_get)
                await got_body_chunk.wait()
                scope.cancel()
                release.set()

    assert closed == 1


# ---------------------------------------------------------------------------
# Real local HTTP/1.1 server: partial reads / cancellation must not poison
# connection reuse (no leftover body read by the next request).
# ---------------------------------------------------------------------------


STREAM_CHUNKS = 64
CHUNK_SIZE = 56


def _expected_stream_body(n: int = STREAM_CHUNKS) -> bytes:
    return b"".join(f"{i:06d}-".encode() * (CHUNK_SIZE // 8) for i in range(n))


async def _streaming_asgi_app(scope, receive, send):  # noqa: ANN001
    if scope["type"] != "http":  # pragma: no cover
        return
    path = scope["path"]
    if path.startswith("/stream/"):
        n = int(path.rsplit("/", 1)[-1])
        body = _expected_stream_body(n)
        chunk_len = len(body) // n
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [
                    (b"content-type", b"application/octet-stream"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        for i in range(n):
            await send(
                {
                    "type": "http.response.body",
                    "body": body[i * chunk_len : (i + 1) * chunk_len],
                    "more_body": i < n - 1,
                }
            )
            await asyncio.sleep(0.005)
    else:
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"text/plain")],
            }
        )
        await send({"type": "http.response.body", "body": b"next-request-ok"})


class _ThreadedUvicornServer(Server):
    def install_signal_handlers(self) -> None:  # pragma: no cover
        pass


@pytest.fixture(scope="module")
def stream_server():
    config = Config(app=_streaming_asgi_app, lifespan="off", loop="asyncio", port=0)
    server = _ThreadedUvicornServer(config=config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        while not server.started:
            time.sleep(1e-3)
        # `Config(port=0)` binds an ephemeral port, but `config.port` stays 0,
        # so read the actual bound port from the listening socket.
        port = server.servers[0].sockets[0].getsockname()[1]
        yield httpx.URL(f"http://127.0.0.1:{port}/")
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def test_sync_partial_read_then_reuse_gets_fresh_body(stream_server):
    url = stream_server.copy_with(path="/stream/16")
    expected = _expected_stream_body(16)

    with httpx.Client(
        trust_env=False,
        limits=httpx.Limits(max_connections=1, max_keepalive_connections=1),
    ) as client:
        with client.stream("GET", url) as response:
            for chunk in response.iter_bytes():
                assert chunk
                break
        # The partially-read connection must be released/closed; the next
        # request must receive its own complete, unpolluted body.
        follow_up = client.get(stream_server.copy_with(path="/stream/16"))
        assert follow_up.status_code == 200
        assert follow_up.content == expected

        plain = client.get(stream_server)
        assert plain.content == b"next-request-ok"


@pytest.mark.anyio
async def test_async_partial_read_then_reuse_gets_fresh_body(stream_server):
    url = stream_server.copy_with(path="/stream/16")
    expected = _expected_stream_body(16)

    async with httpx.AsyncClient(
        trust_env=False,
        limits=httpx.Limits(max_connections=1, max_keepalive_connections=1),
    ) as client:
        async with client.stream("GET", url) as response:
            async for chunk in response.aiter_bytes():
                assert chunk
                break
        follow_up = await client.get(stream_server.copy_with(path="/stream/16"))
        assert follow_up.status_code == 200
        assert follow_up.content == expected

        plain = await client.get(stream_server)
        assert plain.content == b"next-request-ok"


@pytest.mark.anyio
async def test_async_cancel_then_reuse_gets_fresh_body(stream_server):
    url = stream_server.copy_with(path="/stream/64")
    expected = _expected_stream_body(64)

    async with httpx.AsyncClient(
        trust_env=False,
        timeout=httpx.Timeout(10.0),
        limits=httpx.Limits(max_connections=1, max_keepalive_connections=1),
    ) as client:
        async with client.stream("GET", url) as response:

            async def consume() -> None:
                async for _chunk in response.aiter_raw():
                    pass

            with anyio.CancelScope() as scope:
                async with anyio.create_task_group() as task_group:
                    task_group.start_soon(consume)
                    await anyio.sleep(0.05)
                    scope.cancel()

        # Connection pool must still be able to serve a new request through
        # the one-slot pool, with the correct (unpolluted) body.
        follow_up = await client.get(stream_server.copy_with(path="/stream/16"))
        assert follow_up.status_code == 200
        assert follow_up.content == _expected_stream_body(16)

        full = await client.get(url)
        assert full.content == expected


# ---------------------------------------------------------------------------
# Partial text iteration through the standard test server, mirroring the
# streaming-documentation usage (`iter_text(5)` / `aiter_text(5)` + break).
# ---------------------------------------------------------------------------


def test_sync_stream_iterator_partial_text(server):
    body = ""

    with httpx.Client() as client:
        with client.stream("GET", server.url) as response:
            for chunk in response.iter_text(5):
                body += chunk
                break

    assert response.status_code == 200
    assert body == "Hello"
    assert response.is_closed


@pytest.mark.anyio
async def test_async_stream_iterator_partial_text(server):
    body = ""

    async with httpx.AsyncClient() as client:
        async with client.stream("GET", server.url) as response:
            async with contextlib.aclosing(response.aiter_text(5)) as stream:
                async for chunk in stream:
                    body += chunk
                    break

    assert response.status_code == 200
    assert body == "Hello"
    assert response.is_closed


@pytest.mark.anyio
async def test_async_stream_iterator_partial_lines(server):
    received: list[str] = []

    async with httpx.AsyncClient() as client:
        async with client.stream("GET", server.url) as response:
            async with contextlib.aclosing(response.aiter_lines()) as lines:
                async for line in lines:
                    received.append(line)
                    break

    assert response.status_code == 200
    assert received == ["Hello, world!"]
    assert response.is_closed
