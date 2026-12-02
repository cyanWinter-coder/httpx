from __future__ import annotations

import contextlib
import typing

import anyio

from .._exceptions import UnsupportedProtocol
from .._models import Request, Response
from .._types import AsyncByteStream
from .base import AsyncBaseTransport

if typing.TYPE_CHECKING:  # pragma: no cover
    from anyio.abc import TaskGroup
    from anyio.streams.memory import (
        MemoryObjectReceiveStream,
        MemoryObjectSendStream,
    )

_Message = typing.MutableMapping[str, typing.Any]
_Receive = typing.Callable[[], typing.Awaitable[_Message]]
_Send = typing.Callable[
    [typing.MutableMapping[str, typing.Any]], typing.Awaitable[None]
]
_ASGIApp = typing.Callable[
    [typing.MutableMapping[str, typing.Any], _Receive, _Send], typing.Awaitable[None]
]

__all__ = ["ASGITransport"]

# Maximum number of response chunks buffered between the ASGI application and
# the response consumer. The channel is ordered and bounded, so chunks are
# delivered in send order while a slow consumer applies back-pressure instead
# of allowing the application to buffer an unbounded amount of body data.
_RESPONSE_BUFFER_SIZE = 64


def _build_scope(
    request: Request, root_path: str, client: tuple[str, int]
) -> dict[str, typing.Any]:
    """
    Build the ASGI scope for a request, validating the URL-derived fields.

    An in-process transport cannot speak any scheme other than HTTP/HTTPS, and
    an ASGI `server` entry requires a host. Rejecting such URLs up front raises
    a clear `UnsupportedProtocol` instead of handing a malformed scope to the
    application (where it could otherwise wait on a body completion that never
    arrives).
    """
    url = request.url

    if url.scheme not in ("http", "https"):
        raise UnsupportedProtocol(
            "ASGITransport can only handle 'http' and 'https' URLs, "
            f"got scheme {url.scheme!r} in {url!r}.",
            request=request,
        )

    if not url.host:
        raise UnsupportedProtocol(
            f"ASGITransport requires an absolute URL including a host, got {url!r}.",
            request=request,
        )

    return {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": request.method,
        "headers": [(k.lower(), v) for (k, v) in request.headers.raw],
        "scheme": url.scheme,
        "path": url.path,
        "raw_path": url.raw_path.split(b"?")[0],
        "query_string": url.query,
        "server": (url.host, url.port),
        "client": client,
        "root_path": root_path,
    }


class _ASGISession:
    """
    Per-request state bridging the ASGI application and the response stream.

    The application is executed in its own task group. Each request owns its
    session, so cancelling or closing one response (or closing the transport)
    only cancels that particular application invocation; other concurrent calls
    and the transport itself are unaffected.

    Response body chunks are collected through a bounded, ordered channel.
    """

    def __init__(
        self,
        *,
        app: _ASGIApp,
        request: Request,
        scope: dict[str, typing.Any],
        raise_app_exceptions: bool,
        on_closed: typing.Callable[[], None] | None = None,
    ) -> None:
        self._app = app
        self._request = request
        self._scope = scope
        self._raise_app_exceptions = raise_app_exceptions
        self._on_closed = on_closed

        # Request side.
        assert isinstance(request.stream, AsyncByteStream)
        self._request_chunks = request.stream.__aiter__()
        self._request_complete = False

        # Response side.
        self._status_code: int | None = None
        self._response_headers: typing.Any = None
        self._response_started = False
        self._response_complete = anyio.Event()
        self._start_ready = anyio.Event()
        self._app_exception: BaseException | None = None

        self._body_send: MemoryObjectSendStream[bytes]
        self._body_receive: MemoryObjectReceiveStream[bytes]
        self._body_send, self._body_receive = anyio.create_memory_object_stream(
            max_buffer_size=_RESPONSE_BUFFER_SIZE
        )

        # Concurrency supervision.
        self._task_group: TaskGroup | None = None
        self._app_cancel_scope: anyio.CancelScope | None = None
        self._closed = False

    @property
    def status_code(self) -> int:
        assert self._status_code is not None
        return self._status_code

    @property
    def response_headers(self) -> typing.Any:
        assert self._response_headers is not None
        return self._response_headers

    async def start(self) -> None:
        """
        Start the application task and wait for `http.response.start`.

        Raises the application exception immediately when the application fails
        before sending response headers and `raise_app_exceptions` is enabled.
        """
        self._task_group = anyio.create_task_group()
        await self._task_group.__aenter__()
        self._task_group.start_soon(self._run_app)

        await self._start_ready.wait()

        if (
            self._app_exception is not None
            and self._raise_app_exceptions
            and not self._response_started
        ):
            await self.aclose()
            raise self._app_exception

    def cancel_app(self) -> None:
        """
        Request cancellation of the application invocation.

        `CancelScope.cancel()` is safe to call from another task, which lets
        `ASGITransport.aclose()` abort in-flight calls without crossing task
        boundaries for the task group itself.
        """
        if self._app_cancel_scope is not None:
            self._app_cancel_scope.cancel()
        elif self._task_group is not None:
            self._task_group.cancel_scope.cancel()

    async def aclose(self) -> None:
        """
        Cancel the application (if still running) and tear down the task group.

        Idempotent. The task group is entered in `start()` by the task running
        `handle_async_request`, and exited here from the response stream
        cleanup in that same task, so anyio/trio cancel scopes stay nested.
        """
        if self._closed:
            return
        self._closed = True

        self.cancel_app()

        task_group = self._task_group
        if task_group is not None:
            await task_group.__aexit__(None, None, None)

        if self._on_closed is not None:
            self._on_closed()

    async def body_chunks(self) -> typing.AsyncIterator[bytes]:
        """Yield response body chunks in send order."""
        async for chunk in self._body_receive:
            yield chunk

        if self._app_exception is not None and self._raise_app_exceptions:
            # The application failed after sending (part of) its response.
            # Surface the failure once the buffered chunks have been delivered.
            raise self._app_exception

    async def receive(self) -> _Message:
        if self._request_complete:
            # The request body has been fully consumed. Match the ASGI test
            # transport contract: a further `receive()` reports disconnect
            # once the response lifecycle has completed.
            await self._response_complete.wait()
            return {"type": "http.disconnect"}

        try:
            body = await self._request_chunks.__anext__()
        except StopAsyncIteration:
            self._request_complete = True
            return {"type": "http.request", "body": b"", "more_body": False}

        return {"type": "http.request", "body": body, "more_body": True}

    async def send(self, message: _Message) -> None:
        if message["type"] == "http.response.start":
            assert not self._response_started

            self._status_code = message["status"]
            self._response_headers = message.get("headers", [])
            self._response_started = True
            self._start_ready.set()

        elif message["type"] == "http.response.body":
            assert not self._response_complete.is_set()

            body = message.get("body", b"")
            more_body = message.get("more_body", False)

            if body and self._request.method != "HEAD":
                # Bounded send provides back-pressure and preserves ordering.
                await self._body_send.send(body)

            if not more_body:
                self._response_complete.set()

    async def _run_app(self) -> None:
        try:
            # A per-call cancel scope ties external cancellation (response
            # close, transport close, consumer cancellation cleanup) to this
            # application invocation only.
            with anyio.CancelScope() as app_scope:
                self._app_cancel_scope = app_scope
                await self._app(self._scope, self.receive, self.send)
        except Exception as exc:
            self._app_exception = exc
            if not self._raise_app_exceptions and not self._response_started:
                self._status_code = 500
                self._response_headers = []
        finally:
            self._start_ready.set()
            with contextlib.suppress(Exception):
                self._body_send.close()


class ASGIResponseStream(AsyncByteStream):
    """
    Async byte stream backed by a per-request `_ASGISession`.

    Each ASGI body message is yielded as its own chunk, in order, so responses
    sent in multiple messages remain observable as a sequence while
    `Response.aread()`/`content` still concatenates them.
    """

    def __init__(self, session: _ASGISession) -> None:
        self._session = session
        self._closed = False

    async def __aiter__(self) -> typing.AsyncIterator[bytes]:
        try:
            async for chunk in self._session.body_chunks():
                yield chunk
        finally:
            await self.aclose()

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        await self._session.aclose()


class ASGITransport(AsyncBaseTransport):
    """
    A custom AsyncTransport that handles sending requests directly to an ASGI app.

    ```python
    transport = httpx.ASGITransport(
        app=app,
        root_path="/submount",
        client=("1.2.3.4", 123)
    )
    client = httpx.AsyncClient(transport=transport)
    ```

    Arguments:

    * `app` - The ASGI application.
    * `raise_app_exceptions` - Boolean indicating if exceptions in the application
       should be raised. Default to `True`. Can be set to `False` for use cases
       such as testing the content of a client 500 response.
    * `root_path` - The root path on which the ASGI application should be mounted.
    * `client` - A two-tuple indicating the client IP and port of incoming requests.
    ```
    """

    def __init__(
        self,
        app: _ASGIApp,
        raise_app_exceptions: bool = True,
        root_path: str = "",
        client: tuple[str, int] = ("127.0.0.1", 123),
    ) -> None:
        self.app = app
        self.raise_app_exceptions = raise_app_exceptions
        self.root_path = root_path
        self.client = client
        self._sessions: set[_ASGISession] = set()

    async def handle_async_request(
        self,
        request: Request,
    ) -> Response:
        assert isinstance(request.stream, AsyncByteStream)

        scope = _build_scope(request, self.root_path, self.client)

        session = _ASGISession(
            app=self.app,
            request=request,
            scope=scope,
            raise_app_exceptions=self.raise_app_exceptions,
            on_closed=lambda: self._sessions.discard(session),
        )
        self._sessions.add(session)

        try:
            await session.start()
        except BaseException:
            self._sessions.discard(session)
            await session.aclose()
            raise

        return Response(
            session.status_code,
            headers=session.response_headers,
            stream=ASGIResponseStream(session),
        )

    async def aclose(self) -> None:
        """
        Cancel every application invocation still in flight on this transport.

        Only the active calls are cancelled; the transport itself remains
        usable for subsequent requests.
        """
        for session in list(self._sessions):
            session.cancel_app()
