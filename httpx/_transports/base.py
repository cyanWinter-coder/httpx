from __future__ import annotations

import contextlib
import typing
from dataclasses import dataclass
from types import TracebackType

from .._exceptions import StreamError, TransportError
from .._models import Request, Response

T = typing.TypeVar("T", bound="BaseTransport")
A = typing.TypeVar("A", bound="AsyncBaseTransport")

__all__ = ["AsyncBaseTransport", "BaseTransport", "TransportCapabilities"]


@dataclass(frozen=True)
class TransportCapabilities:
    """
    Describes the capabilities supported by a transport.

    Transports expose their capabilities through the `capabilities` property
    (or the `replayable` / `cancellable` class attributes) so that higher
    level code - such as a retry layer or a client shutdown path - can make
    safe decisions about re-sending requests and cancelling in-flight work.

    Attributes:

    * `replayable` - The transport can handle the same `Request` more than
      once. This is typically because the request body is buffered or
      otherwise re-readable, so a body stream that was consumed by the first
      attempt can be sent again.
    * `cancellable` - Closing the transport (or the client using it) aborts
      requests that are still in flight or waiting for a connection, rather
      than leaving them hanging.
    """

    replayable: bool = False
    cancellable: bool = False


@contextlib.contextmanager
def map_transport_exceptions() -> typing.Iterator[None]:
    """
    Normalize exceptions raised by a transport into `httpx.TransportError`.

    Custom and mock transports are free to raise arbitrary exceptions (for
    example `ValueError` or a third-party error). At the client/transport
    boundary these are wrapped in a `TransportError` so that callers only
    ever need to handle the `httpx` exception hierarchy. The original
    exception is attached as the `__cause__`.

    Exceptions that are already `TransportError` instances - including the
    specific timeout/network errors raised by the default HTTP transport -
    are re-raised unchanged, preserving their type and any request context.

    `StreamError` subclasses (such as `StreamConsumed`) are also re-raised
    unchanged: they describe request/response stream state, in particular a
    request body that cannot be replayed, which is the contract expressed by
    the transport `replayable` capability rather than a transport failure.

    `BaseException` subclasses such as `asyncio.CancelledError`, `trio.Cancelled`,
    `KeyboardInterrupt`, and `SystemExit` are deliberately not caught, so
    cancellation and interpreter shutdown signals always propagate.
    """
    try:
        yield
    except (TransportError, StreamError):
        raise
    except Exception as exc:
        message = str(exc) or exc.__class__.__name__
        raise TransportError(message) from exc


class BaseTransport:
    """
    The base class for all synchronous transports.

    Subclasses must implement `handle_request`. They may additionally declare
    the transport capabilities via the `replayable` and `cancellable` class
    attributes, and override `close` to release any resources.

    The default capability flags are both `False`, representing the safe
    assumption that a third-party transport neither replays consumed request
    bodies nor cancels pending requests on close. Built-in transports set
    the flags that accurately describe their behaviour.
    """

    #: Whether the transport can safely re-handle the same request, including
    #: after the request body stream has already been consumed.
    replayable: bool = False

    #: Whether closing the transport cancels requests that are still in
    #: flight or queued.
    cancellable: bool = False

    #: When `True` (the default), exceptions escaping `handle_request` are
    #: normalized to `httpx.TransportError` by the client. Transports that
    #: intentionally propagate application exceptions (such as the ASGI and
    #: WSGI transports with `raise_app_exceptions=True`) disable this.
    _normalize_transport_exceptions: bool = True

    @property
    def capabilities(self) -> TransportCapabilities:
        """
        The capabilities supported by this transport instance.
        """
        return TransportCapabilities(
            replayable=self.replayable,
            cancellable=self.cancellable,
        )

    def __enter__(self: T) -> T:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None = None,
        exc_value: BaseException | None = None,
        traceback: TracebackType | None = None,
    ) -> None:
        self.close()

    def handle_request(self, request: Request) -> Response:
        """
        Send a single HTTP request and return a response.

        Developers shouldn't typically ever need to call into this API directly,
        since the Client class provides all the higher level user-facing API
        niceties.

        In order to properly release any network resources, the response
        stream should *either* be consumed immediately, with a call to
        `response.stream.read()`, or else the `handle_request` call should
        be followed with a try/finally block to ensuring the stream is
        always closed.

        Example usage:

            with httpx.HTTPTransport() as transport:
                req = httpx.Request(
                    method=b"GET",
                    url=(b"https", b"www.example.com", 443, b"/"),
                    headers=[(b"Host", b"www.example.com")],
                )
                resp = transport.handle_request(req)
                body = resp.stream.read()
                print(resp.status_code, resp.headers, body)


        Takes a `Request` instance as the only argument.

        Returns a `Response` instance.
        """
        raise NotImplementedError(
            "The 'handle_request' method must be implemented."
        )  # pragma: no cover

    def close(self) -> None:
        """
        Close the transport and release any underlying resources.

        Implementations should make this method idempotent, so that calling
        `close` more than once (for example from both `Client.close()` and a
        context manager exit) is safe.
        """


class AsyncBaseTransport:
    """
    The base class for all asynchronous transports.

    Subclasses must implement `handle_async_request`. They may additionally
    declare the transport capabilities via the `replayable` and
    `cancellable` class attributes, and override `aclose` to release any
    resources.
    """

    #: Whether the transport can safely re-handle the same request, including
    #: after the request body stream has already been consumed.
    replayable: bool = False

    #: Whether closing the transport cancels requests that are still in
    #: flight or queued.
    cancellable: bool = False

    #: When `True` (the default), exceptions escaping `handle_async_request`
    #: are normalized to `httpx.TransportError` by the client. Transports
    #: that intentionally propagate application exceptions (such as the ASGI
    #: transport with `raise_app_exceptions=True`) disable this.
    _normalize_transport_exceptions: bool = True

    @property
    def capabilities(self) -> TransportCapabilities:
        """
        The capabilities supported by this transport instance.
        """
        return TransportCapabilities(
            replayable=self.replayable,
            cancellable=self.cancellable,
        )

    async def __aenter__(self: A) -> A:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None = None,
        exc_value: BaseException | None = None,
        traceback: TracebackType | None = None,
    ) -> None:
        await self.aclose()

    async def handle_async_request(
        self,
        request: Request,
    ) -> Response:
        raise NotImplementedError(
            "The 'handle_async_request' method must be implemented."
        )  # pragma: no cover

    async def aclose(self) -> None:
        """
        Close the transport and release any underlying resources.

        Implementations should make this method idempotent, so that calling
        `aclose` more than once (for example from both `AsyncClient.aclose()`
        and an async context manager exit) is safe.
        """
