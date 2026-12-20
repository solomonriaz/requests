"""
requests.hedging
~~~~~~~~~~~~~~~~

A Transport Adapter that sends a second copy of a slow request, and returns
whichever response arrives first.
"""

from __future__ import annotations

import collections
import statistics
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from typing import Any

from .adapters import HTTPAdapter
from .models import PreparedRequest, Response

#: Methods that can be sent twice without changing the outcome.
IDEMPOTENT_METHODS = frozenset({"GET", "HEAD", "OPTIONS", "PUT", "DELETE", "TRACE"})


class HedgedAdapter(HTTPAdapter):
    """An HTTP adapter that cuts the slowest response times.

    A few responses are usually much slower than the rest, because of a busy
    server, a lost packet or a garbage collection. When a response takes longer
    than ``delay``, a second copy of the request is sent, likely to another
    server, and the first response to arrive wins. This is the "hedged
    request" of `The Tail at Scale <https://research.google/pubs/pub40801/>`_.

    Only requests with an idempotent method and a body that can be sent again
    are hedged.

    :param delay: Seconds to wait before sending the second request. By
        default, it is the ``quantile`` of recent response times, so that
        about 5% of the requests are sent twice.
    :param quantile: Which fraction of requests should get a response before
        a second request is sent, when ``delay`` is not given.
    :param methods: The HTTP methods that may be sent twice.
    :param kwargs: Arguments for :class:`HTTPAdapter <requests.adapters.HTTPAdapter>`.

    Usage::

      >>> import requests
      >>> from requests.hedging import HedgedAdapter
      >>> s = requests.Session()
      >>> s.mount('https://', HedgedAdapter())
    """

    __attrs__ = HTTPAdapter.__attrs__ + ["delay", "quantile", "methods"]

    #: Number of recent response times to base the delay on.
    window = 200
    #: Response times needed before an automatic delay is used.
    min_samples = 20

    def __init__(
        self,
        delay: float | None = None,
        quantile: float = 0.95,
        methods: frozenset[str] = IDEMPOTENT_METHODS,
        **kwargs: Any,
    ) -> None:
        if delay is not None and delay < 0:
            raise ValueError("delay must not be negative")
        if not 0 < quantile < 1:
            raise ValueError("quantile must be between 0 and 1")
        self.delay = delay
        self.quantile = quantile
        self.methods = methods
        self._start()
        super().__init__(**kwargs)

    def _start(self) -> None:
        # Not pickled: a copy starts with no response times of its own
        self._times: collections.deque[float] = collections.deque(maxlen=self.window)
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(thread_name_prefix="requests-hedging")

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._start()
        super().__setstate__(state)

    def current_delay(self) -> float | None:
        """The seconds to wait before hedging, or None if not known yet."""
        if self.delay is not None:
            return self.delay
        with self._lock:
            if len(self._times) < self.min_samples:
                return None
            cuts = statistics.quantiles(self._times, n=100, method="inclusive")
        return cuts[round(self.quantile * 100) - 1]

    def send(  # type: ignore[override]
        self, request: PreparedRequest, *args: Any, **kwargs: Any
    ) -> Response:
        # Session sets response.elapsed only after this returns
        start = time.perf_counter()
        body = request.body
        delay = self.current_delay()
        if (
            request.method not in self.methods
            or not (body is None or isinstance(body, (bytes, str)))
            or delay is None
        ):
            return self._record(start, super().send(request, *args, **kwargs))

        send = super().send
        first = self._executor.submit(send, request.copy(), *args, **kwargs)
        done, _ = wait([first], timeout=delay)
        if done:
            return self._record(start, first.result())

        second = self._executor.submit(send, request.copy(), *args, **kwargs)
        pending: set[Future[Response]] = {first, second}
        while True:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            # Prefer a response over an error, and the first request on a tie
            winners = sorted(done, key=lambda future: future is not first)
            for future in winners:
                if future.exception() is None:
                    for loser in pending | (done - {future}):
                        loser.add_done_callback(_close_response)
                    return self._record(start, future.result())
            if not pending:
                return first.result()  # Both failed: raise the first error

    def _record(self, start: float, response: Response) -> Response:
        # The time the caller waited, also when the second copy won
        with self._lock:
            self._times.append(time.perf_counter() - start)
        return response

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
        super().close()


def _close_response(future: Future[Response]) -> None:
    if future.exception() is None:
        future.result().close()
