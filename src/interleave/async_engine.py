"""Runs the engine on its own thread and connects it to asyncio.

Only the engine thread touches the engine. Other threads post commands to an inbox, which is
emptied between iterations, so the scheduler needs no locks.
"""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
from collections.abc import AsyncGenerator, Callable
from concurrent.futures import Future

from interleave.engine import Engine, Output
from interleave.request import FinishReason, Request

log = logging.getLogger(__name__)


class EngineDead(RuntimeError):
    pass


class AsyncEngine:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self._inbox: queue.SimpleQueue[Callable[[], None] | None] = queue.SimpleQueue()
        self._streams: dict[str, asyncio.Queue[Output]] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread = threading.Thread(target=self._run, name="engine", daemon=True)

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    def start(self) -> None:
        """Must be called from the event loop that will consume the outputs."""
        self._loop = asyncio.get_running_loop()
        self._thread.start()

    def stop(self) -> None:
        self._inbox.put(None)
        self._thread.join(timeout=30)

    async def stream(self, request: Request) -> AsyncGenerator[Output, None]:
        """Submit a request and yield its outputs until every sequence has finished.

        Closing the iterator early, which is what happens when an HTTP client disconnects,
        cancels the request and frees its KV blocks.
        """
        if not self.alive:
            raise EngineDead("the engine thread is not running")
        outputs: asyncio.Queue[Output] = asyncio.Queue()
        self._streams[request.id] = outputs
        try:
            await self._call(lambda: self.engine.add(request))
            unfinished = request.params.n
            while unfinished:
                output = await outputs.get()
                unfinished -= output.finish_reason is not None
                yield output
        finally:
            del self._streams[request.id]
            # A no-op if the request ended normally.
            self._inbox.put(lambda: self.engine.abort(request.id))

    async def _call(self, action: Callable[[], None]) -> None:
        """Run `action` on the engine thread and re-raise whatever it raises."""
        done: Future[None] = Future()

        def command() -> None:
            try:
                action()
            except Exception as error:
                done.set_exception(error)
            else:
                done.set_result(None)

        self._inbox.put(command)
        # Shielded: if the caller is cancelled now, the add still runs and the abort that follows
        # it in the inbox cleans up.
        await asyncio.shield(asyncio.wrap_future(done))

    def _run(self) -> None:
        while True:
            try:
                # Sleep only when there is nothing to compute.
                command = self._inbox.get(block=not self.engine.has_work)
            except queue.Empty:
                self._step()
                continue
            if command is None:
                return
            command()

    def _step(self) -> None:
        try:
            outputs = self.engine.step()
        except Exception:
            # The batch is lost, but the pool and the prefix map are still consistent: blocks are
            # only published after a successful forward pass.
            log.exception("model iteration failed; failing all requests")
            outputs = [
                Output(request, index, [], "", FinishReason.ERROR)
                for request in self.engine.abort_all(FinishReason.ERROR)
                for index in range(request.params.n)
            ]
        if outputs and self._loop is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._deliver, outputs)

    def _deliver(self, outputs: list[Output]) -> None:
        for output in outputs:
            stream = self._streams.get(output.request.id)
            if stream is not None:
                stream.put_nowait(output)
