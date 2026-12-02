"""Plans the queries of many scenes in worker processes and logs each one at once.

A long job (a scene survey, the generation of a dataset) is a list of scenes,
each with several planner seeds. Every worker process takes scenes from a
queue, and every query that finishes goes to the main process, which appends
it to a ``QueryLog`` before the next one arrives. Whatever ends the job early
(a failed or killed worker, Ctrl-C), the workers are stopped at once and the
queries that have finished by then are kept, so the job can be resumed.
"""

from __future__ import annotations

import logging
import multiprocessing
import queue
import signal
import traceback
from collections.abc import Callable, Sequence
from typing import Any

from movefree.bench.survey import QueryLog

# The progress is logged about this many times per job.
PROGRESS_REPORTS = 10
# How long the main process waits for a finished query before it looks for a failed worker [s].
POLL_INTERVAL_S = 0.5

SceneQueries = tuple[int, tuple[int, ...]]
"""A scene seed with the planner seeds of its queries."""

RunScene = Callable[[int, Sequence[int], Callable[[Any], None]], object]
"""Plans the queries of one scene: scene seed, planner seeds, and a function
that is called with the record of every query as soon as it has finished."""


class WorkerError(RuntimeError):
    """Raised when a worker process failed or died."""


def work_through(
    run_scene: RunScene,
    next_scene: Callable[[], SceneQueries | None],
    hand_over: Callable[[Any], None],
    parent_is_alive: Callable[[], bool],
) -> None:
    """The work of one worker: plans scenes until there are none left.

    Args:
        run_scene: Plans the queries of one scene.
        next_scene: Gives the next scene seed with its planner seeds, or
            ``None`` when the work is done.
        hand_over: Takes the record of every finished query at once. If the
            worker fails, it takes the traceback as text instead, so the main
            process can stop.
        parent_is_alive: Tells whether the main process still exists; without
            it the worker stops after the query it is planning.
    """

    def finish(record: object) -> None:
        if not parent_is_alive():
            raise SystemExit(1)
        hand_over(record)

    try:
        while (scene := next_scene()) is not None:
            run_scene(*scene, finish)
    except Exception:
        hand_over(traceback.format_exc())
        raise


def _work(
    make_worker: Callable[..., RunScene],
    arguments: tuple[Any, ...],
    scenes: multiprocessing.Queue,
    finished: multiprocessing.Queue,
) -> None:
    """Entry point of a worker process."""
    # Ctrl-C reaches every process of the terminal; the main process decides what happens.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    parent = multiprocessing.parent_process()
    work_through(
        make_worker(*arguments),
        scenes.get,
        finished.put,
        lambda: parent is not None and parent.is_alive(),
    )


def run_queries(
    pending: Sequence[SceneQueries],
    log: QueryLog,
    workers: int,
    make_worker: Callable[..., RunScene],
    arguments: tuple[Any, ...],
    logger: logging.Logger,
) -> None:
    """Plans the pending queries in worker processes and logs each one when it has finished.

    Args:
        pending: The scenes with their planner seeds that are still to plan.
        log: The log that takes every finished query.
        workers: Number of worker processes; at most one per scene is started.
        make_worker: Called in every worker process with ``arguments``; it
            returns the function that plans the queries of one scene. It must
            be a function of an importable module, and the arguments must be
            picklable, because the workers are new processes.
        arguments: Arguments of ``make_worker``.
        logger: Takes the progress messages.

    Raises:
        WorkerError: If a worker failed or died.
        KeyboardInterrupt: If the job was interrupted by Ctrl-C; the queries
            that had finished are in the log.
    """
    context = multiprocessing.get_context("spawn")
    scenes: multiprocessing.Queue = context.Queue()
    finished: multiprocessing.Queue = context.Queue()
    workers = min(workers, len(pending))
    for scene in pending:
        scenes.put(scene)
    for _ in range(workers):
        scenes.put(None)
    processes = [
        context.Process(target=_work, args=(make_worker, arguments, scenes, finished), daemon=True)
        for _ in range(workers)
    ]
    total = sum(len(planner_seeds) for _, planner_seeds in pending)
    report_every = max(1, total // PROGRESS_REPORTS)
    written = 0

    def write(item: object) -> None:
        nonlocal written
        if isinstance(item, str):
            raise WorkerError(f"a worker failed:\n{item}")
        log.append(item)
        written += 1
        if written % report_every == 0:
            logger.info("%d of %d queries", written, total)

    def write_what_has_arrived() -> None:
        while True:
            try:
                write(finished.get_nowait())
            except queue.Empty:
                return

    # Ctrl-C only sets a flag, which the loop below reads between two queries; an
    # exception at an arbitrary point could leave a queue half read.
    interrupted = False

    def interrupt(*_: object) -> None:
        nonlocal interrupted
        interrupted = True

    previous_handler = signal.signal(signal.SIGINT, interrupt)
    try:
        for process in processes:
            process.start()
        while written < total and not interrupted:
            try:
                write(finished.get(timeout=POLL_INTERVAL_S))
            except queue.Empty:
                if not any(process.is_alive() for process in processes):
                    raise WorkerError("all workers ended before the work was finished") from None
            died = [process.exitcode for process in processes if process.exitcode]
            if died:
                # A worker that failed has sent its traceback; writing it raises the error.
                write_what_has_arrived()
                raise WorkerError(f"a worker died with exit code {died[0]}")
        if interrupted:
            # Keep what has finished already and has not been read yet.
            write_what_has_arrived()
            raise KeyboardInterrupt
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        started = [process for process in processes if process.pid is not None]
        for process in started:
            process.terminate()
        for process in started:
            process.join()
        # Nothing is read from the queues any more; do not wait for them at exit.
        scenes.cancel_join_thread()
        finished.cancel_join_thread()
