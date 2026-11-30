"""Coordinate prediction and receipt files shared by place-review replay jobs."""

import os
from contextlib import ExitStack, contextmanager


@contextmanager
def lock_parents(paths, *, exclusive):
    # Both the producer and reader take the same locks in the same order.
    if not exclusive and os.name == "nt":
        # Read-only replays can always verify an exported pair by digest.
        yield
        return
    import fcntl

    mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    with ExitStack() as cleanup:
        for directory in sorted({p.resolve().parent for p in paths}):
            fd = os.open(directory, os.O_RDONLY)
            cleanup.callback(os.close, fd)
            fcntl.flock(fd, mode)
        yield


def publish_pair(stream, report, predictions_path, receipt_path):
    """Install the staged pair, rolling back an incomplete replacement on I/O failure."""
    with lock_parents((predictions_path, receipt_path), exclusive=True):
        previous = stream.parent / "previous"
        if predictions_path.exists():
            os.link(predictions_path, previous)
        stream.replace(predictions_path)
        try:
            report.replace(receipt_path)
        except OSError:
            if previous.exists():
                previous.replace(predictions_path)
            else:
                predictions_path.unlink()
            raise
