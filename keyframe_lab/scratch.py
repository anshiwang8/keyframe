"""Reusable arrays for work that happens on every frame.

A freed array of about half a megabyte or more goes straight back to Windows, so allocating the
next one costs a page fault per 4 KB. For one 480p float mask that is 0.25-0.3 ms, ten times the
work done on it, and an in-between frame needs a dozen such arrays when the person is large.

`take(shape)` returns an array with arbitrary contents from a small per-thread store. A buffer is
handed out again only when nothing refers to it any more (its reference count says so), so a
caller may keep the result as long as it likes. It never changes a computed value.
"""

from __future__ import annotations

import sys
import threading

import numpy as np

KEEP = 12  # buffers kept per thread; beyond that, arrays are allocated the ordinary way
_LOCAL = threading.local()


def _references(store, i):
    return sys.getrefcount(store[i])


_UNUSED = _references([np.empty(1, np.uint8)], 0)  # a buffer that only its list refers to


def take(shape, dtype=np.float32):
    """A C-contiguous array of `shape` with arbitrary contents, owned by the caller."""
    size = int(np.prod(shape)) * np.dtype(dtype).itemsize
    try:
        store = _LOCAL.store
    except AttributeError:
        store = _LOCAL.store = []
    spare = None
    for i in range(len(store)):
        if _references(store, i) == _UNUSED:
            if store[i].nbytes >= size:
                return store[i][:size].view(dtype).reshape(shape)  # refers to the buffer
            spare = i
    if spare is not None:
        del store[spare]  # too small: replace it
    elif len(store) >= KEEP:
        return np.empty(shape, dtype)
    # Room to grow: boxes change size from frame to frame.
    store.append(np.empty(size + size // 4 + 64, np.uint8))
    return store[-1][:size].view(dtype).reshape(shape)


def zeros(shape, dtype=np.float32):
    a = take(shape, dtype)
    a.fill(0)
    return a


def copy(x):
    a = take(x.shape, x.dtype)
    np.copyto(a, x)
    return a
