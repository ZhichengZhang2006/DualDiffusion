"""Share repeated, pure feature computations only within a single forward."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

_features = ContextVar('image_features', default=None)


@contextmanager
def shared_features():
    token = _features.set({})
    try:
        yield
    finally:
        _features.reset(token)


def once(fn):
    @wraps(fn)
    def call(*args, **kwargs):
        cache = _features.get()
        if cache is None or kwargs:
            return fn(*args, **kwargs)
        # Tensors and modules use identity hashes. Holding the arguments prevents
        # reusing storage for a different object during this forward.
        key = (fn, args)
        if key not in cache:
            cache[key] = fn(*args)
        return cache[key]
    return call
