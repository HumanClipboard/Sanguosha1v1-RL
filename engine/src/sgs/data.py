"""Decode the simulator view shared with the web table."""
import numpy as np


def observations(env):
    yield from decode_observations(env.observe())


def decode_observations(data):
    buf = np.frombuffer(data, dtype="<i4")
    pos = 0
    while pos < len(buf):
        n, m = map(int, buf[pos : pos + 2])
        pos += 2
        entities = buf[pos : pos + n * 16].reshape(n, 16)
        pos += n * 16
        actions = buf[pos : pos + m * 4].reshape(m, 4)
        pos += m * 4
        yield entities, actions
