"""What a running sim station and the ``rd`` commands attached to it exchange.

Requests and replies are length-prefixed pickles on a Unix socket in the sim
configuration directory (only its owner can reach it). Camera frames do not
travel on the socket: the station writes each camera's frames into two slots of
a shared-memory block, alternating between them, and a reader copies the newest.
A slot is rewritten only two frames after it was published, so a copy (a few
milliseconds) never sees a frame being written; the sequence numbers confirm it.
"""

from __future__ import annotations

import pickle
import socket
import struct
from pathlib import Path

import numpy as np

SOCKET_NAME = "station.sock"
_LENGTH = struct.Struct("!I")


def socket_path(config_dir: Path) -> Path:
    return Path(config_dir).expanduser() / SOCKET_NAME


def send(sock: socket.socket, obj) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(_LENGTH.pack(len(data)) + data)


def recv(sock: socket.socket):
    (size,) = _LENGTH.unpack(_recv_exact(sock, _LENGTH.size))
    return pickle.loads(_recv_exact(sock, size))


def _recv_exact(sock: socket.socket, size: int) -> bytes:
    buf = bytearray(size)
    view = memoryview(buf)
    got = 0
    while got < size:
        n = sock.recv_into(view[got:], size - got)
        if n == 0:
            raise ConnectionError("the sim station closed the connection")
        got += n
    return bytes(buf)


def _align(n: int) -> int:
    return (n + 7) // 8 * 8


class FrameSlots:
    """One camera's two frame slots in a shared-memory buffer.

    Layout: ``int64[2]`` = (newest sequence number, 0), then per slot an
    ``int64[4]`` header (sequence, timestamp ns, physics state sequence, 0),
    the BGR image, the depth image (metres, when rendered) and the joint state.
    """

    def __init__(self, buf, *, width: int, height: int, depth: bool, nq: int):
        self.width, self.height, self.depth, self.nq = width, height, depth, nq
        self.newest = np.ndarray((2,), np.int64, buf, 0)
        self._slots = []
        offset = 16
        for _ in range(2):
            header = np.ndarray((4,), np.int64, buf, offset)
            offset += 32
            color = np.ndarray((height, width, 3), np.uint8, buf, offset)
            offset = _align(offset + color.nbytes)
            dep = None
            if depth:
                dep = np.ndarray((height, width), np.float32, buf, offset)
                offset = _align(offset + dep.nbytes)
            qpos = np.ndarray((nq,), np.float64, buf, offset)
            offset += qpos.nbytes
            self._slots.append((header, color, dep, qpos))

    @staticmethod
    def size(*, width: int, height: int, depth: bool, nq: int) -> int:
        slot = 32 + _align(width * height * 3) + 8 * nq
        if depth:
            slot += _align(width * height * 4)
        return 16 + 2 * slot

    def write(self, frame) -> None:
        header, color, dep, qpos = self._slots[frame.seq % 2]
        color[...] = frame.color_bgr
        if dep is not None and frame.depth is not None:
            dep[...] = frame.depth
        qpos[...] = frame.qpos
        header[:3] = (frame.seq, frame.timestamp_ns, frame.state_seq)
        self.newest[0] = frame.seq

    def read(self, after: int):
        """A copy of the newest frame if it is newer than ``after``, else None."""
        from raiden_sim.render.core import Frame

        seq = int(self.newest[0])
        if seq <= after:
            return None
        header, color, dep, qpos = self._slots[seq % 2]
        out = (
            color.copy(),
            None if dep is None else dep.copy(),
            qpos.copy(),
            int(header[1]),
            int(header[2]),
        )
        if int(header[0]) != seq or int(self.newest[0]) >= seq + 2:
            return None  # overwritten while copying (the reader stalled); retry
        return Frame(
            seq=seq,
            color_bgr=out[0],
            depth=out[1],
            timestamp_ns=out[3],
            qpos=out[2],
            state_seq=out[4],
        )
