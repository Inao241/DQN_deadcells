"""Smoke test for the RLBridge mod: connect, read state, run frames, time them."""
import json
import socket
import sys
import time


class Bridge:
    def __init__(self, port=5555, timeout=30.0):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.f = self.sock.makefile("rwb")

    def call(self, **msg):
        self.f.write((json.dumps(msg) + "\n").encode())
        self.f.flush()
        reply = json.loads(self.f.readline())
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 5555
    b = Bridge(port)
    print("state:", b.call(cmd="state"))
    for frames in (1, 10, 60, 600):
        t = time.perf_counter()
        r = b.call(cmd="step", down=[], frames=frames)
        wall = (time.perf_counter() - t) * 1000
        print(f"{frames:4d} frames: game-side {r['ms']:.1f} ms, round trip {wall:.1f} ms "
              f"-> {frames / (wall / 1000):.0f} fps, frame={r['frame']}")
    # 100 small steps, like an agent at 8 frames/step
    t = time.perf_counter()
    for _ in range(100):
        r = b.call(cmd="step", down=[], frames=8)
    wall = time.perf_counter() - t
    print(f"100 steps x 8 frames: {wall * 1000 / 100:.1f} ms/step, {800 / wall:.0f} fps")
    print("state:", r)
