import gc
import time

import torch
import cv2
import torchvision.transforms as transforms
import dxcam
import win32gui
import numpy as np

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WINDOW_TITLE = "Dead cells"   # FindWindow is case-insensitive
NO_FRAME_TIMEOUT_S = 10.0     # the game redraws at 60 fps: no new frame for this long = capture is broken
RECOVER_TIMEOUT_S = 600.0     # give up (RuntimeError -> run stops cleanly, exit code 3) after this long
RETRY_EVERY_S = 2.0


class CaptureLost(Exception):
    """Desktop Duplication stopped delivering frames: screen locked (Win+L / screen saver),
    monitor switched off or asleep (a DisplayPort monitor then disappears from Windows),
    display mode change, UAC prompt, GPU driver reset..."""


class GetScreen:
    """Grabs 4 consecutive frames of the game window as a (4, 128, 128) tensor.

    If capture breaks, grab() blocks and rebuilds the dxcam camera (re-enumerating the
    monitors) every RETRY_EVERY_S until it works again, then returns normally. Each such
    outage increments `n_lost`, so the caller can tell that the game kept running without
    the agent (GameSession ends that episode and does not learn from it). `on_lost` is
    called once at the start of an outage (GameSession uses it to release all keys).
    If capture is still broken after `recover_timeout_s`, grab() raises RuntimeError."""

    def __init__(self, recover_timeout_s=RECOVER_TIMEOUT_S):
        self.transform = transforms.Compose([transforms.ToTensor()])
        self.recover_timeout_s = recover_timeout_s
        self.n_lost = 0
        self.on_lost = None
        self.hWnd = win32gui.FindWindow(None, WINDOW_TITLE)
        if not self.hWnd:
            raise RuntimeError("Dead Cells window not found - is the game running?")
        self.region = self._window_region()
        self.size = (self.region[2] - self.region[0], self.region[3] - self.region[1])
        self.cam = self._new_camera()

    # ------------------------------------------------------------------ capture
    def _window_region(self):
        left, top, right, bot = win32gui.GetWindowRect(self.hWnd)
        return (left, top, right, bot)

    @staticmethod
    def _raise_lost(*_args, **_kw):
        raise CaptureLost("desktop duplication access lost")

    def _new_camera(self, fresh=False):
        if fresh:
            old, self.cam = getattr(self, "cam", None), None
            try:
                if old is not None:
                    old.release()
            except Exception:
                pass
            del old
            gc.collect()
            try:
                # dxcam 0.0.5 enumerates the monitors once at import and caches one camera per
                # monitor; a monitor that was switched off comes back as a new output, so start over
                factory = getattr(dxcam, "__factory")
                factory._camera_instances.clear()
                dxcam.Singleton._instances.pop(type(factory), None)
                setattr(dxcam, "__factory", type(factory)())
            except Exception as e:
                print("(could not reset the dxcam factory: %r)" % (e,))
        cam = dxcam.create()
        if hasattr(cam, "_on_output_change"):
            # dxcam 0.0.5 handles ACCESS_LOST itself in a busy `while True` retry loop that never
            # gives up (and then silently continues as if nothing happened): report it instead
            cam._on_output_change = self._raise_lost
        return cam

    def _grab_frame(self):
        t0 = time.monotonic()
        while True:
            img = self.cam.grab(region=self.region)   # None = no new frame since the last grab
            if img is not None:
                return img
            if time.monotonic() - t0 > NO_FRAME_TIMEOUT_S:
                raise CaptureLost("no new frame for %.0f s" % NO_FRAME_TIMEOUT_S)

    def _recover(self, err):
        self.n_lost += 1
        print("\nSCREEN CAPTURE LOST (%r) - waiting for it to come back (up to %.0f s). "
              "Is the screen locked or the monitor off?" % (err, self.recover_timeout_s))
        if self.on_lost is not None:
            try:
                self.on_lost()
            except Exception:
                pass
        t0 = time.monotonic()
        last = err
        while time.monotonic() - t0 < self.recover_timeout_s:
            time.sleep(RETRY_EVERY_S)
            try:
                self.cam = self._new_camera(fresh=True)
                region = self._window_region()
                if (region[2] - region[0], region[3] - region[1]) != self.size:
                    # a display change can resize/move windows: put the game window back to its size
                    win32gui.MoveWindow(self.hWnd, region[0], region[1], self.size[0], self.size[1], True)
                    time.sleep(0.5)
                    region = self._window_region()
                self.region = region
                img = self._grab_frame()
                print("screen capture recovered after %.0f s" % (time.monotonic() - t0))
                return img
            except Exception as e:
                last = e
        raise RuntimeError("screen capture lost for %.0f s (last error: %r). Keep the monitor on and the "
                           "screen unlocked while experiments run" % (self.recover_timeout_s, last))

    def _frame(self):
        try:
            return self._grab_frame()
        except Exception as e:
            return self._recover(e)

    # ------------------------------------------------------------------ public
    def grab(self):
        frames = []
        while len(frames) < 4:
            IMG = self._frame()
            IMG = IMG[150:400][:]
            IMG = cv2.cvtColor(IMG, cv2.COLOR_BGR2GRAY)
            IMG = cv2.resize(IMG, (128, 128))

            frames.append(torch.squeeze(self.transform(IMG)))
        # shape (4,128,128)
        return torch.stack(frames).to(DEVICE)

    def show(self):
        IMG = self._frame()
        IMG = IMG[150:400][:]
        IMG = cv2.cvtColor(IMG, cv2.COLOR_BGR2GRAY)
        IMG = cv2.resize(IMG, (128, 128))
        cv2.imshow("Screenshot", IMG)
        cv2.waitKey(0)


if __name__ == '__main__':
    import pygetwindow
    win = pygetwindow.getWindowsWithTitle('Dead Cells')[0]
    win.size = (960, 540)
    a = GetScreen()
    a.show()
