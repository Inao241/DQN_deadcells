"""Drive the modded game from the command line (lockstep): press keys, run frames, take a screenshot.

    python dcmod/drive.py shot out.png              # screenshot of the game window
    python dcmod/drive.py run 60                    # run 60 frames, no keys
    python dcmod/drive.py tap 13 [frames]           # press+release key code 13 (Enter), then frames
    python dcmod/drive.py hold 39 120               # hold key 39 (right) for 120 frames
Several commands can be chained: run 30 tap 13 run 60 shot a.png
"""
import sys

import win32gui
from PIL import ImageGrab

from probe_bridge import Bridge


def shot(path):
    hwnd = win32gui.FindWindow("SDL_app", "Dead Cells with Core Modding")
    if not hwnd:
        raise SystemExit("game window not found")
    l, t, r, b = win32gui.GetWindowRect(hwnd)
    ImageGrab.grab((l, t, r, b), all_screens=True).save(path)
    print("saved", path, (r - l, b - t))


def main(argv):
    b = Bridge()
    i = 0
    r = None
    while i < len(argv):
        c = argv[i]
        if c == "shot":
            shot(argv[i + 1]); i += 2
        elif c == "run":
            r = b.call(cmd="step", down=[], frames=int(argv[i + 1])); i += 2
        elif c == "tap":
            b.call(cmd="step", down=[int(argv[i + 1])], frames=2)
            r = b.call(cmd="step", down=[], frames=10); i += 2
        elif c == "hold":
            r = b.call(cmd="step", down=[int(argv[i + 1])], frames=int(argv[i + 2]))
            r = b.call(cmd="step", down=[], frames=2); i += 3
        else:
            raise SystemExit("unknown command " + c)
    print(r or b.call(cmd="state"))


if __name__ == "__main__":
    main(sys.argv[1:])
