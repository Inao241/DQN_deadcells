"""Game-speed-aware waits.

Every wait that stands for game time (key holds in lib/Actions.py, the walk into the boss room
in lib/env.py, the recovery walk and force_end in ablation_common.py) was tuned at 2x. At game speed s it is multiplied by SCALE = 2 / s, so it keeps lasting the
same GAME time. At 2x SCALE = 1: exactly the old timing. Speed 0 / None ("leave the speed
alone", e.g. Cheat Engine by hand) is assumed to be 2x.

set_game_speed() is called by ablation_common.GameSession; the old train.py / run.py never
call it and keep the 2x timing.
"""
import time

REF_SPEED = 2.0   # the speed all the waits were tuned at
SCALE = 1.0
# The death screen / respawn / level load in lib/env.py are NOT scaled (real time; the 5x pilot
# on 2026-10-31 never reached the boss room when they were). After the scaled walk, env keeps
# walking right until the boss HP can be read, at most this long (real seconds):
WALK_EXTRA_MAX_S = 10.0
WALK_POLL_S = 0.05
SPEED = None
# Fixed real-time waits of the reset, and the shorter ones measured at 3x (probe_reset_timing.py,
# 2026-11-01): the screen is back 4.72-4.94 s after death and keys work from then on; the boss HP can
# be read ~2.9 s after the 2nd R, but a walk started right then is cut short (+0.5 s keeps the same
# start position). 16.2 s -> 11.9 s. Other speeds were not measured and keep the old waits.
# FAST_LOAD_TIMEOUT_S 8 -> 10 s (2026-11-09): a load in the dqn seed2 baseline took longer than 8 s,
# so all 3 recoveries timed out and the run quit.
# FAST_DEATH_WAIT_S 5.3 -> 6.5 s (2026-11-11, double_per seed3 at ~90k): now and then the 1st R after
# death was lost (player left standing at the closed gate by the respawn point, "R to open"), and it
# took all 3 recoveries to get into the boss room. A fixed wait before the episode starts: costs
# ~1.2 s per episode, does not change what the agent sees or learns.
DEATH_WAIT_S, LOAD_WAIT_S = 8.0, 5.0
FAST_RESET_SPEED = 3.0
FAST_DEATH_WAIT_S, FAST_LOAD_TIMEOUT_S, FAST_LOAD_MARGIN_S = 6.5, 10.0, 0.5
DOOR_STEP_G = 0.3  # game time; recovery: a step right between R retries, in case all keys were lost


def set_game_speed(speed):
    global SCALE, SPEED
    SPEED = speed
    SCALE = REF_SPEED / speed if speed else 1.0
    return SCALE


def fast_reset():
    return SPEED == FAST_RESET_SPEED


def gsleep(seconds, min_real=0.0):
    """Sleep `seconds` of 2x-time, i.e. seconds * SCALE real seconds (at least min_real)."""
    time.sleep(max(seconds * SCALE, min_real))
