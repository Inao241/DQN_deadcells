# dcmod: the lockstep Dead Cells environment (RLBridge mod)

The paper's environment since 2026-12-01. `RLBridge/` is a mod for
[Dead Cells Core Modding (DCCM)](https://github.com/dead-cells-core-modding/core) that turns the game
into a lockstep RL environment. While a client is connected, the game only advances when the agent
acts. One agent step runs 12 game frames with a fixed time step, using the same key timing as the
original real-time env (`lib/Actions.py`). The mod renders the last 4 frames and turns them into the
observation from the GPU back buffer: same crop, gray weights and 128x128 resize as `lib/GetScreen.py`.
HP is read straight from the game objects. The results therefore do not depend on machine speed or on
how long the agent takes to compute.

The Python side is `lib/mod_env.py` (`ModSession`). It has the same interface as the screen-grab
`GameSession`, so every training and eval script takes `--backend mod [--mod-port 5555]`. Runs on
the two backends are separate experiments and are never mixed (`backend` is part of the resume key).
The wire protocol (one JSON line per request and reply, over TCP on 127.0.0.1) is documented at the
top of `RLBridge/RLBridgeMod.cs`.

## Setup (Windows)

1. **Dead Cells on Steam.** Steam must stay running and logged in to the account that owns the
   game. If Steam closes, restarts or switches account, the modded game exits.
2. **DCCM.** Install it into a copy of the game folder, following DCCM's own instructions. That
   folder then holds `coremod\` and `coremod\core\host\startup\DeadCellsModding.exe`.
3. **.NET SDK 11** in `%USERPROFILE%\.dotnet` (the mod targets `net11.0`). The DCCM MDK comes from
   NuGet (`DeadCellsCoreModding.MDK`, see `RLBridge/RLBridge.csproj`).
4. **User environment variables** for the MDK (`<game>` = the folder from step 2):

   | Variable | Value |
   |---|---|
   | `DEAD_CELLS_GAME_PATH` | `<game>` |
   | `DCCM_MDK_ROOT` | `<game>\coremod\core\mdk` |
   | `DCCM_MDK_BIN_ROOT` | `<game>\coremod\core\mdk\tools\` |

5. **Build, install and start:**

       powershell -ExecutionPolicy Bypass -File dcmod\rebuild_and_launch.ps1 [-NoBuild] [-Game <game>]

   The script stops the modded game if it is running, then builds `RLBridge`; the build installs
   the mod into `<game>\coremod\mods\RLBridge`. It then starts the game and waits until the log
   shows `RLBridge listening`. `-NoBuild` only restarts the game. `-Game` defaults to
   `DEAD_CELLS_GAME_PATH`.

## Run

Double-click `RUN_mod.bat`. It starts the game if it is not running, then runs the whole paper queue
in the modded env:

1. the random baseline;
2. the ablation (5 configs x 4 seeds, 180k steps), into `runs_mod\`;
3. the baselines (5 algorithms x 3 seeds), into `runs_baselines_mod\`.

Finished runs are skipped and unfinished ones resume. Type `q` + Enter in the console to stop; this
also closes the game. A game error (exit code 3) restarts the game and resumes automatically. The
game's crash report is copied to `runs_mod\crashes\`.

Single runs work as usual with the extra flags, e.g.
`python train_ablation.py --run-dir runs_mod\double_per\seed0 --double 1 --per 1 --backend mod ...`.

The first `ModSession` puts the game into training mode with the paper's loadout:
NunchuckPan + WarriorShield, 15/7/7 stats, perk P_DmgKill. It then loads the Concierge's arena
(level `Bridge`). A reset reloads that room and walks in, which takes about 1 s.

## Known issues

- **CLR crash, about once per training hour.** The game crashes now and then with an `Invalid
  Program: attempted to call a UnmanagedCallersOnly method from managed code` error. It happens
  inside DCCM's `Boot.update` hook chain and is not fixed. `RUN_mod.bat` restarts the game and resumes.
- **Two windows with the same title.** The DCCM console has the same title as the game window, so
  the game is found by its window class `SDL_app`. The observation crop is calibrated for the
  944x501 back buffer that the window resize gives; at the default 1280x720 the env refuses to start.

## Files

| File | What it is |
|---|---|
| `RLBridge/` | the mod (C#): lockstep stepping, virtual keys, observation capture, state, reset helpers |
| `rebuild_and_launch.ps1` | build + install the mod, (re)start the game, wait until the mod listens |
| `tools/ApiIndex/` | dumps the public API of DCCM's game proxy to a text index, for looking up game functions: `dotnet run -- <game>\coremod\cache\GameProxy.dll dcmod\game_api_index.txt` (the output is generated and not committed) |
