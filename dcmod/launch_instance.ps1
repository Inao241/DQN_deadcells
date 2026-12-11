# Launch one more modded game for parallel data collection (instance k >= 1, RLBridge port 5555 + k),
# without touching the other instances. Usage: powershell -File dcmod\launch_instance.ps1 -Index 1
#
# Instance k runs from its own copy of the game folder, <main game folder>_<k+1> (made here on first use
# with robocopy, ~2.3 GB), with the RLBridge build of the main folder copied in, and DCCM's paths
# pointed at the copy (otherwise it resolves the game root, saves and logs to the main folder; recipe
# verified 2026-12-08, two instances on one Steam account). Instance 0 is the main game:
# dcmod\rebuild_and_launch.ps1 (which stops EVERY instance: rebuild first, then launch the others).
# -ModDir: take RLBridge from this build output instead of the main folder's installed copy (e.g. a
# `dotnet build -o <dir>` made while the main game runs and locks its RLBridge.dll)
param([Parameter(Mandatory = $true)][int]$Index, [string]$Game = "", [string]$ModDir = "")
$ErrorActionPreference = "Stop"
# DCCM runs on the .NET in the user profile (as in rebuild_and_launch.ps1): without it the host exits
# at once with 0x80008081
$env:DOTNET_ROOT = "$env:USERPROFILE\.dotnet"
$env:PATH = "$env:USERPROFILE\.dotnet;$env:PATH"
if ($Index -lt 1) { "Index must be >= 1 (instance 0 is the main game: rebuild_and_launch.ps1)"; exit 1 }
foreach ($v in "DCCM_MDK_ROOT", "DEAD_CELLS_GAME_PATH", "DCCM_MDK_BIN_ROOT") {
    Set-Item "env:$v" ([Environment]::GetEnvironmentVariable($v, "User"))
}
if (-not $Game) { $Game = if ($env:DEAD_CELLS_GAME_PATH) { $env:DEAD_CELLS_GAME_PATH } else { "C:\code\DQN_deadcell\DeadCellsMod" } }
$Game = $Game.TrimEnd("\")
$copy = "${Game}_$($Index + 1)"
$port = 5555 + $Index
if (-not (Test-Path $copy)) {
    "copying $Game -> $copy (first use) ..."
    robocopy $Game $copy /E /NFL /NDL /NJH /NJS /NP /XD logs | Out-Null
    if ($LASTEXITCODE -ge 8) { "robocopy failed ($LASTEXITCODE)"; exit 1 }
}
# the newest RLBridge build (rebuild_and_launch.ps1 installs it into the main folder only)
if ($ModDir) {
    foreach ($f in "RLBridge.dll", "RLBridge.pdb") { Copy-Item "$ModDir\$f" "$copy\coremod\mods\RLBridge\$f" -Force }
} else {
    robocopy "$Game\coremod\mods\RLBridge" "$copy\coremod\mods\RLBridge" /E /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -ge 8) { "copying the mod failed ($LASTEXITCODE)"; exit 1 }
}
# stop this instance only
Get-Process DeadCellsModding -ErrorAction SilentlyContinue |
    Where-Object { $_.Path -and $_.Path.StartsWith("$copy\", [StringComparison]::OrdinalIgnoreCase) } |
    Stop-Process -Force -Confirm:$false
Start-Sleep -Milliseconds 500
$env:DC_RL_PORT = "$port"
$env:DCCM_OverridePath_GAME_ROOT = "$copy\"
$env:DCCM_OverridePath_CORE_ROOT = "$copy\coremod"
$env:DCCM_OverridePath_SAVE_ROOT = "$copy\save"
$env:DEAD_CELLS_GAME_PATH = $copy
# the MDK paths of the main folder (user env vars), moved to the copy
$env:DCCM_MDK_ROOT = ([Environment]::GetEnvironmentVariable("DCCM_MDK_ROOT", "User")).Replace($Game, $copy)
$env:DCCM_MDK_BIN_ROOT = ([Environment]::GetEnvironmentVariable("DCCM_MDK_BIN_ROOT", "User")).Replace($Game, $copy)
$log = "$copy\coremod\logs\log_latest.log"
if (Test-Path $log) { Remove-Item $log -Force }
Start-Process -FilePath "$copy\coremod\core\host\startup\DeadCellsModding.exe" -WorkingDirectory $copy | Out-Null
$t = 0
while ($t -lt 180) {
    Start-Sleep 2; $t += 2
    if ((Test-Path $log) -and (Select-String -Path $log -Pattern "RLBridge listening" -Quiet)) {
        Start-Sleep 6
        $alive = Get-Process DeadCellsModding -ErrorAction SilentlyContinue |
            Where-Object { $_.Path -and $_.Path.StartsWith("$copy\", [StringComparison]::OrdinalIgnoreCase) }
        if (-not $alive) { "instance $Index quit right after starting - see $log"; exit 1 }
        "instance $Index listening on port $port after $t s"; exit 0
    }
}
"instance $Index did not start listening within 180 s"; exit 1
