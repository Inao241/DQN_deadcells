# Stop the modded game, rebuild RLBridge (auto-installs into coremod/mods), relaunch, wait until the
# mod listens. Usage: powershell -File dcmod\rebuild_and_launch.ps1 [-NoBuild] [-Game <game folder>]
# -Game: the game folder with DCCM installed; default: the user env var DEAD_CELLS_GAME_PATH (set for
# the MDK, see dcmod\README.md), else the path on the author's PC.
param([switch]$NoBuild, [switch]$Trace, [string]$Game = "")
if ($Trace) { $env:DC_RL_TRACE = "1" } else { Remove-Item env:DC_RL_TRACE -ErrorAction SilentlyContinue }
$ErrorActionPreference = "Stop"
$env:DOTNET_ROOT = "$env:USERPROFILE\.dotnet"
$env:PATH = "$env:USERPROFILE\.dotnet;$env:PATH"
foreach ($v in "DCCM_MDK_ROOT", "DEAD_CELLS_GAME_PATH", "DCCM_MDK_BIN_ROOT") {
    Set-Item "env:$v" ([Environment]::GetEnvironmentVariable($v, "User"))
}
if (-not $Game) { $Game = if ($env:DEAD_CELLS_GAME_PATH) { $env:DEAD_CELLS_GAME_PATH } else { "C:\code\DQN_deadcell\DeadCellsMod" } }
Get-Process DeadCellsModding -ErrorAction SilentlyContinue | Stop-Process -Force -Confirm:$false
Start-Sleep -Milliseconds 500
if (-not $NoBuild) {
    Push-Location "$PSScriptRoot\RLBridge"
    $out = dotnet build 2>&1
    Pop-Location
    if ($LASTEXITCODE -ne 0) { $out | Select-String "error" | ForEach-Object { $_.Line }; exit 1 }
}
$log = "$Game\coremod\logs\log_latest.log"
if (Test-Path $log) { Remove-Item $log -Force }
Start-Process -FilePath "$Game\coremod\core\host\startup\DeadCellsModding.exe" -WorkingDirectory $Game | Out-Null
$t = 0
while ($t -lt 180) {
    Start-Sleep 2; $t += 2
    if ((Test-Path $log) -and (Select-String -Path $log -Pattern "RLBridge listening" -Quiet)) {
        # the mod listens before the game connects to Steam; without Steam the game quits ~3 s later
        Start-Sleep 6
        if (-not (Get-Process DeadCellsModding -ErrorAction SilentlyContinue)) {
            if (Select-String -Path $log -Pattern "Steam init failed" -Quiet) { "the game quit: Steam init failed (is Steam running and logged in to the account that owns Dead Cells?)" }
            else { "the game quit right after starting - see $log" }
            exit 1
        }
        "listening after $t s"; exit 0
    }
}
"mod did not start listening within 180 s"; exit 1
