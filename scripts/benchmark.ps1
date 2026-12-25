# M9's benchmark: replays each 60-second camera path at native 1440p in the release build and reduces its per-pass
# timings to the ledger (the design notes). It refuses a heavily loaded GPU (a game or a shader workload)
# unless -Force. Everyday apps on the 3D engine (a browser) are the conditions players run in, so they don't stop it:
# the report lists them beside the timings.
#
#   ./scripts/benchmark.ps1 -Label before-filter
#   ./scripts/benchmark.ps1 -Label after-filter -Seconds 15 -Scene backrooms   # a quick comparison on part of a route
[CmdletBinding()]
param(
    [string]$Label = 'latest',
    [string[]]$Scene = @('backrooms', 'sponza'),
    [double]$Seconds = 60,
    [string]$Baseline = 'docs/benchmarks/baseline.csv',
    [string[]]$AppArguments = @(),
    [switch]$Force
)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)

$app = 'out/build/windows-msvc-release/src/app/VulkanClarity.exe'
if (-not (Test-Path $app)) {
    throw "no release build at ${app}: run ./scripts/build.ps1 -Preset windows-msvc-release -NoTest"
}

# Other shader and game workloads skew every timing (the desktop idles near 15 W, a loaded card draws over 100).
$power = [double](nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits)
if ($power -gt 40 -and -not $Force) {
    throw "the GPU is drawing $power W: something else is running. Close it, or pass -Force and distrust the numbers"
}

# Power misses a light but steady load (one app's window once took 25% of the 3D engine at 27 W). Those loads are what a
# player's machine runs beside a game, so they're recorded, not refused; compare a run with its baseline's conditions.
function Get-GpuCompetitors {
    (Get-Counter '\GPU Engine(*engtype_3D)\Utilization Percentage' -ErrorAction SilentlyContinue).CounterSamples |
        Where-Object { $_.CookedValue -gt 10 -and $_.InstanceName -match 'pid_(\d+)' } | ForEach-Object {
            '{0} at {1:n0}%' -f (Get-Process -Id ([int]$Matches[1])).ProcessName, $_.CookedValue
        }
}
$beside = [Collections.Generic.List[string]]::new()
foreach ($competitor in @(Get-GpuCompetitors)) { $beside.Add("before the routes: $competitor") }

$paths = 'out/benchmark'
if (-not ((Test-Path "$paths/backrooms.txt") -and (Test-Path "$paths/sponza.txt"))) {
    python tools/benchmark/make_paths.py --no-check
    if ($LASTEXITCODE -ne 0) { throw 'make_paths.py failed' }
}

$run = "$paths/$Label"
New-Item -ItemType Directory -Force $run | Out-Null
Remove-Item "$run/*.csv" -ErrorAction SilentlyContinue

$packages = @{ backrooms = @('--scene', 'backrooms'); sponza = @('--scene', 'sponza', '--scene', 'sponza_lights') }
$frames = [int]($Seconds * 60)
foreach ($name in $Scene) {
    $clock = [Diagnostics.Stopwatch]::StartNew()
    # Clocks and temperature beside the timings: compute-bound passes follow the core clock, which falls as the card warms.
    $monitor = Start-Process nvidia-smi -PassThru -NoNewWindow -RedirectStandardOutput "$run/$name.gpu.txt" -ArgumentList @(
        '--query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw', '--format=csv,noheader,nounits', '-l', '5')
    $command = @('--no-validation', '--headless', '--realtime', '--sync', 'precise', '--size', '2560x1440', '--frames', $frames) +
        $packages[$name] + @('--replay-path', "$paths/$name.txt", '--timings-csv', "$run/$name.csv") + $AppArguments
    & $app @command 2>&1 | Out-File "$run/$name.log" -Encoding utf8
    $failed = $LASTEXITCODE -ne 0
    Stop-Process -Id $monitor.Id -ErrorAction SilentlyContinue
    if ($failed) { throw "$name failed: see $run/$name.log" }
    # Samples under load only: the first are the scene loading.
    $samples = @(Get-Content "$run/$name.gpu.txt" | ForEach-Object { , ($_ -split ',\s*') } | Where-Object { [double]$_[3] -gt 60 })
    $sorted = @($samples | ForEach-Object { [double]$_[0] } | Sort-Object)
    $median = if ($sorted.Count) { $sorted[[int]($sorted.Count / 2)] } else { 0 }
    $hottest = if ($samples.Count) { ($samples | ForEach-Object { [double]$_[2] } | Measure-Object -Maximum).Maximum } else { 0 }
    Write-Host ("{0}: {1} frames in {2:n0} s, core clock {3} MHz, up to {4} C" -f $name, $frames, $clock.Elapsed.TotalSeconds, $median, $hottest)
    foreach ($competitor in @(Get-GpuCompetitors)) { $beside.Add("after ${name}: $competitor") }
}

$reduce = @('tools/benchmark/reduce.py', '--run', $run, '--paths', $paths)
if (Test-Path $Baseline) { $reduce += @('--baseline', $Baseline) }
python @reduce
if ($LASTEXITCODE -ne 0) { throw 'reduce.py failed' }
$conditions = if ($beside.Count) { "Beside it on the 3D engine: $($beside -join '; ')." } else { 'Nothing else on the 3D engine.' }
if ($AppArguments.Count) { $conditions = "App arguments: $($AppArguments -join ' '). $conditions" }
Add-Content "$run/report.md" "`n$conditions"
Write-Host $conditions
