# The metal plan's measurement harness (the design notes, stage 0): renders the three recorded
# metal paths at chosen frames and a snap-turn reveal at native 1440p over four seeds, renders their 1024-sample
# references once, scores everything with tools/benchmark/reflection_score.py, and times the metal room in motion.
#
#   ./scripts/reflection-check.ps1 -Label baseline
#   ./scripts/reflection-check.ps1 -Label psr005 -AppArguments '--replace-max-alpha 0.05'
#   ./scripts/reflection-check.ps1 -Label psr005 -Compare baseline     # score again beside another label, no rendering
#
# Frames go to out/reflection-check/<label>/, references to out/reflection-check/references/ (about 15 minutes cold;
# -Rerender redoes them, needed after a change to anything the reference reads). About 4 minutes a label warm.
# -AppArguments is one string, split on spaces (pwsh -File flattens arrays).
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Label,
    [string]$AppArguments = '',
    [int[]]$Seeds = @(0, 1, 2, 3),
    [string[]]$Compare = @(),
    [switch]$Rerender,
    [switch]$NoTiming,
    [switch]$ScoreOnly
)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)

$app = 'out/build/windows-msvc-release/src/app/VulkanClarity.exe'
if (-not (Test-Path $app)) {
    throw "no release build at ${app}: run ./scripts/build.ps1 -Preset windows-msvc-release -NoTest"
}
$sources = 'tools/benchmark/sources'
$out = 'out/reflection-check'
$references = "$out/references"
$run = "$out/$Label"
New-Item -ItemType Directory -Force $references, $run | Out-Null

# The frame both kinds of capture share: a fixed exposure and the clamp tone mapper, so a PNG inverts to linear light
# (reflection_score.py's EV100 must match).
$common = @('--no-validation', '--headless', '--scene', 'backrooms', '--size', '2560x1440', '--ev100', '7', '--tone-mapper', 'clamp')
$extra = if ($AppArguments) { @($AppArguments.Split(' ', [StringSplitOptions]::RemoveEmptyEntries)) } else { @() }

# Path poses: the frame index on each recorded path. Clarity: slow walk 44, fast walk 54; grain: fast walk 29, the slow
# walk's end; the coarse cell's patches: squares 39.
$poses = @(
    @{ Name = 'slow-walk_44'; Path = 'metal-room-slow-walk'; Frame = 44 },
    @{ Name = 'slow-walk_85'; Path = 'metal-room-slow-walk'; Frame = 85 },
    @{ Name = 'fast-walk_29'; Path = 'metal-room-fast-walk'; Frame = 29 },
    @{ Name = 'fast-walk_54'; Path = 'metal-room-fast-walk'; Frame = 54 },
    @{ Name = 'squares_39'; Path = 'metal-room-squares'; Frame = 39 }
)
# The reveal: still for 41 frames at a view 12 degrees to the right of the recorded cube-top view, then one frame's snap
# onto it (frame index 41), held. A frame count n ends at index n - 1, so history age a is --frames 41 + a.
$revealStart = @('--camera', '-14.48,1.78,8.80,-119.3,-49.8', '--camera-motion', '0,0,0,-12', '--camera-motion-start', '40',
    '--camera-motion-frames', '1')
$revealPose = @('--camera', '-14.48,1.78,8.80,-131.3,-49.8')
$revealAges = @(1, 4, 8, 120)

function Invoke-App([string[]]$Arguments, [string]$Log) {
    & $app @Arguments 2>&1 | Out-File $Log -Encoding utf8
    if ($LASTEXITCODE -ne 0) { throw "the app failed ($LASTEXITCODE): see $Log" }
}

# References, once: each path pose as a one-frame camera path held for 1024 frames.
# -Compare only scores (rendering with it once overwrote a label's frames with the defaults).
if (-not ($ScoreOnly -or $Compare)) {
    foreach ($pose in $poses) {
        $exr = "$references/$($pose.Name).exr"
        if ((Test-Path $exr) -and -not $Rerender) { continue }
        $lines = Get-Content "$sources/$($pose.Path).txt"
        $frames = @($lines | Where-Object { $_ -like 'frame *' })
        $still = "$references/$($pose.Name).path.txt"
        # No byte order mark: the path reader wants its header as the first bytes.
        [IO.File]::WriteAllLines((Join-Path $PWD $still), [string[]](@($lines | Where-Object { $_ -notlike 'frame *' }) +
                $frames[$pose.Frame]), [Text.UTF8Encoding]::new($false))
        Write-Host "reference $($pose.Name)"
        Invoke-App ($common + @('--reference', '--replay-path', $still, '--frames', '1024', '--spp', '1024',
                '--screenshot', "$references/$($pose.Name).png", '--reference-exr', $exr)) "$references/$($pose.Name).log"
    }
    if (-not (Test-Path "$references/reveal.exr") -or $Rerender) {
        Write-Host 'reference reveal'
        Invoke-App ($common + $revealPose + @('--reference', '--frames', '1024', '--spp', '1024', '--screenshot',
                "$references/reveal.png", '--reference-exr', "$references/reveal.exr")) "$references/reveal.log"
        # What the snap uncovers: the reprojection view's red at the snap frame.
        Invoke-App ($common + $revealStart + @('--realtime', '--realtime-view', 'reprojection', '--frames', '42',
                '--screenshot', "$references/reveal_mask.png")) "$references/reveal_mask.log"
    }

    Remove-Item "$run/*.png" -ErrorAction SilentlyContinue
    $clock = [Diagnostics.Stopwatch]::StartNew()
    foreach ($seed in $Seeds) {
        foreach ($pose in $poses) {
            Invoke-App ($common + @('--realtime', '--seed', $seed, '--replay-path', "$sources/$($pose.Path).txt", '--frames',
                    ($pose.Frame + 1), '--screenshot', "$run/$($pose.Name)_s$seed.png") + $extra) "$run/last.log"
        }
        foreach ($age in $revealAges) {
            Invoke-App ($common + $revealStart + @('--realtime', '--seed', $seed, '--frames', (41 + $age), '--screenshot',
                    "$run/reveal_${age}_s$seed.png") + $extra) "$run/last.log"
        }
        Write-Host ("seed {0} done, {1:n0} s" -f $seed, $clock.Elapsed.TotalSeconds)
    }

    if (-not $NoTiming) {
        # The metal room's view, moving slowly so every frame is a moving one (the costlier case).
        Invoke-App (@('--no-validation', '--headless', '--realtime', '--scene', 'backrooms', '--sync', 'precise', '--size',
                '2560x1440', '--camera', '-17.5,1.6,7.3,-90,-12', '--camera-motion', '0.004,0,0,0.05', '--frames', '400',
                '--timings-csv', "$run/timings.csv") + $extra) "$run/timing.log"
    }
}

if (Test-Path "$run/timings.csv") {
    python tools/benchmark/reflection_score.py --timing "$run/timings.csv"
}
python tools/benchmark/reflection_score.py $Label @Compare
if ($LASTEXITCODE -ne 0) { throw 'reflection_score.py failed' }
