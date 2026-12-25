#Requires -Version 7.0
<#
.SYNOPSIS
    The fast test tier (the plan, "When tests run"). Run it once per batch of changes.

.DESCRIPTION
    1. Builds windows-msvc-debug, windows-clang-debug and windows-msvc-release. First-party code compiles with warnings
       as errors, and any compiler warning left in the build output also fails the step.
    2. Runs ctest, after every build: the debug presets run the unit tests and the validation-clean smoke runs, and
       windows-msvc-release runs the GPU tests (label "gpu"), once (decision 0093). Tests labeled "assets" need the
       git-ignored downloads (scripts/fetch-assets.ps1); without them they're excluded and the table shows a skip row.
       They test data and GPU behavior rather than the compiler, so their smoke runs and cooks run under
       windows-msvc-debug and their GPU tests under windows-msvc-release only, unless -AllPresets is given, which runs
       every test on every preset.
    3. Checks formatting with clang-format.
    4. Runs clang-tidy, using the clang-cl build's compile_commands.json, over the translation units that differ from
       origin/main (committed or not, tracked or not) or include a header that does, directly or through other headers.
       Every unit when -AllPresets or -FullTidy is given, or when .clang-tidy, CMakePresets.json, a cmake/*.cmake file
       or the top-level CMakeLists.txt changed; a subdirectory's changed CMakeLists.txt adds the units below it.
       clang-tidy runs in the background while step 2's tests run, on half the cores at idle priority (decision 0031).

    Prints one line per step and exits nonzero if any step fails. Each step's full output goes to out/check/.

    Every run records each preset whose tests passed in out/check/resume.json, keyed to the working tree and the tests
    selected. -Resume skips those presets' tests when the key still matches, so a long -AllPresets run can
    finish across sittings, stopped or failed. Builds, clang-format and clang-tidy run either way: builds are quick
    once done, and clang-tidy overlaps the tests.

.EXAMPLE
    ./scripts/check.ps1
    ./scripts/check.ps1 -NoWindow       # skip tests labeled "window", for sessions without a desktop
    ./scripts/check.ps1 -AllPresets     # also the release and ASan presets; asset tests and clang-tidy everywhere
    ./scripts/check.ps1 -FullTidy       # clang-tidy over every unit
    ./scripts/check.ps1 -AllPresets -Resume   # finish a stopped or failed run: skip presets whose tests passed
#>
param(
    [switch]$NoWindow,
    [switch]$AllPresets,
    [switch]$FullTidy,
    [switch]$Resume
)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent

if (-not (Test-Path (Join-Path $root 'external/vcpkg/.vcpkg-root'))) {
    throw 'external/vcpkg is missing. Run: git submodule update --init'
}

. (Join-Path $PSScriptRoot 'DevShell.ps1')
Enter-VcptDevShell

$logDir = Join-Path $root 'out/check'
New-Item -ItemType Directory -Force $logDir | Out-Null
$results = [System.Collections.Generic.List[object]]::new()

# A visible non-failure: something didn't run, and the table says why.
function Add-Skip([string]$Step, [string]$Detail) {
    $results.Add([pscustomobject]@{ Step = $Step; Result = 'skip'; Seconds = 0; Detail = $Detail; Log = '' })
}

function Add-Result([string]$Step, [bool]$Passed, [string]$Detail, [double]$Seconds, [string]$Log) {
    $results.Add([pscustomobject]@{
            Step    = $Step
            Result  = if ($Passed) { 'pass' } else { 'FAIL' }
            Seconds = [math]::Round($Seconds, 1)
            Detail  = $Detail
            Log     = $Log
        })
}

# The GPU tests (label "gpu") run once, in windows-msvc-release, which keeps the validation layers, VCPT_ASSERT and
# the runners' NaN checks; the debug presets run the unit tests and the smoke runs, which cover host code under the
# debug runtime (decision 0093). -AllPresets runs every test on every preset.
$gpuPreset = 'windows-msvc-release'
$presets = @('windows-msvc-debug', 'windows-clang-debug', $gpuPreset)
if ($AllPresets) {
    $presets += @('windows-clang-release', 'windows-msvc-asan')
}
# Under -AllPresets, how many GPU test entries run at once on each preset (the fast tier's run keeps the preset's 8).
$allPresetsGpuJobs = 4
# Under -AllPresets, the whole-scene GPU entries run after the others, together: beside them the catch-all gpu entry ran
# five times slower than alone in windows-msvc-debug and tripped its 120 s guard (34 s alone, 2026-10-30).
$allPresetsSceneGpuTests = '^(gpu_sponza|gpu_backrooms)$'

# Tests labeled "assets" read Sponza and Fox from the git-ignored assets/external/ (decision 0008).
$assetsPresent = (Test-Path (Join-Path $root 'assets/external/khronos/Sponza/Sponza.gltf')) -and
    (Test-Path (Join-Path $root 'assets/external/khronos/Fox/Fox.gltf'))
# Tests labeled "image" are the milestone tier's Mitsuba cross-validation, "ghosting" the nightly ghosting suite
# (plan: When tests run), and "gpuav" the frame under GPU-assisted validation (the 2026-12 audit): never run here.
$excludedLabels = @('image', 'ghosting', 'gpuav')
Add-Skip 'tests labeled image' 'skipped: milestone tier; run ctest --preset <preset> -L image'
Add-Skip 'tests labeled ghosting' 'skipped: nightly tier; run ctest --preset windows-msvc-release -L ghosting'
Add-Skip 'tests labeled gpuav' 'skipped: on demand and at milestones; run ctest --preset windows-msvc-release -L gpuav'
if ($NoWindow) {
    $excludedLabels += 'window'
}
if (-not $assetsPresent) {
    $excludedLabels += 'assets'
    Add-Skip 'tests labeled assets' 'skipped: Sponza or Fox missing; run ./scripts/fetch-assets.ps1'
}

# What a preset's passing tests stand for: the working tree, tracked and untracked files alike, and the tests selected.
# Git hashes the tree itself, by adding everything to a copy of the index: git's output decoded as text would change with
# the console's code page. Shaders compile at run time from shaders/, so an edit mid-run changes what later tests see.
function Get-TestKey {
    Push-Location $root
    try {
        $index = Join-Path $logDir 'resume.index'
        Copy-Item (git rev-parse --git-path index) $index
        # cmd sets the variable for git alone: the clang-tidy job shares this process's environment.
        $tree = cmd /c "set `"GIT_INDEX_FILE=$index`"&& git add -A 2>nul && git write-tree"
        if ($LASTEXITCODE -ne 0) {
            throw 'check.ps1: git could not hash the working tree'
        }
        return "$tree allPresets=$AllPresets excluded=$($excludedLabels -join '|')"
    }
    finally {
        Pop-Location
    }
}

# Rewritten after each preset, so a run stopped at any point keeps what passed before it. A run without -Resume starts
# the record over: a preset it hasn't reached yet no longer counts.
function Save-ResumeState {
    [pscustomobject]@{ Key = $testKey; Passed = $resumePassed } | ConvertTo-Json | Set-Content -Path $resumeFile
}

$resumeFile = Join-Path $logDir 'resume.json'
$testKey = Get-TestKey
$resumePassed = @{}
if ($Resume) {
    $saved = if (Test-Path $resumeFile) { Get-Content -Raw $resumeFile | ConvertFrom-Json -AsHashtable }
    if ($saved -and $saved.Key -eq $testKey) {
        $resumePassed = $saved.Passed
    }
    else {
        Add-Skip 'resume' 'nothing kept: no record of this working tree and test selection'
    }
}
Save-ResumeState

$totalTimer = [Diagnostics.Stopwatch]::StartNew()
Push-Location $root
try {
    # Build every preset first: clang-tidy needs the clang-cl build's compile database and generated headers, and then
    # lints on the CPU while the tests below keep the GPU busy.
    $builtPresets = [System.Collections.Generic.List[string]]::new()
    foreach ($preset in $presets) {
        # Build: configure + compile. Warnings are errors in first-party code; the count catches the rest.
        $log = Join-Path $logDir "build-$preset.log"
        $timer = [Diagnostics.Stopwatch]::StartNew()
        $output = cmake --preset $preset 2>&1 | Out-String
        $built = $LASTEXITCODE -eq 0
        $warnings = 0
        if ($built) {
            $buildOutput = cmake --build --preset $preset 2>&1 | Out-String
            $built = $LASTEXITCODE -eq 0
            $output += $buildOutput
            $warnings = ([regex]::Matches($buildOutput, '(?m)(warning C\d{4}|: warning:)')).Count
        }
        Set-Content -Path $log -Value $output
        $detail = if ($built) { "$warnings warnings" } else { 'configure or compile failed' }
        Add-Result "build $preset" ($built -and $warnings -eq 0) $detail $timer.Elapsed.TotalSeconds $log
        if ($built) {
            $builtPresets.Add($preset)
        }
    }

    $sources = Get-ChildItem -Path (Join-Path $root 'src'), (Join-Path $root 'tools'), (Join-Path $root 'tests') -Recurse -File -Include *.cpp, *.h |
        ForEach-Object FullName

    # Static analysis, in a background thread job that runs while the tests do: clang-tidy processes per translation unit
    # on half the cores, at idle priority, since the debug tests' validation layers keep the CPU busy too.
    $database = Join-Path $root 'out/build/windows-clang-debug'
    $tidyJob = $null
    if (Test-Path (Join-Path $database 'compile_commands.json')) {
        $tidyJob = Start-ThreadJob -ArgumentList $root, $database, $sources, ([bool]($AllPresets -or $FullTidy)) -ScriptBlock {
            param($root, $database, $sources, $everyUnit)
            Set-Location $root
            $timer = [Diagnostics.Stopwatch]::StartNew()
            $tidy = (Get-Command clang-tidy).Source
            $allUnits = @($sources | Where-Object { $_.EndsWith('.cpp') })
            $units = $allUnits
            $scope = 'all'
            if (-not $everyUnit) {
                # What differs from origin/main: commits not pushed yet, the working tree and untracked files.
                $base = git merge-base HEAD origin/main 2>$null
                $changed = @(@(git diff --name-only $base 2>$null) + @(git ls-files --others --exclude-standard 2>$null) |
                        Where-Object { $_ } | ForEach-Object { (Join-Path $root $_) -replace '/', '\' } | Sort-Object -Unique)
                # Lint rules and project-wide build settings touch every unit; a subdirectory's CMakeLists.txt only the
                # targets it defines, whose sources live below it (decision 0031).
                $topCMake = Join-Path $root 'CMakeLists.txt'
                $global = $changed | Where-Object {
                    $_ -match '(\.clang-tidy|\.cmake|CMakePresets\.json)$' -or $_ -ieq $topCMake }
                $cmakeDirs = @($changed | Where-Object { $_ -match 'CMakeLists\.txt$' -and $_ -ine $topCMake } |
                        ForEach-Object { (Split-Path $_ -Parent) + '\' })
                if (-not $base -or $global) {
                    $scope = 'all (build configuration or lint rules changed)'
                }
                else {
                    # Headers that changed, then every header that includes one of them, until nothing new turns up.
                    $headerFiles = Get-ChildItem -Path (Join-Path $root 'src'), (Join-Path $root 'tools'), (Join-Path $root 'tests'),
                        (Join-Path $root 'shaders/shared') -Recurse -File -Include *.h | ForEach-Object FullName
                    $dirty = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
                    $changed | Where-Object { $_.EndsWith('.h') } | ForEach-Object { [void]$dirty.Add($_) }
                    $includes = @{}
                    foreach ($file in @($headerFiles) + $allUnits) {
                        $includes[$file] = @(Select-String -Path $file -Pattern '^\s*#include\s+"([^"]+)"' |
                                ForEach-Object { ($_.Matches[0].Groups[1].Value -replace '/', '\') })
                    }
                    $includesDirty = {
                        param($file)
                        foreach ($included in $includes[$file]) {
                            foreach ($header in $dirty) {
                                if ($header.EndsWith('\' + $included, [StringComparison]::OrdinalIgnoreCase)) { return $true }
                            }
                        }
                        return $false
                    }
                    do {
                        $grew = $false
                        foreach ($header in $headerFiles) {
                            if (-not $dirty.Contains($header) -and (& $includesDirty $header)) {
                                [void]$dirty.Add($header)
                                $grew = $true
                            }
                        }
                    } while ($grew)
                    $underChangedCMake = {
                        param($file)
                        foreach ($dir in $cmakeDirs) {
                            if ($file.StartsWith($dir, [StringComparison]::OrdinalIgnoreCase)) { return $true }
                        }
                        return $false
                    }
                    $units = @($allUnits | Where-Object {
                            ($changed -contains $_) -or (& $includesDirty $_) -or (& $underChangedCMake $_) })
                    $scope = 'changed'
                }
            }
            $runs = $units | ForEach-Object -ThrottleLimit ([math]::Max(1, [Environment]::ProcessorCount / 2)) -Parallel {
                $start = [Diagnostics.ProcessStartInfo]::new($using:tidy)
                foreach ($argument in @('-p', $using:database, '--quiet', $_)) {
                    $start.ArgumentList.Add($argument)
                }
                $start.UseShellExecute = $false
                $start.RedirectStandardOutput = $true
                $start.RedirectStandardError = $true
                $process = [Diagnostics.Process]::Start($start)
                try {
                    $process.PriorityClass = [Diagnostics.ProcessPriorityClass]::Idle
                }
                catch [InvalidOperationException] {
                    # The unit finished before its priority could be set.
                }
                $errors = $process.StandardError.ReadToEndAsync()
                $text = $process.StandardOutput.ReadToEnd() + $errors.Result
                $process.WaitForExit()
                # "N warnings generated" counts suppressed diagnostics in system headers; it isn't a finding.
                $lines = $text -split '\r?\n' | Where-Object { $_ -and $_ -notmatch '^\d+ warnings? generated\.?$' }
                [pscustomobject]@{ Unit = $_; ExitCode = $process.ExitCode; Output = ($lines -join "`n") }
            }
            [pscustomobject]@{
                Runs     = @($runs)
                Units    = $units.Count
                AllUnits = $allUnits.Count
                Scope    = $scope
                Seconds  = $timer.Elapsed.TotalSeconds
            }
        }
    }

    # A preset's test result, recorded for -Resume if it passed on the tree the run started from.
    function Add-TestResult([string]$Preset, [bool]$Passed, [string]$Summary, [double]$Seconds, [string]$Log) {
        Add-Result "test $Preset" $Passed $Summary $Seconds $Log
        if (-not $Passed) {
            return
        }
        if ((Get-TestKey) -ne $testKey) {
            Add-Skip "resume $Preset" 'not recorded: the working tree changed during the run'
            return
        }
        $resumePassed[$Preset] = @{ When = (Get-Date).ToString('yyyy-MM-dd HH:mm'); Summary = $Summary }
        Save-ResumeState
    }

    # Tests: unit tests and smoke runs, which fail on any validation message.
    foreach ($preset in $presets) {
        $log = Join-Path $logDir "test-$preset.log"
        if (-not $builtPresets.Contains($preset)) {
            Add-Result "test $preset" $false 'skipped: build failed' 0 ''
            continue
        }
        if ($resumePassed.ContainsKey($preset)) {
            $kept = $resumePassed[$preset]
            Add-Skip "test $preset" "kept: passed $($kept.When), $($kept.Summary)"
            continue
        }
        $timer = [Diagnostics.Stopwatch]::StartNew()
        $ctestArgs = @('--preset', $preset)
        $presetExcluded = $excludedLabels
        if (-not $AllPresets -and $preset -eq $gpuPreset) {
            # Only the GPU tests; ctest adds the asset cooks their fixtures need.
            $ctestArgs += @('-L', 'gpu')
        }
        elseif (-not $AllPresets) {
            $presetExcluded += 'gpu'
            Add-Skip "gpu on $preset" "skipped: $gpuPreset runs them; -AllPresets runs them here too"
            if ($assetsPresent -and $preset -ne 'windows-msvc-debug') {
                $presetExcluded += 'assets'
                Add-Skip "assets on $preset" 'skipped: windows-msvc-debug runs them; -AllPresets runs them here too'
            }
        }
        if ($AllPresets) {
            # Three runs: everything but the GPU tests at the preset's parallelism, then the GPU tests (and the asset
            # cooks their fixtures need) $allPresetsGpuJobs at a time, then the whole-scene ones. In debug, clang
            # release and ASan builds they run several times slower, and eight at a time on one GPU tripped their hang
            # guards though each passed alone (fewer at once rather than longer guards).
            $output = ctest @ctestArgs -LE (($presetExcluded + 'gpu') -join '|') 2>&1 | Out-String
            $passed = $LASTEXITCODE -eq 0
            $gpuOutput = ctest @ctestArgs -L gpu -LE ($presetExcluded -join '|') -E $allPresetsSceneGpuTests `
                --parallel $allPresetsGpuJobs 2>&1 | Out-String
            $passed = $passed -and $LASTEXITCODE -eq 0
            $sceneOutput = ctest @ctestArgs -L gpu -LE ($presetExcluded -join '|') -R $allPresetsSceneGpuTests `
                --parallel $allPresetsGpuJobs 2>&1 | Out-String
            $passed = $passed -and $LASTEXITCODE -eq 0
            Set-Content -Path $log -Value ($output + "`n== GPU tests, $allPresetsGpuJobs at a time`n" + $gpuOutput +
                "`n== Whole-scene GPU tests`n" + $sceneOutput)
            $pattern = '\d+% tests passed, \d+ tests failed out of \d+'
            $summary = "other: $([regex]::Match($output, $pattern).Value); gpu: " +
                "$([regex]::Match($gpuOutput, $pattern).Value); scenes: $([regex]::Match($sceneOutput, $pattern).Value)"
            Add-TestResult $preset $passed $summary $timer.Elapsed.TotalSeconds $log
            continue
        }
        if ($presetExcluded.Count -gt 0) {
            $ctestArgs += @('-LE', ($presetExcluded -join '|'))
        }
        $output = ctest @ctestArgs 2>&1 | Out-String
        $passed = $LASTEXITCODE -eq 0
        Set-Content -Path $log -Value $output
        $summary = [regex]::Match($output, '\d+% tests passed, \d+ tests failed out of \d+').Value
        Add-TestResult $preset $passed $summary $timer.Elapsed.TotalSeconds $log
    }

    # Formatting.
    $log = Join-Path $logDir 'clang-format.log'
    $timer = [Diagnostics.Stopwatch]::StartNew()
    $output = clang-format --dry-run --Werror @sources 2>&1 | Out-String
    $formatted = $LASTEXITCODE -eq 0
    Set-Content -Path $log -Value $output
    $unformatted = @([regex]::Matches($output, '(?m)^(.+?):\d+:\d+: error:') | ForEach-Object { $_.Groups[1].Value } |
            Sort-Object -Unique)
    $detail = if ($formatted) { "$($sources.Count) files" } else { "$($unformatted.Count) files need clang-format -i" }
    Add-Result 'clang-format' $formatted $detail $timer.Elapsed.TotalSeconds $log

    # The static analysis started above. Its time overlaps the tests'; the table shows its own.
    $log = Join-Path $logDir 'clang-tidy.log'
    if (-not $tidyJob) {
        Add-Result 'clang-tidy' $false 'skipped: no clang-cl compile database' 0 ''
    }
    else {
        # Git's line-ending notices reach a job's error stream too, so only a failed job or a missing result fails.
        $null = Wait-Job -Job $tidyJob
        $jobFailed = $tidyJob.State -ne 'Completed'
        $tidyResult = Receive-Job -Job $tidyJob -ErrorAction SilentlyContinue -ErrorVariable jobErrors |
            Where-Object { $_.PSObject.Properties['Runs'] } | Select-Object -Last 1
        Remove-Job -Job $tidyJob
        $jobError = ($jobErrors | ForEach-Object { "$_" }) -join '; '
        if ($jobFailed -or -not $tidyResult) {
            Set-Content -Path $log -Value $jobError
            Add-Result 'clang-tidy' $false "the clang-tidy job failed: $jobError" 0 $log
        }
        else {
            $runs = $tidyResult.Runs
            $output = ($runs | ForEach-Object { "== $($_.Unit)`n$($_.Output)" }) -join "`n"
            Set-Content -Path $log -Value $output
            # A finding in a header is reported once per unit that includes it, so count distinct lines.
            $findings = @($runs.Output -split "`n" | Where-Object { $_ -match ': (warning|error): .+\[[\w.,-]+\]' } |
                    ForEach-Object { $_.Trim() } | Sort-Object -Unique)
            $clean = ($findings.Count -eq 0) -and -not ($runs | Where-Object { $_.ExitCode -ne 0 })
            Add-Result 'clang-tidy' $clean `
                "$($tidyResult.Units) of $($tidyResult.AllUnits) units ($($tidyResult.Scope)), $($findings.Count) findings, alongside the tests" `
                $tidyResult.Seconds $log
        }
    }
}
finally {
    Pop-Location
}

$results | Format-Table Step, Result, Seconds, Detail -AutoSize | Out-String | Write-Host
$failed = @($results | Where-Object Result -eq 'FAIL')
if ($failed.Count -gt 0) {
    foreach ($failure in $failed) {
        if ($failure.Log) {
            Write-Host "--- $($failure.Step): $($failure.Log)"
            Get-Content $failure.Log | Select-String -Pattern 'error|warning|Failed|FAILED' | Select-Object -First 20 |
                ForEach-Object { Write-Host $_.Line }
        }
    }
    Write-Host "fast tier: FAIL ($($failed.Count) of $($results.Count) steps, $([math]::Round($totalTimer.Elapsed.TotalMinutes, 1)) minutes)"
    exit 1
}
Write-Host "fast tier: PASS ($($results.Count) steps, $([math]::Round($totalTimer.Elapsed.TotalMinutes, 1)) minutes)"
