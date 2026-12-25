#Requires -Version 7.0
<#
.SYNOPSIS
    Checks that ctest's GPU entries cover every GPU test case exactly once (decision 0093).

.DESCRIPTION
    Lists the test cases each ctest entry of vcpt_gpu_tests selects with its doctest filters, and reports any test case
    no entry runs and any that two entries run. Test cases marked doctest::skip() (measurements, the ghosting suite,
    the Mitsuba cross-validation) aren't expected in any entry, except those an entry runs with --no-skip. Run it after
    adding a GPU test file or splitting an entry. Exits nonzero on a gap or an overlap.

.EXAMPLE
    ./scripts/gpu-test-partition.ps1
    ./scripts/gpu-test-partition.ps1 -Preset windows-msvc-debug
#>
param(
    [string]$Preset = 'windows-msvc-release'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
. (Join-Path $PSScriptRoot 'DevShell.ps1')
Enter-VcptDevShell

Push-Location $root
try {
    cmake --preset $Preset *> $null
    $tests = (ctest --preset $Preset --show-only=json-v1 | ConvertFrom-Json).tests
    $exe = (Resolve-Path "out/build/$Preset/tests/vcpt_gpu_tests.exe").Path
    $list = {
        param([string[]]$filters)
        & $exe --list-test-cases --no-intro @filters | Where-Object { $_ -and $_ -notmatch '^\[doctest\]|^=+$' }
    }
    $all = @(& $list @())
    $owners = @{}
    foreach ($test in $tests) {
        if (-not $test.command -or -not $test.command[0].EndsWith('vcpt_gpu_tests.exe')) { continue }
        $filters = @($test.command | Select-Object -Skip 1 | Where-Object { $_ -notmatch '^--(reporters|no-intro)' })
        $cases = @(& $list $filters)
        '{0,-36} {1,3} cases' -f $test.name, $cases.Count
        foreach ($case in $cases) {
            $owners[$case] = @($owners[$case] | Where-Object { $_ }) + $test.name
        }
    }
    $missing = @($all | Where-Object { -not $owners.ContainsKey($_) })
    $twice = @($owners.GetEnumerator() | Where-Object { $_.Value.Count -gt 1 })
    $missing | ForEach-Object { "not run by any entry: $_" }
    $twice | ForEach-Object { "run by $($_.Value -join ' and '): $($_.Key)" }
    "$($all.Count) test cases, $($missing.Count) not run, $($twice.Count) run twice"
    if ($missing.Count -gt 0 -or $twice.Count -gt 0) { exit 1 }
}
finally {
    Pop-Location
}
