<#
.SYNOPSIS
    Configures, builds and tests one CMake preset inside a Visual Studio x64 developer environment.

.DESCRIPTION
    Works from any PowerShell: it enters the VS developer shell itself if cl.exe is not already on PATH,
    and puts VS's bundled LLVM (clang-cl, lld-link, clang-tidy, clang-format) on PATH for the Clang presets.
    For the full fast tier (both compilers, tests, clang-format, clang-tidy), use check.ps1.

.EXAMPLE
    ./scripts/build.ps1
    ./scripts/build.ps1 -Preset windows-clang-debug
    ./scripts/build.ps1 -Preset windows-msvc-release -NoTest
    ./scripts/build.ps1 -ConfigureOnly
#>
param(
    [string]$Preset = 'windows-msvc-debug',
    [switch]$NoTest,
    [switch]$ConfigureOnly
)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent

if (-not (Test-Path (Join-Path $root 'external/vcpkg/.vcpkg-root'))) {
    throw 'external/vcpkg is missing. Run: git submodule update --init'
}

. (Join-Path $PSScriptRoot 'DevShell.ps1')
Enter-VcptDevShell

Push-Location $root
try {
    cmake --preset $Preset
    if ($LASTEXITCODE) { throw "Configure failed for preset '$Preset'." }
    if ($ConfigureOnly) { return }

    cmake --build --preset $Preset
    if ($LASTEXITCODE) { throw "Build failed for preset '$Preset'." }

    if (-not $NoTest) {
        ctest --preset $Preset
        if ($LASTEXITCODE) { throw "Tests failed for preset '$Preset'." }
    }
}
finally {
    Pop-Location
}
