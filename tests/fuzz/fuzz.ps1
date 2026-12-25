# Builds one of the asset readers' libFuzzer targets with MSVC's AddressSanitizer and runs it for a while (decision
# 0179; never in the fast tier). The targets compile their few sources themselves, so no ASan configure of the whole
# project (the windows-msvc-asan preset rebuilds every vcpkg port) is needed; libktx comes from -Preset's vcpkg tree,
# uninstrumented. Seeds are the build's cooked scenes and their textures; crashes land in out/fuzz/<target>/crashes,
# each to become a unit test and a checked error.
#
#     ./tests/fuzz/fuzz.ps1 -Target package -Seconds 600
#     ./tests/fuzz/fuzz.ps1 -Target ktx2 -Seconds 600
param(
    [Parameter(Mandatory)][ValidateSet('package', 'ktx2')][string]$Target,
    [int]$Seconds = 300,
    [string]$Preset = 'windows-msvc-release'
)
$ErrorActionPreference = 'Stop'
$root = Resolve-Path (Join-Path $PSScriptRoot '../..')
. (Join-Path $root 'scripts/DevShell.ps1')
Enter-VcptDevShell

$build = Join-Path $root "out/build/$Preset"
$vcpkg = Join-Path $build 'vcpkg_installed/x64-windows-vcpt'
$cooked = Join-Path $build 'assets'
if (-not (Test-Path $cooked)) { throw "No cooked scenes in ${cooked}: build $Preset first." }
$work = Join-Path $root "out/fuzz/$Target"
$corpus = Join-Path $work 'corpus'
$crashes = Join-Path $work 'crashes'
New-Item -ItemType Directory -Force $corpus, $crashes | Out-Null

$sources = @{
    package = @('tests/fuzz/PackageFuzzer.cpp', 'src/scene/Package.cpp', 'src/core/Files.cpp')
    ktx2    = @('tests/fuzz/Ktx2Fuzzer.cpp', 'src/scene/Ktx2.cpp', 'src/rhi/Formats.cpp')
}[$Target] | ForEach-Object { Join-Path $root $_ }
[string[]]$libraries = @{ package = @('xxhash.lib'); ktx2 = @('ktx.lib', 'zstd.lib') }[$Target] |
    ForEach-Object { Join-Path $vcpkg "lib\$_" }

# Seeds: a few small packages with every section kind, or the KTX2 files inside the textured ones. Inputs kept from an
# older package format are refused at its header and test nothing, so a new format starts the corpus over.
$format = [BitConverter]::ToUInt32([IO.File]::ReadAllBytes((Join-Path $cooked 'cornell_box.vcscene')), 4)
$stamp = Join-Path $work 'format.txt'
if (-not (Test-Path $stamp) -or (Get-Content $stamp) -ne "$format") {
    Get-ChildItem $corpus | Remove-Item
    Set-Content $stamp $format
}
if (-not (Get-ChildItem $corpus)) {
    $scenes = 'cornell_box', 'textured_quad', 'instancing', 'skinned_bar', 'glass_room', 'textured_emitter', 'brushed_metal'
    foreach ($scene in $scenes) {
        $file = Join-Path $cooked "$scene.vcscene"
        if (-not (Test-Path $file)) { continue }
        if ($Target -eq 'package') {
            Copy-Item $file (Join-Path $corpus "$scene.vcscene")
        } else {
            python (Join-Path $PSScriptRoot 'extract_ktx2.py') $file (Join-Path $corpus $scene)
            Get-ChildItem (Join-Path $corpus $scene) | ForEach-Object { Move-Item $_.FullName (Join-Path $corpus "$scene-$($_.Name)") }
            Remove-Item (Join-Path $corpus $scene)
        }
    }
}

$exe = Join-Path $work "$Target-fuzzer.exe"
Push-Location $work
try {
    & cl.exe /nologo /std:c++latest /EHsc /O2 /MD /Zi /W4 /utf-8 /permissive- /Zc:__cplusplus /Zc:preprocessor `
        /fsanitize=address /fsanitize=fuzzer /DNOMINMAX /DWIN32_LEAN_AND_MEAN /DVK_NO_PROTOTYPES `
        "/I$root/src" "/I$root/shaders" "/external:I$vcpkg/include" /external:W0 @sources @libraries "/Fe$exe" | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "the $Target fuzzer didn't build" }
    $env:PATH = "$(Join-Path $vcpkg 'bin');$env:PATH" # libktx and what it loads
    & $exe $corpus "-max_total_time=$Seconds" "-artifact_prefix=$crashes\" -rss_limit_mb=4096 -timeout=10 -max_len=1048576 `
        -print_final_stats=1
    $exitCode = $LASTEXITCODE
} finally {
    Pop-Location
}
$found = @(Get-ChildItem $crashes)
Write-Host ("{0}: exit {1}, {2} crash input(s) in {3}" -f $Target, $exitCode, $found.Count, $crashes)
exit $(if ($found.Count -gt 0) { 1 } else { $exitCode })
