#Requires -Version 7.0
<#
.SYNOPSIS
    Downloads the test assets that can't be committed (decision 0008) into the git-ignored assets/external/.

.DESCRIPTION
    Fetches Sponza (the test interior) and Fox (the skinned character) from KhronosGroup/glTF-Sample-Assets at a pinned
    commit. Each file is checked against the git blob hash GitHub lists for it, so a truncated or altered download is
    caught. Files already present with the right hash are skipped. Licenses and attribution: assets/README.md.

.EXAMPLE
    ./scripts/fetch-assets.ps1
    ./scripts/fetch-assets.ps1 -Force    # download everything again
#>
param(
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent

# glTF-Sample-Assets main on 2026-09-28. Moving the pin is a deliberate change: the image tests' baselines depend on
# these exact files.
$repository = 'KhronosGroup/glTF-Sample-Assets'
$commit = 'f36bfdabd1031c3cf6689a50570b8cdf3678b49c'
$models = @('Sponza', 'Fox')

# Git's blob hash: SHA-1 over "blob <size>\0" followed by the content.
function Get-GitBlobHash([string]$Path) {
    $bytes = [System.IO.File]::ReadAllBytes($Path)
    $header = [System.Text.Encoding]::ASCII.GetBytes("blob $($bytes.Length)`0")
    $sha1 = [System.Security.Cryptography.SHA1]::Create()
    try {
        $sha1.TransformBlock($header, 0, $header.Length, $null, 0) | Out-Null
        $sha1.TransformFinalBlock($bytes, 0, $bytes.Length) | Out-Null
        return [System.BitConverter]::ToString($sha1.Hash).Replace('-', '').ToLowerInvariant()
    }
    finally {
        $sha1.Dispose()
    }
}

foreach ($model in $models) {
    $destination = Join-Path $root "assets/external/khronos/$model"
    New-Item -ItemType Directory -Force $destination | Out-Null
    $listing = Invoke-RestMethod "https://api.github.com/repos/$repository/contents/Models/$model/glTF?ref=$commit"
    $downloaded = 0
    foreach ($file in $listing | Where-Object type -EQ 'file') {
        $target = Join-Path $destination $file.name
        if (-not $Force -and (Test-Path $target) -and (Get-GitBlobHash $target) -eq $file.sha) {
            continue
        }
        $url = "https://raw.githubusercontent.com/$repository/$commit/Models/$model/glTF/$($file.name)"
        Invoke-WebRequest -Uri $url -OutFile $target
        $hash = Get-GitBlobHash $target
        if ($hash -ne $file.sha) {
            Remove-Item $target
            throw "$model/$($file.name): downloaded content doesn't match the pinned commit (blob $hash, expected $($file.sha))"
        }
        $downloaded++
    }
    Write-Host "$model`: $downloaded downloaded, $(@($listing).Count - $downloaded) already present -> $destination"
}
