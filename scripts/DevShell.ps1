# Shared by the scripts in this folder. Dot-source it, then call Enter-VcptDevShell:
#     . (Join-Path $PSScriptRoot 'DevShell.ps1')
#     Enter-VcptDevShell

# Puts the newest Visual Studio's x64 developer environment on PATH (unless cl.exe already is), adds VS's bundled LLVM
# tools (clang-cl, lld-link, clang-tidy, clang-format), and unsets VCPKG_ROOT.
function Enter-VcptDevShell {
    $vsInstaller = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer"
    $vswhere = Join-Path $vsInstaller 'vswhere.exe'
    # VS's own dev-shell scripts call vswhere by name.
    if (-not ($env:PATH -split ';' -contains $vsInstaller)) {
        $env:PATH = "$env:PATH;$vsInstaller"
    }

    $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vs) {
        throw 'No Visual Studio installation with the C++ x64 build tools was found.'
    }

    if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
        Import-Module (Join-Path $vs 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll')
        Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
    }

    $llvm = Join-Path $vs 'VC\Tools\Llvm\x64\bin'
    if ((Test-Path $llvm) -and -not ($env:PATH -split ';' -contains $llvm)) {
        $env:PATH = "$llvm;$env:PATH"
    }

    # The dev shell points VCPKG_ROOT at VS's bundled vcpkg. This repo pins its own copy in external/vcpkg.
    Remove-Item Env:VCPKG_ROOT -ErrorAction SilentlyContinue
}
