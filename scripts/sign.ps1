<#
.SYNOPSIS
  Authenticode-signs one file for an OpenMinutes release build.

.DESCRIPTION
  Called by `tauri build` (bundle.windows.signCommand) once per binary it
  signs - the app executable, the NSIS uninstaller and the installer - and by
  scripts/prepare-runtimes.ps1 for each bundled runtime executable and DLL.

  Nothing secret lives in the repository. The signing identity comes from the
  environment, in this order:

    OPENMINUTES_SIGN_CERT_THUMBPRINT     SHA-1 thumbprint of a code-signing
                                     certificate in CurrentUser\My or
                                     LocalMachine\My (OV/EV certificate, or a
                                     hardware token that exposes one there).

    OPENMINUTES_SIGN_DLIB +              Azure Trusted Signing: path to
    OPENMINUTES_SIGN_DLIB_METADATA       Azure.CodeSigning.Dlib.dll and to its
                                     metadata.json (endpoint, account, profile).

  Optional:
    OPENMINUTES_SIGN_TIMESTAMP_URL       RFC 3161 timestamp server. Defaults to
                                     DigiCert, or Microsoft's for Trusted
                                     Signing. Timestamping keeps a signature
                                     valid after the certificate expires.
    OPENMINUTES_SIGNTOOL                 Full path to signtool.exe. Otherwise the
                                     newest x64 signtool in the Windows SDK.
    OPENMINUTES_REQUIRE_SIGNING=1        Fail instead of warning when no identity
                                     is configured. `npm run release` sets it,
                                     so a release can never ship unsigned.
    OPENMINUTES_SIGN_FAILURE_LOG         A file every failure is appended to.
                                     `npm run release` sets it and checks it
                                     after the build, because makensis runs
                                     this script for the uninstaller
                                     (!uninstfinalize) without checking its
                                     exit code: a failure there would
                                     otherwise ship an unsigned uninstaller
                                     inside a "successful" release build.

  CI release builds (.github/workflows/release.yml) do not use this script for
  OpenMinutes's own binaries; they sign through SignPath, via
  scripts/ci-sign-hook.ps1. See docs/release.md.

  A file that already carries a valid signature is left as it is: an upstream
  binary its publisher signed keeps that publisher's signature and
  reputation. (None of the runtime files OpenMinutes bundles today is
  upstream-signed - not even onnxruntime.dll, which sherpa-onnx builds itself -
  so all of them take OpenMinutes's signature.)
#>
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$Path
)

# Started as Windows PowerShell 5.1 from a PowerShell 7 parent (GitHub
# Actions' pwsh steps, or `npm run tauri build` typed in a pwsh terminal), this
# process inherits pwsh's PSModulePath and picks up 7.x builds of the core
# modules it cannot load, so cmdlets such as Get-FileHash vanish. Use Windows
# PowerShell's own module path instead.
if ($PSVersionTable.PSEdition -eq 'Desktop') {
    $env:PSModulePath = [Environment]::ExpandEnvironmentVariables(
        [Environment]::GetEnvironmentVariable('PSModulePath', 'Machine'))
}

$ErrorActionPreference = 'Stop'

# Every failure below - a throw, or Write-Error under 'Stop' - lands here: it
# is recorded for `npm run release` and the script exits non-zero.
trap {
    if ($env:OPENMINUTES_SIGN_FAILURE_LOG) {
        try {
            Add-Content -LiteralPath $env:OPENMINUTES_SIGN_FAILURE_LOG -Value "${Path}: $($_.Exception.Message)" -Encoding utf8
        } catch {
            Write-Host "sign.ps1: could not record the failure in $($env:OPENMINUTES_SIGN_FAILURE_LOG): $($_.Exception.Message)"
        }
    }
    Write-Host "sign.ps1: FAILED: $($_.Exception.Message)"
    exit 1
}

if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
    throw "sign.ps1: no such file: $Path"
}
$file = (Resolve-Path -LiteralPath $Path).Path
$name = Split-Path -Leaf $file

$existing = Get-AuthenticodeSignature -LiteralPath $file
if ($existing.Status -eq 'Valid') {
    Write-Host "sign.ps1: $name already has a valid signature ($($existing.SignerCertificate.Subject)); keeping it."
    exit 0
}

$thumbprint = $env:OPENMINUTES_SIGN_CERT_THUMBPRINT
$dlib = $env:OPENMINUTES_SIGN_DLIB
$dlibMetadata = $env:OPENMINUTES_SIGN_DLIB_METADATA
$require = $env:OPENMINUTES_REQUIRE_SIGNING -eq '1'

if (-not $thumbprint -and -not ($dlib -and $dlibMetadata)) {
    $message = "sign.ps1: no signing identity configured; $name is NOT signed. " +
        "Set OPENMINUTES_SIGN_CERT_THUMBPRINT, or OPENMINUTES_SIGN_DLIB and OPENMINUTES_SIGN_DLIB_METADATA (see docs/release.md)."
    if ($require) {
        Write-Error $message
        exit 1
    }
    Write-Warning $message
    exit 0
}

function Find-SignTool {
    if ($env:OPENMINUTES_SIGNTOOL) {
        if (Test-Path -LiteralPath $env:OPENMINUTES_SIGNTOOL) { return $env:OPENMINUTES_SIGNTOOL }
        throw "sign.ps1: OPENMINUTES_SIGNTOOL points at a missing file: $($env:OPENMINUTES_SIGNTOOL)"
    }
    $kits = Join-Path ${env:ProgramFiles(x86)} 'Windows Kits\10\bin'
    if (Test-Path $kits) {
        $found = Get-ChildItem -Path $kits -Filter signtool.exe -Recurse -ErrorAction SilentlyContinue |
            Where-Object { $_.Directory.Name -eq 'x64' } |
            Sort-Object { $_.Directory.Parent.Name } -Descending |
            Select-Object -First 1
        if ($found) { return $found.FullName }
    }
    $onPath = Get-Command signtool.exe -ErrorAction SilentlyContinue
    if ($onPath) { return $onPath.Source }
    throw 'sign.ps1: signtool.exe not found. Install the Windows SDK signing tools or set OPENMINUTES_SIGNTOOL.'
}

$signtool = Find-SignTool
$arguments = @('sign', '/fd', 'SHA256', '/td', 'SHA256', '/d', 'OpenMinutes')

if ($thumbprint) {
    $timestamp = if ($env:OPENMINUTES_SIGN_TIMESTAMP_URL) { $env:OPENMINUTES_SIGN_TIMESTAMP_URL } else { 'http://timestamp.digicert.com' }
    $arguments += @('/sha1', $thumbprint, '/tr', $timestamp)
} else {
    $timestamp = if ($env:OPENMINUTES_SIGN_TIMESTAMP_URL) { $env:OPENMINUTES_SIGN_TIMESTAMP_URL } else { 'http://timestamp.acs.microsoft.com' }
    $arguments += @('/dlib', $dlib, '/dmdf', $dlibMetadata, '/tr', $timestamp)
}
$arguments += $file

# Timestamp servers are occasionally unavailable; retry before failing.
$attempt = 0
while ($true) {
    $attempt++
    & $signtool @arguments
    if ($LASTEXITCODE -eq 0) { break }
    if ($attempt -ge 3) { throw "sign.ps1: signtool failed to sign $name (exit $LASTEXITCODE)." }
    Start-Sleep -Seconds (5 * $attempt)
}

$result = Get-AuthenticodeSignature -LiteralPath $file
if ($result.Status -eq 'NotSigned') {
    throw "sign.ps1: signtool reported success but $name carries no signature."
}
if ($result.Status -ne 'Valid') {
    # A signature from a certificate this machine does not trust (a test
    # certificate) is present but not Valid. A release must chain to a
    # trusted root, so fail there; a test build only warns.
    $message = "sign.ps1: $name is signed, but the signature is $($result.Status): $($result.StatusMessage)"
    if ($require) { Write-Error $message; exit 1 }
    Write-Warning $message
}
Write-Host "sign.ps1: signed $name ($($result.SignerCertificate.Subject))."
