param(
    [ValidateSet('Prepare','Health','Run')][string]$Mode = 'Prepare',
    [switch]$RefreshCookie,
    [switch]$SaveCredentialsOnly,
    [switch]$ContinueInvalid,
    [ValidateRange(0.01,2.00)][double]$RemainingBudget = 0.75
)
$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$pa2Root = Join-Path (Split-Path $projectRoot -Parent) 'pa2'
$projectPython = Join-Path $env:USERPROFILE 'AppData\Local\Programs\Python\Python311\python.exe'
$oldPath = $env:PYTHONPATH
$oldKey = $env:TAMU_API_KEY
$oldCookie = $env:CF_COOKIE
function Read-ProtectedValue([string]$path) {
    if (-not (Test-Path -LiteralPath $path)) { throw 'Saved credential missing. Restore the PA2 setup locally.' }
    $value = Import-Clixml -LiteralPath $path
    if ($value -isnot [System.Security.SecureString]) { throw 'Expected an encrypted SecureString.' }
    $pointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($value)
    try { return [Runtime.InteropServices.Marshal]::PtrToStringBSTR($pointer) }
    finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($pointer); $value.Dispose() }
}
try {
    $env:PYTHONPATH = Join-Path $pa2Root '.packages'
    & $projectPython (Join-Path $projectRoot 'check_dependencies.py')
    if ($LASTEXITCODE -ne 0) { throw 'Required PA2/Python dependencies are unavailable.' }
    $credentialRoot = Join-Path $pa2Root '.local\credentials'
    $cookiePath = Join-Path $credentialRoot 'cf-cookie.clixml'
    if ($RefreshCookie) {
        $freshCookie = Read-Host 'Paste your fresh CF_Authorization cookie here (hidden, never in chat)' -AsSecureString
        if ($freshCookie.Length -eq 0) { $freshCookie.Dispose(); throw 'Empty cookie.' }
        $freshCookie | Export-Clixml -LiteralPath $cookiePath
        $freshCookie.Dispose()
        Write-Host 'Cookie saved encrypted for your Windows account.'
    }
    if ($SaveCredentialsOnly) { return }
    if ($Mode -ne 'Prepare') {
        $env:TAMU_API_KEY = Read-ProtectedValue (Join-Path $credentialRoot 'api-key.clixml')
        $env:CF_COOKIE = Read-ProtectedValue $cookiePath
    }
    $clientArgs = @((Join-Path $projectRoot 'collection_client.py'), '--mode', $Mode.ToLowerInvariant(), '--allowance', $RemainingBudget)
    if ($ContinueInvalid) { $clientArgs += '--continue-invalid' }
    & $projectPython @clientArgs
    if ($LASTEXITCODE -ne 0) { throw 'Client stopped. See the sanitized health/status files; no credentials were printed.' }
}
finally {
    $env:PYTHONPATH=$oldPath; $env:TAMU_API_KEY=$oldKey; $env:CF_COOKIE=$oldCookie
    $oldPath=$null; $oldKey=$null; $oldCookie=$null
}
