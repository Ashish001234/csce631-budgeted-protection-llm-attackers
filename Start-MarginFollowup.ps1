param(
    [ValidateSet('Prepare','Run','Lock','Analyze')][string]$Mode = 'Prepare',
    [switch]$ResetApiKey,
    [ValidateRange(0.01,10.00)][double]$RemainingBudget = 10.00
)
# Follow-up experiment (2026-11-21): margin-constrained SSE.
#   Prepare : freeze policies and requests (no API calls), then print readiness and projected cost.
#   Run     : collect responses. Safe to rerun; completed calls are never repeated.
#   Lock    : audit and freeze the completed collection.
#   Analyze : pre-specified analysis after Lock (no API calls).
# Run uses TAMU's API host for scripts (https://chat-api.tamu.ai/api) with the API key only,
# via margin_api_host.py. No browser cookie is needed. -ResetApiKey re-enters the saved key.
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
function Invoke-Python([string[]]$arguments) {
    & $projectPython @arguments
    if ($LASTEXITCODE -ne 0) { throw 'Python step failed. See followup_margin status files; no credentials were printed.' }
}
try {
    $env:PYTHONPATH = Join-Path $pa2Root '.packages'
    Invoke-Python @((Join-Path $projectRoot 'check_dependencies.py'))
    $credentialRoot = Join-Path $pa2Root '.local\credentials'
    $keyPath = Join-Path $credentialRoot 'api-key.clixml'
    if ($ResetApiKey) {
        $freshKey = Read-Host 'Paste your current chat.tamu.ai API key (hidden, never in chat)' -AsSecureString
        if ($freshKey.Length -eq 0) { $freshKey.Dispose(); throw 'Empty key.' }
        $freshKey | Export-Clixml -LiteralPath $keyPath
        $freshKey.Dispose()
        Write-Host 'API key saved encrypted for your Windows account.'
    }
    switch ($Mode) {
        'Prepare' {
            Invoke-Python @((Join-Path $projectRoot 'prepare_margin.py'))
            Invoke-Python @((Join-Path $projectRoot 'margin_client.py'), '--mode', 'prepare')
        }
        'Run' {
            $env:TAMU_API_KEY = Read-ProtectedValue $keyPath
            Invoke-Python @((Join-Path $projectRoot 'margin_api_host.py'), '--mode', 'run', '--allowance', $RemainingBudget)
        }
        'Lock' { Invoke-Python @((Join-Path $projectRoot 'margin_client.py'), '--mode', 'lock') }
        'Analyze' { Invoke-Python @((Join-Path $projectRoot 'analyze_margin.py')) }
    }
}
finally {
    $env:PYTHONPATH=$oldPath; $env:TAMU_API_KEY=$oldKey; $env:CF_COOKIE=$oldCookie
    $oldPath=$null; $oldKey=$null; $oldCookie=$null
}
