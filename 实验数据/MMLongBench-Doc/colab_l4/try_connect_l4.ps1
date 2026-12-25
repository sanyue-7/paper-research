# Single polite attempt to allocate a Colab L4 session ('pdf-sparse-l4').
# Kills colab-cli if it enters retry backoff after a 503 so we don't hammer Google's endpoint.
$ErrorActionPreference = "Stop"

# 1. Check if pdf-sparse-l4 is already active
$sess = colab sessions 2>&1 | Out-String
Write-Output $sess.Trim()
if ($sess -match "pdf-sparse-l4") {
    Write-Output "ALREADY_CONNECTED"
    exit 0
}

# 2. Run one attempt with a 42s cap (one GET + one POST ~32s max before first 503 retry)
$outFile = Join-Path $env:TEMP "colab_l4_probe_out.txt"
$errFile = Join-Path $env:TEMP "colab_l4_probe_err.txt"
Remove-Item $outFile, $errFile -Force -ErrorAction SilentlyContinue

$proc = Start-Process -FilePath "colab" `
    -ArgumentList "--logtostderr", "new", "-s", "pdf-sparse-l4", "--gpu", "L4" `
    -RedirectStandardOutput $outFile `
    -RedirectStandardError $errFile `
    -NoNewWindow -PassThru

$finished = $proc.WaitForExit(42000)
if (-not $finished) {
    try { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue } catch {}
    $errText = if (Test-Path $errFile) { Get-Content $errFile -Raw } else { "" }
    if ($errText -match "503 Service Unavailable") {
        Write-Output "L4_UNAVAILABLE_503"
        exit 2
    } else {
        Write-Output "L4_TIMEOUT"
        Write-Output ($errText.Substring([Math]::Max(0, $errText.Length - 600)))
        exit 3
    }
}

$outText = if (Test-Path $outFile) { Get-Content $outFile -Raw } else { "" }
$errText = if (Test-Path $errFile) { Get-Content $errFile -Raw } else { "" }
if ($proc.ExitCode -eq 0 -and ($outText -match "Session READY" -or $errText -match "Session READY")) {
    Write-Output "L4_CONNECTED"
    Write-Output $outText
    exit 0
} else {
    Write-Output "L4_FAILED_EXIT_$($proc.ExitCode)"
    Write-Output $outText
    Write-Output ($errText.Substring([Math]::Max(0, $errText.Length - 600)))
    exit 1
}
