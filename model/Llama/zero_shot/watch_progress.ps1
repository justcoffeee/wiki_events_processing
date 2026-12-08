# Read-only live view of the current full-data Llama run.
$runPath = Join-Path $PSScriptRoot 'runs\all_data_20261026_01'
$progressPath = Join-Path $runPath 'progress.json'
$completionPath = Join-Path $runPath 'completion.json'
$seenUpdate = ''
while ($true) {
    try {
        $state = Get-Content -LiteralPath $progressPath -Raw -ErrorAction Stop | ConvertFrom-Json
        if ($state.updated_utc -ne $seenUpdate) {
            $seenUpdate = $state.updated_utc
            $percentage = [Math]::Round(100 * [double]$state.fraction, 2)
            $remaining = if ($null -eq $state.eta_seconds) { 'unknown' } else { ([TimeSpan]::FromSeconds([double]$state.eta_seconds)).ToString('d\.hh\:mm\:ss') }
            $values = @($state.updated_utc, $state.processed, $state.total_pairs, $percentage,
                        $state.pairs_per_second, $remaining, $state.uncertain, $state.invalid,
                        $state.errors, $state.status)
            '{0} | {1:N0}/{2:N0} ({3:N2}%) | {4:N1} pairs/s | ETA {5} | uncertain {6} | invalid {7} | errors {8} | {9}' -f $values
        }
        if ((Test-Path -LiteralPath $completionPath) -or $state.status -eq 'failed_or_interrupted' -or
            $state.status -eq 'paused_by_user' -or $state.status -eq 'paused_invalid_format_rate') { break }
    } catch {
        Write-Output ('Waiting for readable progress.json: ' + $_.Exception.Message)
    }
    Start-Sleep -Seconds 5
}
