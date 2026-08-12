param(
    [string]$PythonBin = "python",
    [string]$RunGroup = (Get-Date -Format "yyyyMMdd_HHmmss"),
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArguments
)

$ErrorActionPreference = "Stop"

foreach ($experiment in @("a1", "a2", "a3")) {
    & $PythonBin -m src.train `
        --experiment $experiment `
        --run-name "${experiment}_regularized_15f_${RunGroup}" `
        --resume none `
        @ExtraArguments

    if ($LASTEXITCODE -ne 0) {
        throw "Experiment $experiment failed with exit code $LASTEXITCODE."
    }
}
