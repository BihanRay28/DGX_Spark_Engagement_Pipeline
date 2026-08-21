param(
    [string]$PythonBin = "python",
    [string]$RunGroup = (Get-Date -Format "yyyyMMdd_HHmmss"),
    [ValidateSet("a1", "a2", "a3")]
    [string[]]$Experiments = @("a1", "a2", "a3"),
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArguments
)

$ErrorActionPreference = "Stop"

foreach ($experiment in $Experiments) {
    & $PythonBin -m src.train `
        --experiment $experiment `
        --run-name "${experiment}_regularized_10f_${RunGroup}" `
        --resume none `
        @ExtraArguments

    if ($LASTEXITCODE -ne 0) {
        throw "Experiment $experiment failed with exit code $LASTEXITCODE."
    }
}
