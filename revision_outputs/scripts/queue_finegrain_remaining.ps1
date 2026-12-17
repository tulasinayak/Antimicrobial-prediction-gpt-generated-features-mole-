# The fine-grained search for the six rows that are not yet done. READY, NOT RUN.
#
# MolE is finished (no benefit) and MolE + GPT-5.2 and MolE + GPT-5.1 are running. This is
# the rest, kept on the stack deliberately: it is about 30 hours of fitting, and it is only
# worth spending if one of the first two rows actually moves. If neither does, the answer to
# Sebastian is already complete and these runs would only confirm it more expensively.
#
# To run it:
#     & "D:\Hiwi\GPT+Mole\GPT+Mole\revision_outputs\scripts\queue_finegrain_remaining.ps1"
# Start it from the PowerShell tool or an interactive shell, not with `powershell -File`:
# this machine's execution policy refuses -File but allows the call operator.
#
# Each row runs eta 0.05 then eta 0.15 across the same five scaffold splits as the main
# table, at 1000 trees and depth 100, so each is paired split by split against the existing
# eta 0.1 run in results/repeated_splits_<row>. Rows are finished one at a time so that every
# completed row is immediately reportable.
#
# Cheapest rows first, which is also most-promising first among the cheap ones: on MolE's
# single split, eta 0.05 beat 0.1 by +0.0049 for RDKit alone, and RDKit alone is both much
# the smallest feature set here and the row that does worst at eta 0.1, so it has by far the
# most headroom per minute spent. It is also nearly free, so there is no reason to skip it.
#
# Cost at about 0.040 min per feature, measured from the runs that have already happened,
# 10 fits a row. Block sizes are the loaded widths: MolE 1000, RDKit descriptors 98.
#   rdkit_only               98 features    ~4 min a fit   -> ~0.7 h
#   mole_plus_gpt-4o-mini  1038 features   ~42 min a fit   -> ~6.9 h
#   mole_plus_rdkit        1098 features   ~44 min a fit   -> ~7.3 h
#   mole_plus_gpt-4.1-mini 1123 features   ~45 min a fit   -> ~7.5 h
#   mole_plus_gpt-4.1      1196 features   ~48 min a fit   -> ~8.0 h
#   mole_plus_gpt-4o       1266 features   ~51 min a fit   -> ~8.4 h
# about 39 hours for all six. Comment out the rows you do not want before starting, or run
# the first two or three and stop; a row whose splits.csv already exists is skipped, so the
# script can be stopped and restarted without repeating work. One job at a time with all 8
# threads: two at once oversubscribed the cores and made both 2 to 3 times slower.
#
# The depth half of Sebastian's suggestion is not repeated here. For MolE, depth 80, 100 and
# 120 gave bit-identical models because the deepest tree only reaches 55 levels, and the
# GPT-5.2 and GPT-5.1 runs test whether extra features change that. If they do not, with 509
# extra features and 1549 in total, no row in this file will either.

$ErrorActionPreference = "Continue"
Set-Location "D:\Hiwi\GPT+Mole\GPT+Mole"

$rows = @(
    "rdkit_only",
    "mole_plus_gpt-4o-mini",
    "mole_plus_rdkit",
    "mole_plus_gpt-4.1-mini",
    "mole_plus_gpt-4.1",
    "mole_plus_gpt-4o"
)

$sig = @'
[DllImport("kernel32.dll", SetLastError=true)]
public static extern uint SetThreadExecutionState(uint esFlags);
'@
$pw = Add-Type -MemberDefinition $sig -Name PowerUtil10 -Namespace Win32 -PassThru
$null = $pw::SetThreadExecutionState(2147483649)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
Write-Output ("[{0}] idle sleep suppressed for this process" -f (Get-Date -Format "HH:mm"))

try {
    foreach ($row in $rows) {
        foreach ($eta in 0.05, 0.15) {
            $out = "results/finegrain_" + $row + "_eta" + $eta
            if (Test-Path (Join-Path $out "splits.csv")) {
                Write-Output ("[{0}] ==== {1}, eta {2}: already done, skipping" -f (Get-Date -Format "HH:mm"), $row, $eta)
                continue
            }
            Write-Output ("[{0}] ==== {1}, eta {2}, five scaffold splits" -f (Get-Date -Format "HH:mm"), $row, $eta)
            python -I scripts/run_repeated_splits.py --row $row `
                --n_estimators 1000 --max_depth 100 --eta $eta --subsample 1.0 `
                --tree_method exact --device cpu `
                --output_dir $out
            python -I revision_outputs/scripts/make_finegrain_table.py | Out-Null
            Write-Output ("[{0}] ==== {1}, eta {2}: done, report refreshed" -f (Get-Date -Format "HH:mm"), $row, $eta)
        }
    }

    Write-Output ("[{0}] building the report" -f (Get-Date -Format "HH:mm"))
    python -I revision_outputs/scripts/make_finegrain_table.py
    Write-Output ("[{0}] QUEUE DONE" -f (Get-Date -Format "HH:mm"))
}
finally {
    $null = $pw::SetThreadExecutionState(2147483648)
    Write-Output "sleep hold released"
}
