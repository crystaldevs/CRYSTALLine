# Dot-sourced by the install-scripts workflow's PowerShell steps.
#
# Fail TITLE [LOG]: stop the step with an error annotation saying TITLE, and
# the last lines of LOG. Annotations can be read without signing in to GitHub;
# the step's log cannot.

# Whether a program failed is read from its exit code: under GitHub's 'Stop',
# Windows PowerShell 5.1 makes any line a program writes to stderr fatal.
$ErrorActionPreference = 'Continue'

function Fail([string]$title, [string]$log) {
    $message = $title
    if ($log -and (Test-Path $log)) {
        $message += ":`n" + ((Get-Content $log -Tail 15) -join "`n")
    }
    # An annotation is one line: % and line breaks are written as escapes.
    $message = $message.Replace('%', '%25').Replace("`r", '').Replace("`n", '%0A')
    Write-Output "::error title=Windows::$message"
    exit 1
}
