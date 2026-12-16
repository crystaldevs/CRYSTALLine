# Install CRYSTALLine on Windows, in PowerShell:
#
#     irm https://crystaldevs.github.io/CRYSTALLine/install.ps1 | iex
#
# It finds a Python 3.11 or newer, makes a virtual environment of its own in
# %LOCALAPPDATA%\CRYSTALLine, installs CRYSTALLine there with pip, and adds it to
# the Start menu. Nothing else on the machine is changed. Run it again to update
# or repair the installation.
#
# To remove it, with the Start menu entry:
#
#     $env:CRYSTALLINE_UNINSTALL = 1; irm https://crystaldevs.github.io/CRYSTALLine/install.ps1 | iex
#
# CRYSTALLINE_HOME sets another folder; CRYSTALLINE_PACKAGE installs something
# other than the latest release (a version, "CRYSTALLine==0.3.1", or a wheel).
#
# Run by `iex`, this is part of the PowerShell session that runs it: it stops
# with `return`, never `exit`, which would close the user's window.
#
# Written for Windows PowerShell 5.1, the PowerShell every Windows has, as well
# as PowerShell 7, and in ASCII only, which 5.1 reads the same whatever the
# encoding it assumes.

function Install-CRYSTALLine {
    # Whether a program failed is read from its exit code. Under 'Stop' (set by
    # some profiles, and by GitHub Actions), Windows PowerShell 5.1 treats any
    # line a program writes to stderr as a fatal error, and Python writes some
    # there that are not errors at all.
    $ErrorActionPreference = 'Continue'
    $dir = if ($env:CRYSTALLINE_HOME) { $env:CRYSTALLINE_HOME } else { Join-Path $env:LOCALAPPDATA 'CRYSTALLine' }
    $package = if ($env:CRYSTALLINE_PACKAGE) { $env:CRYSTALLINE_PACKAGE } else { 'CRYSTALLine' }
    $venv = Join-Path $dir 'env'
    $python = Join-Path $venv 'Scripts\python.exe'
    $marker = Join-Path $dir '.made-by-crystalline-install'

    function Fail([string]$message) {
        Write-Host ''
        Write-Host 'CRYSTALLine was not installed.' -ForegroundColor Red
        Write-Host $message
    }

    # --- removing ------------------------------------------------------------
    if ($env:CRYSTALLINE_UNINSTALL) {
        Remove-Item Env:\CRYSTALLINE_UNINSTALL
        if (-not (Test-Path $marker)) {
            Write-Host "There is no CRYSTALLine installed by this script in $dir."
            return
        }
        if (Test-Path $python) { & $python -m crystalline --remove-shortcut }
        try {
            Remove-Item -Recurse -Force $dir -ErrorAction Stop
        } catch {
            Write-Host "Not everything in $dir could be removed; is CRYSTALLine still open?" -ForegroundColor Red
            Write-Host "Close it and run this line again."
            return
        }
        Write-Host "CRYSTALLine has been removed from $dir."
        return
    }

    # --- a Python to make the environment with -------------------------------
    $check = 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'
    $found = $null
    if (Get-Command py -ErrorAction SilentlyContinue) {
        foreach ($version in '3.14', '3.13', '3.12', '3.11') {
            & py "-$version" -c $check 2>$null
            if ($LASTEXITCODE -eq 0) { $found = @('py', "-$version"); break }
        }
    }
    if (-not $found) {
        foreach ($name in 'python', 'python3') {
            $command = Get-Command $name -ErrorAction SilentlyContinue
            # The python.exe in WindowsApps only offers the Microsoft Store.
            if ($command -and $command.Source -notlike '*\WindowsApps\*') {
                & $command.Source -c $check 2>$null
                if ($LASTEXITCODE -eq 0) { $found = @($command.Source); break }
            }
        }
    }
    if (-not $found) {
        Fail ("It needs Python 3.11 or newer, and none was found.`n" +
              "Install Python 3.12 from https://www.python.org/downloads/windows/,`n" +
              "then open a new PowerShell window and run this line again.")
        return
    }
    $base = $found[0]
    $baseArgs = @($found | Select-Object -Skip 1)
    $version = & $base @baseArgs -c 'import platform; print(platform.python_version())'
    Write-Host "Using Python $version"

    # --- the environment -----------------------------------------------------
    if ((Test-Path $dir) -and -not (Test-Path $marker) -and (Get-ChildItem $dir -Force | Select-Object -First 1)) {
        Fail ("$dir already exists and was not made by this script; it is left alone.`n" +
              'Set CRYSTALLINE_HOME to install somewhere else.')
        return
    }
    $usable = $false
    if (Test-Path $python) {
        & $python -c $check 2>$null
        $usable = ($LASTEXITCODE -eq 0)
    }
    if (-not $usable) {
        try {
            if (Test-Path $venv) { Remove-Item -Recurse -Force $venv -ErrorAction Stop }
            New-Item -ItemType Directory -Force -Path $dir -ErrorAction Stop | Out-Null
            New-Item -ItemType File -Force -Path $marker -ErrorAction Stop | Out-Null
        } catch {
            Fail "$venv could not be made afresh: $($_.Exception.Message)"
            return
        }
        Write-Host "Making the environment in $venv"
        & $base @baseArgs -m venv $venv
        if ($LASTEXITCODE -ne 0) { Fail 'Python could not make the environment; what it printed is above.'; return }
    }

    # --- CRYSTALLine ---------------------------------------------------------
    Write-Host 'Installing CRYSTALLine (the first time, about 500 MB is downloaded)'
    & $python -m pip install --quiet --upgrade pip
    & $python -m pip install --upgrade --disable-pip-version-check $package
    if ($LASTEXITCODE -ne 0) { Fail "pip could not install $package; what it printed is above."; return }
    $installed = & $python -c 'import crystalline; print(crystalline.__version__)'
    if ($LASTEXITCODE -ne 0) { Fail 'CRYSTALLine was installed but cannot be imported; what Python printed is above.'; return }

    # --- somewhere to start it from ------------------------------------------
    & $python -m crystalline --shortcut
    $where = if ($LASTEXITCODE -eq 0) { 'the Start menu' } else { 'the command below' }

    Write-Host ''
    Write-Host "CRYSTALLine $installed is installed. Start it from $where," -ForegroundColor Green
    Write-Host 'or from PowerShell with:'
    Write-Host "    & '$(Join-Path $venv 'Scripts\crystalline.exe')'"
}

Install-CRYSTALLine
