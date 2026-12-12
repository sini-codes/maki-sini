#Requires -Version 5.1
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$Repo = "sini-codes/maki-sini"
$Binary = "maki-sini"
$InstallDir = if ($env:MAKI_INSTALL_DIR) {
    $env:MAKI_INSTALL_DIR
} else {
    Join-Path $env:LOCALAPPDATA $Binary
}

function Write-Err([string]$Message) {
    [Console]::Error.WriteLine("error: $Message")
    exit 1
}

function Get-GitHubHeaders {
    $headers = @{
        "User-Agent" = "maki-install"
        "Accept"     = "application/vnd.github+json"
    }
    $token = $env:GITHUB_TOKEN
    if (-not $token) {
        $token = $env:GH_TOKEN
    }
    if ($token) {
        $headers["Authorization"] = "Bearer $token"
    }
    return $headers
}

function Get-Target {
    $arch = $env:PROCESSOR_ARCHITECTURE
    switch -Regex ($arch) {
        "^(AMD64|x86_64)$" { return "x86_64-pc-windows-msvc" }
        "^ARM64$" {
            # No native ARM64 release yet; x64 runs under emulation on Windows ARM.
            return "x86_64-pc-windows-msvc"
        }
        default { Write-Err "unsupported architecture: $arch" }
    }
}

function Get-LatestTag {
    $headers = Get-GitHubHeaders
    try {
        $release = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo/releases/latest" -Headers $headers
    } catch {
        Write-Err "failed to determine latest release tag: $_"
    }
    $tag = $release.tag_name
    if (-not $tag) {
        Write-Err "failed to determine latest release tag"
    }
    return $tag
}

function Install-Maki([string]$Tag) {
    $target = Get-Target
    if (-not $Tag) {
        $Tag = Get-LatestTag
    }

    $archiveName = "$Binary-$Tag-$target.zip"
    $url = "https://github.com/$Repo/releases/download/$Tag/$archiveName"
    $tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("maki-install-" + [guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Path $tmp | Out-Null

    try {
        $zipPath = Join-Path $tmp $archiveName
        Write-Host "downloading $Binary $Tag for $target..."
        Invoke-WebRequest -Uri $url -OutFile $zipPath -Headers (Get-GitHubHeaders)

        Expand-Archive -Path $zipPath -DestinationPath $tmp -Force

        $exeName = "$Binary.exe"
        $src = Join-Path $tmp $exeName
        if (-not (Test-Path -LiteralPath $src)) {
            Write-Err "archive did not contain $exeName"
        }

        if (-not (Test-Path -LiteralPath $InstallDir)) {
            New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
        }

        $dest = Join-Path $InstallDir $exeName
        # `maki update` runs this script while maki.exe is still running. Windows
        # won't let us overwrite a running exe, but it does let us rename it, so we
        # park the old one as maki.exe.old and put it back if the install fails.
        $oldDest = "$dest.old"
        $movedAside = $false
        try {
            if (Test-Path -LiteralPath $dest) {
                Remove-Item -LiteralPath $oldDest -Force -ErrorAction SilentlyContinue
                Move-Item -LiteralPath $dest -Destination $oldDest -Force
                $movedAside = $true
            }
            Move-Item -LiteralPath $src -Destination $dest -Force
        } catch {
            if ($movedAside) {
                Move-Item -LiteralPath $oldDest -Destination $dest -Force -ErrorAction SilentlyContinue
            }
            Write-Err "failed to install to $dest (try running as Administrator or set MAKI_INSTALL_DIR): $_"
        }

        Write-Host "$Binary $Tag installed to $dest"
        Add-ToUserPath -Dir $InstallDir
    } finally {
        Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }
}

function Add-ToUserPath([string]$Dir) {
    $sep = [IO.Path]::PathSeparator
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if ($null -eq $userPath) {
        $userPath = ""
    }
    $entries = $userPath -split [regex]::Escape($sep) | Where-Object { $_ -ne "" }
    $already = $entries | Where-Object { $_.TrimEnd('\') -ieq $Dir.TrimEnd('\') }
    if ($already) {
        return
    }

    $newPath = if ($userPath.Trim()) { "$userPath$sep$Dir" } else { $Dir }
    [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
    $env:Path = "$env:Path$sep$Dir"
    Write-Host "added $Dir to user PATH (restart terminal if $Binary is not found)"
}

function Get-PwshVersion([string]$PwshExe) {
    try {
        $ver = & $PwshExe -NoLogo -NoProfile -NonInteractive -Command '$PSVersionTable.PSVersion.Major' 2>$null
        if ($LASTEXITCODE -eq 0 -and $ver -match '^\d+$') {
            return [int]$ver
        }
    } catch {
        return 0
    }
    return 0
}

function Find-Pwsh7 {
    $candidates = @()
    $cmd = Get-Command pwsh.exe -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source) {
        $candidates += $cmd.Source
    }
    $candidates += Join-Path $InstallDir "pwsh\pwsh.exe"
    if ($env:ProgramFiles) {
        $candidates += Join-Path $env:ProgramFiles "PowerShell\7\pwsh.exe"
    }
    if ($env:ProgramW6432) {
        $candidates += Join-Path $env:ProgramW6432 "PowerShell\7\pwsh.exe"
    }

    foreach ($candidate in ($candidates | Select-Object -Unique)) {
        if ((Test-Path -LiteralPath $candidate) -and (Get-PwshVersion -PwshExe $candidate) -ge 7) {
            return $candidate
        }
    }
    return $null
}

function Get-PwshArch {
    $arch = $env:PROCESSOR_ARCHITECTURE
    switch -Regex ($arch) {
        "^(AMD64|x86_64)$" { return "win-x64" }
        "^ARM64$" { return "win-arm64" }
        default { Write-Err "unsupported architecture for PowerShell 7: $arch" }
    }
}

function Ensure-Pwsh7 {
    $existing = Find-Pwsh7
    if ($existing) {
        return
    }

    Write-Host "PowerShell 7+ (pwsh) not found; installing latest PowerShell 7..."
    $headers = Get-GitHubHeaders
    try {
        $release = Invoke-RestMethod -Uri "https://api.github.com/repos/PowerShell/PowerShell/releases/latest" -Headers $headers
    } catch {
        Write-Err "failed to query latest PowerShell 7 release: $_"
    }

    $tag = $release.tag_name
    if (-not $tag) {
        Write-Err "failed to determine latest PowerShell 7 version"
    }
    $version = $tag.TrimStart("v")
    $arch = Get-PwshArch
    $zipName = "PowerShell-$version-$arch.zip"
    $asset = $release.assets | Where-Object { $_.name -eq $zipName } | Select-Object -First 1
    if (-not $asset -or -not $asset.browser_download_url) {
        Write-Err "could not find $zipName in PowerShell release $tag"
    }

    $pwshDir = Join-Path $InstallDir "pwsh"
    $tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("maki-pwsh-install-" + [guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Path $tmp | Out-Null

    try {
        $zipPath = Join-Path $tmp $zipName
        Write-Host "downloading PowerShell $version ($arch)..."
        Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $zipPath -Headers $headers

        $extractDir = Join-Path $tmp "extracted"
        Expand-Archive -Path $zipPath -DestinationPath $extractDir -Force

        $extractedExe = Join-Path $extractDir "pwsh.exe"
        if (-not (Test-Path -LiteralPath $extractedExe)) {
            Write-Err "PowerShell archive $zipName did not contain pwsh.exe"
        }

        if (-not (Test-Path -LiteralPath $InstallDir)) {
            New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
        }

        $stagingDir = "$pwshDir.new"
        $oldDir = "$pwshDir.old"
        Remove-Item -LiteralPath $stagingDir -Recurse -Force -ErrorAction SilentlyContinue
        Move-Item -LiteralPath $extractDir -Destination $stagingDir -Force

        $movedOld = $false
        try {
            if (Test-Path -LiteralPath $pwshDir) {
                Remove-Item -LiteralPath $oldDir -Recurse -Force -ErrorAction SilentlyContinue
                Move-Item -LiteralPath $pwshDir -Destination $oldDir -Force
                $movedOld = $true
            }
            Move-Item -LiteralPath $stagingDir -Destination $pwshDir -Force
            Remove-Item -LiteralPath $oldDir -Recurse -Force -ErrorAction SilentlyContinue
        } catch {
            if ($movedOld -and (Test-Path -LiteralPath $oldDir) -and -not (Test-Path -LiteralPath $pwshDir)) {
                Move-Item -LiteralPath $oldDir -Destination $pwshDir -Force -ErrorAction SilentlyContinue
            }
            Remove-Item -LiteralPath $stagingDir -Recurse -Force -ErrorAction SilentlyContinue
            Write-Err "failed to install PowerShell 7 to ${pwshDir}: $_"
        }

        Write-Host "PowerShell $version installed to $pwshDir"
        Add-ToUserPath -Dir $pwshDir
    } finally {
        Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }
}

$tag = if ($args.Count -ge 1) { $args[0] } else { $null }
Ensure-Pwsh7
Install-Maki -Tag $tag
