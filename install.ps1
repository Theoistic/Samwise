# Install the samwise CLI from the latest GitHub release.
#
#   irm https://raw.githubusercontent.com/Theoistic/Samwise/main/install.ps1 | iex
#
# Environment:
#   SAMWISE_VERSION      install a specific version (e.g. 0.1.0) instead of the latest
#   SAMWISE_INSTALL_DIR  where to put the binary (default: %LOCALAPPDATA%\Programs\samwise)
$ErrorActionPreference = 'Stop'

$Repo = 'Theoistic/Samwise'
$Version = $env:SAMWISE_VERSION
$InstallDir = if ($env:SAMWISE_INSTALL_DIR) { $env:SAMWISE_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA 'Programs\samwise' }

$arch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString()
if ($arch -ne 'X64') {
    throw "No prebuilt Windows binary for $arch yet. Build from source with: cargo install samwise-cli"
}
$target = 'x86_64-pc-windows-msvc'

[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
if (-not $Version) {
    $latest = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo/releases/latest" -Headers @{ 'User-Agent' = 'samwise-install' }
    $Version = $latest.tag_name
}
$Version = $Version.TrimStart('v')
$name = "samwise-$Version-$target"
$url = "https://github.com/$Repo/releases/download/v$Version/$name.zip"

$tmp = Join-Path ([IO.Path]::GetTempPath()) ("samwise-" + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $tmp | Out-Null
try {
    $zip = Join-Path $tmp 'samwise.zip'
    Write-Host "downloading $url"
    Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing
    Expand-Archive -Path $zip -DestinationPath $tmp -Force
    $exe = Join-Path $tmp "$name\samwise.exe"
    if (-not (Test-Path $exe)) { throw "archive did not contain $name\samwise.exe" }
    New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
    Copy-Item $exe (Join-Path $InstallDir 'samwise.exe') -Force
} finally {
    Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}

$userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
if (($userPath -split ';') -notcontains $InstallDir) {
    [Environment]::SetEnvironmentVariable('Path', ($userPath.TrimEnd(';') + ';' + $InstallDir), 'User')
    $env:Path = "$env:Path;$InstallDir"
    Write-Host "added $InstallDir to your user PATH (open a new terminal for other shells to see it)"
}
Write-Host "installed samwise $Version to $InstallDir\samwise.exe"
& (Join-Path $InstallDir 'samwise.exe') --version
