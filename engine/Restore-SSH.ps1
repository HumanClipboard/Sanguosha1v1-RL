param([string]$Backup = "$PSScriptRoot\AISanguosha-SSH.local.dpapi")
$ErrorActionPreference = 'Stop'
$secure = ConvertTo-SecureString ([IO.File]::ReadAllText($Backup))
$data = [Net.NetworkCredential]::new('', $secure).Password | ConvertFrom-Json
$login = Join-Path $PSScriptRoot '服务器登录指令.txt'
$hosts = Join-Path $PSScriptRoot '.codex_tmp/autodl_known_hosts'
if ((Test-Path -LiteralPath $login) -or (Test-Path -LiteralPath $hosts)) { throw '已有 SSH 配置，未覆盖。' }
New-Item -ItemType Directory -Force -Path (Join-Path $PSScriptRoot '.codex_tmp') | Out-Null
[IO.File]::WriteAllBytes($login,[Convert]::FromBase64String($data.login))
[IO.File]::WriteAllBytes($hosts,[Convert]::FromBase64String($data.hosts))
