# Mirrors the Bonsai-Image model files locally so the patched Space can be
# served offline (with patch-bundle.js --local-mirror). ~3.2 GB, one time.
# Usage: .\mirror-models.ps1 [-Variant binary|ternary] [-Dest .\hf]
param(
    [ValidateSet('binary', 'ternary')] [string]$Variant = 'binary',
    [string]$Dest = '.\hf'
)

$repo = if ($Variant -eq 'binary') { 'prism-ml/bonsai-image-binary-4B-mlx-1bit' }
        else { 'prism-ml/bonsai-image-ternary-4B-mlx-2bit' }

$info = Invoke-RestMethod "https://huggingface.co/api/models/$repo`?blobs=true"
$base = "https://huggingface.co/$repo/resolve/main"
$root = Join-Path $Dest "$($repo -replace '/','\')\resolve\main"

foreach ($s in $info.siblings) {
    $f = $s.rfilename
    if ($f -match '^\.git|^assets/|LICENSE|NOTICE|README') { continue }
    $dst = Join-Path $root ($f -replace '/', '\')
    New-Item -ItemType Directory -Force (Split-Path $dst) | Out-Null
    $ok = (Test-Path $dst) -and ((Get-Item $dst).Length -eq $s.size)
    if (-not $ok) {
        Write-Host "downloading $f ($([math]::Round($s.size/1MB)) MB)"
        Invoke-WebRequest "$base/$f" -OutFile $dst
    }
}

# the runtime also queries the model API endpoint once
$api = Join-Path $Dest "api\models\$(Split-Path $repo -Parent)"
New-Item -ItemType Directory -Force $api | Out-Null
Invoke-WebRequest "https://huggingface.co/api/models/$repo" -OutFile (Join-Path $api (Split-Path $repo -Leaf))

Write-Host "mirror complete: $root"
Write-Host 'Serve the Space dir with a Range-capable server, e.g.: npx http-server -p 8890'
