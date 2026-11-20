$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$root = Split-Path -Parent $PSScriptRoot
$output = Join-Path $root 'outputs/experiments/r3-20261118/images'
$r2bTag = 'zhixun-r11-sdk:r2b-history'
$p0Tag = 'zhixun-r11-sdk:round1-p0-final'
$probeTag = 'zhixun-r11-sdk:r3-host-probe-20261118'
$sdk = Join-Path $root 'platform_sdk'
$python = Join-Path $root '.venv/Scripts/python.exe'
$identity = Get-Content -Raw (Join-Path $root 'outputs/experiments/r2b-20261118/version/R2B-VERSION-IDENTITY.json') | ConvertFrom-Json

function Invoke-Docker {
    & docker @args
    if ($LASTEXITCODE -ne 0) { throw "Docker failed: $($args -join ' ')" }
}

function Image-Id($tag) {
    return (Invoke-Docker image inspect --format '{{.Id}}' $tag).Trim()
}

if ((Invoke-Docker info --format '{{.OSType}}').Trim() -ne 'linux') { throw 'Expected the local Linux Docker engine' }
if ((Image-Id $r2bTag) -ne $identity.round2b_dev.image_id) { throw 'R2B image identity mismatch' }
if ((Image-Id $p0Tag) -ne $identity.accepted_round1_p0.image_id) { throw 'P0 image identity mismatch' }
if (Test-Path -LiteralPath $output) { throw 'Archive directory already exists. Preserve the prior attempt.' }
& docker image inspect $probeTag 2>$null | Out-Null
if ($LASTEXITCODE -eq 0) { throw 'Probe tag already exists. Preserve the prior build.' }
New-Item -ItemType Directory -Path $output | Out-Null
$scratch = Join-Path $output 'build-input'
New-Item -ItemType Directory -Path $scratch | Out-Null
Copy-Item -LiteralPath (Join-Path $sdk 'Dockerfile.r3-probe'), (Join-Path $sdk 'r3_host_probe.py') -Destination $scratch
$probeSource = (Get-FileHash -LiteralPath (Join-Path $scratch 'r3_host_probe.py')).Hash.ToLowerInvariant()
$dockerfile = (Get-FileHash -LiteralPath (Join-Path $scratch 'Dockerfile.r3-probe')).Hash.ToLowerInvariant()
$labels = @('--label', "org.zhixun.r3.base=$($identity.round2b_dev.image_id)", '--label', "org.zhixun.r3.source=$probeSource")
Invoke-Docker build --network none --pull=false --build-arg "BASE_IMAGE=$r2bTag" @labels -t $probeTag -f (Join-Path $scratch 'Dockerfile.r3-probe') $scratch
if ((Image-Id $r2bTag) -ne $identity.round2b_dev.image_id) { throw 'Base tag changed during build' }
$probeId = Image-Id $probeTag
$description = (Invoke-Docker run --rm --network none --read-only $probeId describe | Out-String) | ConvertFrom-Json
if ($description.sdk_version -ne '1.0.2') { throw 'Unexpected SDK describe version' }

$metadata = @()
foreach ($entry in @(
    @{Name='r3-host-probe'; Tag=$probeTag; Id=$probeId},
    @{Name='p0-rollback'; Tag=$p0Tag; Id=$identity.accepted_round1_p0.image_id},
    @{Name='r2b-rollback'; Tag=$r2bTag; Id=$identity.round2b_dev.image_id}
)) {
    if ((Image-Id $entry.Tag) -ne $entry.Id) { throw "Image identity drift for $($entry.Name)" }
    $archive = Join-Path $output ($entry.Name + '.tar')
    $partial = $archive + '.partial'
    Invoke-Docker image save -o $partial $entry.Tag
    $archiveIdentity = & $python -c 'import hashlib,json,sys,tarfile; t=tarfile.open(sys.argv[1]); m=json.load(t.extractfile("manifest.json")); assert len(m)==1; print("sha256:"+hashlib.sha256(t.extractfile(m[0]["Config"]).read()).hexdigest())' $partial
    if ($LASTEXITCODE -ne 0 -or $archiveIdentity -ne $entry.Id) { throw 'Saved archive has unexpected image ID' }
    Move-Item -LiteralPath $partial -Destination $archive
    $metadata += @{name=$entry.Name; tag=$entry.Tag; image_id=$entry.Id; archive=(Split-Path -Leaf $archive)
                   sha256=(Get-FileHash -LiteralPath $archive).Hash.ToLowerInvariant()
                   bytes=(Get-Item -LiteralPath $archive).Length}
}
@{evidence_class='LOCAL_OFFLINE'; images=$metadata; dockerfile_sha256=$dockerfile
  probe_source_sha256=$probeSource; describe=$description} |
    ConvertTo-Json -Depth 8 | Set-Content -Encoding utf8 (Join-Path $output 'image-identities.json')
