param([switch]$SheetsOnly)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
  $env:TECTONIC_CACHE_DIR = "$PSScriptRoot/qa/.build/cache"
  New-Item -ItemType Directory -Force -Path $env:TECTONIC_CACHE_DIR | Out-Null
  if (!(Test-Path 'qa/.build/node_modules/mupdf/dist/mupdf.js')) {
    npm.cmd install --cache qa/.build/npm --prefix qa/.build --ignore-scripts --no-audit --no-fund mupdf@1.28.6
    if ($LASTEXITCODE) {throw 'MuPDF dependency failed'}
  }
  function Build-TeXMaster($stem) {
    tectonic --reruns 0 "$stem.tex" *> "$stem.log"
    if ($LASTEXITCODE) {Get-Content "$stem.log" -Tail 25; throw "Build failed for $stem"}
    Write-Output "Compiled $stem"
  }
  if (!$SheetsOnly) {
    python -X utf8 -B verify.py
    if ($LASTEXITCODE) {throw 'Evidence verification failed'}
    foreach($id in 'cnn','simulator','system','sobel','recovery','split','training','validation','sullychen','segmentation'){
      Build-TeXMaster "$id/$id"
    }
  }
  foreach($width in 89,160,182){Build-TeXMaster "qa/contact_$($width)mm"}
  node export.mjs
  if ($LASTEXITCODE) {throw 'Export failed'}
} finally {Pop-Location}
