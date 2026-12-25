param([switch]$SheetsOnly, [switch]$Concepts)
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
  foreach($width in 89,160,180){Build-TeXMaster "qa/contact_$($width)mm"}
  if ($Concepts) {
    $box = 'qa/.build/Box.sty'
    if (!(Test-Path $box)) {
      Invoke-WebRequest 'https://raw.githubusercontent.com/HarisIqbal88/PlotNeuralNet/e96bc852189c2089dd500527a0a01a5a36e8977e/layers/Box.sty' -OutFile $box
    }
    if ((Get-FileHash $box).Hash -ne '0A83D6F0BDE2E627A585D9B7459E6E5C72DE4CB381307BB088116B7FEF2E49F0') {throw 'Unexpected Box.sty'}
    npm.cmd install --cache qa/.build/npm --prefix qa/.build --ignore-scripts --no-audit --no-fund mupdf@1.28.6 @resvg/resvg-js@2.6.2
    if ($LASTEXITCODE) {throw 'SVG conversion dependency failed'}
    node qa/preview.cjs
    if ($LASTEXITCODE) {throw 'Concept B preview failed'}
    Build-TeXMaster cnn/a
    Build-TeXMaster cnn/c
    foreach($width in 89,160,180){
      Build-TeXMaster "qa/cnn_concepts_$($width)mm"
      pdftoppm -r 116 -singlefile -png "qa/cnn_concepts_$($width)mm.pdf" "qa/cnn_concepts_$($width)mm"
      if ($LASTEXITCODE) {throw 'Concept conversion failed'}
    }
  }
  node export.mjs
  if ($LASTEXITCODE) {throw 'Export failed'}
} finally {Pop-Location}
