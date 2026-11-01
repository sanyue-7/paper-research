$ErrorActionPreference = 'Stop'

$sourceDir = $PSScriptRoot
$workspaceDir = Split-Path -Parent $sourceDir
$buildDir = Join-Path $workspaceDir '04_build'
$templateDir = Join-Path $sourceDir 'template'
$mainFile = Join-Path $sourceDir 'proposal.tex'

$latex = (Get-Command 'latex.exe' -ErrorAction Stop).Source
$bibtex = (Get-Command 'bibtex.exe' -ErrorAction Stop).Source
$dvipdfmx = (Get-Command 'dvipdfmx.exe' -ErrorAction Stop).Source
$miktexBin = Split-Path -Parent $latex

if (-not (Test-Path -LiteralPath $mainFile -PathType Leaf)) {
    throw "Main TeX source not found: $mainFile"
}

Get-ChildItem -LiteralPath $buildDir -File |
    Where-Object { $_.Name -ne '.gitkeep' } |
    Remove-Item -Force

$env:Path = "$miktexBin;C:\Windows\System32;C:\Windows;$env:Path"
$env:TEXINPUTS = "$templateDir;"
$env:BIBINPUTS = "$sourceDir;"
$env:BSTINPUTS = "$templateDir;"

Push-Location $sourceDir
try {
    $latexArgs = @(
        '-interaction=nonstopmode',
        '-file-line-error',
        '-output-directory=../04_build',
        $mainFile
    )

    & $latex @latexArgs *> (Join-Path $buildDir 'latex_pass1_console.txt')
    $latexPass1 = $LASTEXITCODE
    if ($latexPass1 -ne 0) { throw "LaTeX pass 1 failed with exit code $latexPass1" }
} finally {
    Pop-Location
}

Push-Location $buildDir
try {
    & $bibtex 'proposal' *> (Join-Path $buildDir 'bibtex_console.txt')
    $bibtexExit = $LASTEXITCODE
    if ($bibtexExit -ne 0) { throw "BibTeX failed with exit code $bibtexExit" }
} finally {
    Pop-Location
}

Push-Location $sourceDir
try {
    & $latex @latexArgs *> (Join-Path $buildDir 'latex_pass2_console.txt')
    $latexPass2 = $LASTEXITCODE
    if ($latexPass2 -ne 0) { throw "LaTeX pass 2 failed with exit code $latexPass2" }

    & $latex @latexArgs *> (Join-Path $buildDir 'latex_pass3_console.txt')
    $latexPass3 = $LASTEXITCODE
    if ($latexPass3 -ne 0) { throw "LaTeX pass 3 failed with exit code $latexPass3" }
} finally {
    Pop-Location
}

Push-Location $buildDir
try {
    & $dvipdfmx '-I' $templateDir 'proposal.dvi' *> (Join-Path $buildDir 'dvipdfmx_console.txt')
    $dvipdfmxExit = $LASTEXITCODE
    if ($dvipdfmxExit -ne 0) { throw "dvipdfmx failed with exit code $dvipdfmxExit" }
} finally {
    Pop-Location
}

$pdfPath = Join-Path $buildDir 'proposal.pdf'
if (-not (Test-Path -LiteralPath $pdfPath -PathType Leaf)) {
    throw "Build returned successfully but the PDF is missing: $pdfPath"
}

[pscustomobject]@{
    LaTeXPass1 = $latexPass1
    BibTeX = $bibtexExit
    LaTeXPass2 = $latexPass2
    LaTeXPass3 = $latexPass3
    Dvipdfmx = $dvipdfmxExit
    PDF = $pdfPath
    Bytes = (Get-Item -LiteralPath $pdfPath).Length
} | Format-List
