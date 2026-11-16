$ErrorActionPreference = 'Stop'

$sourceDir = $PSScriptRoot
$workspaceDir = Split-Path -Parent $sourceDir
$buildDir = Join-Path $workspaceDir '04_build_v2_4'
$templateDir = Join-Path $sourceDir 'template'
$mainFile = Join-Path $sourceDir 'proposal_v2_4.tex'

$latex = (Get-Command 'latex.exe' -ErrorAction Stop).Source
$bibtex = (Get-Command 'bibtex.exe' -ErrorAction Stop).Source
$dvipdfmx = (Get-Command 'dvipdfmx.exe' -ErrorAction Stop).Source
$miktexBin = Split-Path -Parent $latex

if (-not (Test-Path -LiteralPath $mainFile -PathType Leaf)) {
    throw "Main TeX source not found: $mainFile"
}

New-Item -ItemType Directory -Path $buildDir -Force | Out-Null
$generatedSuffixes = @(
    '.aux', '.bbl', '.blg', '.dvi', '.glo', '.gls', '.idx', '.ilg',
    '.ind', '.log', '.out', '.pdf', '.toc'
)
foreach ($suffix in $generatedSuffixes) {
    $generatedFile = Join-Path $buildDir "proposal_v2_4$suffix"
    if (Test-Path -LiteralPath $generatedFile -PathType Leaf) {
        Remove-Item -LiteralPath $generatedFile -Force
    }
}
$env:Path = "$miktexBin;C:\Windows\System32;C:\Windows;$env:Path"
$env:TEXINPUTS = "$templateDir;$sourceDir;"
$env:BIBINPUTS = "$sourceDir;"
$env:BSTINPUTS = "$templateDir;"

$latexArgs = @(
    '-interaction=nonstopmode',
    '-file-line-error',
    '-output-directory=../04_build_v2_4',
    $mainFile
)

Push-Location $sourceDir
try {
    & $latex @latexArgs *> (Join-Path $buildDir 'latex_pass1_console.txt')
    $latexPass1 = $LASTEXITCODE
    $pass1Dvi = Join-Path $buildDir 'proposal_v2_4.dvi'
    $pass1Log = Join-Path $buildDir 'proposal_v2_4.log'
    if (-not (Test-Path -LiteralPath $pass1Dvi -PathType Leaf)) {
        throw "LaTeX pass 1 did not produce a DVI file (exit code $latexPass1)"
    }
    if (Select-String -LiteralPath $pass1Log -Pattern '(^!|LaTeX Error:|Emergency stop|Fatal error)' -Quiet) {
        throw "LaTeX pass 1 reported a fatal TeX error"
    }
} finally {
    Pop-Location
}

Push-Location $buildDir
try {
    & $bibtex 'proposal_v2_4' *> (Join-Path $buildDir 'bibtex_console.txt')
    $bibtexExit = $LASTEXITCODE
    if ($bibtexExit -ne 0) { throw "BibTeX failed with exit code $bibtexExit" }
} finally {
    Pop-Location
}

Push-Location $sourceDir
try {
    & $latex @latexArgs *> (Join-Path $buildDir 'latex_pass2_console.txt')
    $latexPass2 = $LASTEXITCODE
    $pass2Log = Join-Path $buildDir 'proposal_v2_4.log'
    if (Select-String -LiteralPath $pass2Log -Pattern '(^!|LaTeX Error:|Emergency stop|Fatal error)' -Quiet) {
        throw "LaTeX pass 2 reported a fatal TeX error"
    }

    & $latex @latexArgs *> (Join-Path $buildDir 'latex_pass3_console.txt')
    $latexPass3 = $LASTEXITCODE
    $pass3Log = Join-Path $buildDir 'proposal_v2_4.log'
    if (Select-String -LiteralPath $pass3Log -Pattern '(^!|LaTeX Error:|Emergency stop|Fatal error)' -Quiet) {
        throw "LaTeX pass 3 reported a fatal TeX error"
    }
} finally {
    Pop-Location
}

Push-Location $buildDir
try {
    & $dvipdfmx 'proposal_v2_4.dvi' *> (Join-Path $buildDir 'dvipdfmx_console.txt')
    $dvipdfmxExit = $LASTEXITCODE
    if ($dvipdfmxExit -ne 0) { throw "dvipdfmx failed with exit code $dvipdfmxExit" }
} finally {
    Pop-Location
}

$pdfPath = Join-Path $buildDir 'proposal_v2_4.pdf'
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
