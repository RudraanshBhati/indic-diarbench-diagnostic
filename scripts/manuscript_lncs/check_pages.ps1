# Page count of the submission as Word lays it out, plus a PDF beside it.
#     pwsh scripts/manuscript_lncs/check_pages.ps1
# Opens the file read-only in its own hidden Word instance; other open documents are untouched.
param([string]$Name = "MIKE2026_submission.docx")
$docx = Join-Path (Resolve-Path "$PSScriptRoot\..\..") $Name
$pdf = [IO.Path]::ChangeExtension($docx, ".pdf")
$word = New-Object -ComObject Word.Application
$word.Visible = $false
try {
    $d = $word.Documents.Open($docx, $false, $true)
    $d.Repaginate()
    "pages: $($d.ComputeStatistics(2))   words: $($d.ComputeStatistics(0))"
    $last = $d.Paragraphs.Last.Range
    "last paragraph ends on page $($last.Information(3)), line $($last.Information(10))"
    $d.ExportAsFixedFormat($pdf, 17)
    "pdf: $pdf"
    $d.Close($false)
} finally {
    if ($word.Documents.Count -eq 0) { $word.Quit() }
}
