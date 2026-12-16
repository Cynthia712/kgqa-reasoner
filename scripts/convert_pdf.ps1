param(
    [Parameter(Mandatory = $true)][string]$Docx,
    [string]$Pdf = ""
)
if ($Pdf -eq "") {
    $Pdf = [System.IO.Path]::ChangeExtension($Docx, ".pdf")
}
$wps = New-Object -ComObject KWPS.Application
$wps.Visible = $false
$doc = $wps.Documents.Open($Docx)
$doc.SaveAs($Pdf, 17)
$doc.Close(0)
$wps.Quit()
Start-Sleep -Milliseconds 800
if (Test-Path $Pdf) { "PDF OK: $Pdf ($([math]::Round((Get-Item $Pdf).Length/1KB,1)) KB)" } else { "PDF FAIL" }
