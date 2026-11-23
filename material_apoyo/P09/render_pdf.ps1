param([string]$Pdf,[string]$Salida)
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[Windows.Storage.StorageFile,Windows.Storage,ContentType=WindowsRuntime] | Out-Null
[Windows.Data.Pdf.PdfDocument,Windows.Data.Pdf,ContentType=WindowsRuntime] | Out-Null
[Windows.Storage.Streams.InMemoryRandomAccessStream,Windows.Storage.Streams,ContentType=WindowsRuntime] | Out-Null
function Esperar($Operacion,$Tipo) {
    $metodo=[System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' } | Select-Object -First 1
    $tarea=$metodo.MakeGenericMethod($Tipo).Invoke($null,@($Operacion))
    return $tarea.GetAwaiter().GetResult()
}
function EsperarAccion($Operacion) {
    $metodo=[System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and -not $_.IsGenericMethod -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncAction' } | Select-Object -First 1
    $metodo.Invoke($null,@($Operacion)).GetAwaiter().GetResult()
}
$archivo=Esperar ([Windows.Storage.StorageFile]::GetFileFromPathAsync($Pdf)) ([Windows.Storage.StorageFile])
$documento=Esperar ([Windows.Data.Pdf.PdfDocument]::LoadFromFileAsync($archivo)) ([Windows.Data.Pdf.PdfDocument])
New-Item -ItemType Directory -Path $Salida -Force | Out-Null
for ($i=0;$i -lt $documento.PageCount;$i++) {
    $pagina=$documento.GetPage($i)
    $memoria=New-Object Windows.Storage.Streams.InMemoryRandomAccessStream
    EsperarAccion ($pagina.RenderToStreamAsync($memoria))
    $lector=New-Object Windows.Storage.Streams.DataReader($memoria.GetInputStreamAt(0))
    $null=Esperar ($lector.LoadAsync([uint32]$memoria.Size)) ([uint32])
    $bytes=New-Object byte[] $memoria.Size
    $lector.ReadBytes($bytes)
    [IO.File]::WriteAllBytes((Join-Path $Salida ('pagina_{0:00}.png' -f ($i+1))),$bytes)
    $lector.Dispose(); $memoria.Dispose(); $pagina.Dispose()
}
Write-Output "Paginas: $($documento.PageCount)"
