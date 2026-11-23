$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem
$raiz=(Resolve-Path '.').Path
$base=Join-Path $raiz 'material_apoyo/P05'
$destino=Join-Path $raiz 'Lab Vision Act/2132154_Amarillo_N1_P05/2132154_Amarillo_P05.docx'
$imagenes=Join-Path $raiz 'Lab Vision Act/2132154_Amarillo_N1_P05/Programa/resultados'
$datos=Get-Content -LiteralPath (Join-Path $base 'contenido.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$reporte=Get-Content -LiteralPath (Join-Path $imagenes 'resultados.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$paquete=[IO.Compression.ZipFile]::OpenRead((Join-Path $base 'original.docx'))
function LeerParte($nombre) {
    $lector=[IO.StreamReader]::new($paquete.GetEntry($nombre).Open())
    try { return $lector.ReadToEnd() } finally { $lector.Dispose() }
}
$documento=New-Object System.Xml.XmlDocument
$documento.PreserveWhitespace=$true
$documento.LoadXml((LeerParte 'word/document.xml'))
$relaciones=New-Object System.Xml.XmlDocument
$relaciones.PreserveWhitespace=$true
$relaciones.LoadXml((LeerParte 'word/_rels/document.xml.rels'))
$tipos=New-Object System.Xml.XmlDocument
$tipos.PreserveWhitespace=$true
$tipos.LoadXml((LeerParte '[Content_Types].xml'))
$cuerpo=$documento.SelectSingleNode('//*[local-name()="body"]')
$originales=@($cuerpo.ChildNodes | ForEach-Object { $_.OuterXml })
$agregados=New-Object 'System.Collections.Generic.List[System.Xml.XmlNode]'
$medios=@{}
$contador=100
function Escapar([string]$s) { return [System.Security.SecurityElement]::Escape($s) }
function Parrafo([string]$texto,[bool]$negrita=$false,[bool]$pie=$false) {
    $b=if ($negrita) {'<w:b/>'} else {''}
    $estilo=if ($pie) {'<w:jc w:val="center"/>'} else {''}
    $tamano=if ($pie) {'20'} else {'22'}
    return '<w:p><w:pPr><w:spacing w:after="120" w:line="259" w:lineRule="auto"/><w:widowControl/>'+$estilo+'</w:pPr><w:r><w:rPr><w:sz w:val="'+$tamano+'"/>'+$b+'</w:rPr><w:t xml:space="preserve">'+(Escapar $texto)+'</w:t></w:r></w:p>'
}
function Tabla($filas) {
    $bordes='<w:tblBorders>'
    foreach($lado in @('top','left','bottom','right','insideH','insideV')) { $bordes+='<w:'+$lado+' w:val="single" w:sz="4" w:color="D9D9D9"/>' }
    $bordes+='</w:tblBorders>'
    $s='<w:tbl><w:tblPr><w:tblW w:w="0" w:type="auto"/>'+$bordes+'<w:tblCellMar><w:top w:w="80" w:type="dxa"/><w:bottom w:w="80" w:type="dxa"/><w:left w:w="80" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tblCellMar></w:tblPr>'
    $indice=0
    foreach($fila in $filas) {
        $s+='<w:tr>'
        if($indice -eq 0) { $s+='<w:trPr><w:tblHeader/></w:trPr>' }
        foreach($celda in $fila) {
            $color=if($indice -eq 0) {'<w:shd w:fill="D9E2F3"/>'} else {''}
            $s+='<w:tc><w:tcPr><w:tcW w:w="1500" w:type="dxa"/><w:vAlign w:val="center"/>'+$color+'</w:tcPr>'+(Parrafo ([string]$celda) ($indice -eq 0) $true)+'</w:tc>'
        }
        $s+='</w:tr>'
        $indice++
    }
    return $s+'</w:tbl>'
}
foreach($seccion in $datos.PSObject.Properties) {
    $encabezado=$null
    foreach($nodo in $cuerpo.ChildNodes) {
        $texto=($nodo.SelectNodes('.//*[local-name()="t"]') | ForEach-Object { $_.InnerText }) -join ''
        if($nodo.LocalName -eq 'p' -and $texto.Trim() -eq $seccion.Name) { $encabezado=$nodo; break }
    }
    if($null -eq $encabezado) { throw "Falta encabezado: $($seccion.Name)" }
    $ancla=$encabezado
    foreach($item in $seccion.Value) {
        if($item.texto) { $contenido=Parrafo $item.texto ([bool]$item.negrita) }
        elseif($item.tabla -eq 'figuras') {
            $filas=New-Object System.Collections.ArrayList
            $null=$filas.Add(@('Figura','Vértices','Área contorno','Perímetro','Circularidad'))
            foreach($f in $reporte.figuras) { $null=$filas.Add(@($f.tipo,[string]$f.vertices_aproximacion,[string]$f.area_contorno,('{0:F3}' -f $f.perimetro),('{0:F6}' -f $f.circularidad))) }
            $contenido=Tabla $filas
        }
        elseif($item.tabla -eq 'agujeros') {
            $filas=New-Object System.Collections.ArrayList
            $null=$filas.Add(@('Agujero','Área (píxeles)','Centro x','Centro y'))
            foreach($a in $reporte.agujeros) { $null=$filas.Add(@([string]$a.id,[string]$a.area_pixeles,('{0:F3}' -f $a.x),('{0:F3}' -f $a.y))) }
            $contenido=Tabla $filas
        }
        elseif($item.imagen) {
            $contador++
            $id="rIdP05$contador"
            $nombre="p05_$contador.png"
            $medios["word/media/$nombre"]=[IO.File]::ReadAllBytes((Join-Path $imagenes $item.imagen))
            $rel=$relaciones.CreateElement('Relationship','http://schemas.openxmlformats.org/package/2006/relationships')
            $rel.SetAttribute('Id',$id);$rel.SetAttribute('Type','http://schemas.openxmlformats.org/officeDocument/2006/relationships/image');$rel.SetAttribute('Target',"media/$nombre")
            $null=$relaciones.DocumentElement.AppendChild($rel)
            $cx=2743200; $cy=3867912
            $contenido=@"
<w:p><w:pPr><w:jc w:val="center"/><w:keepNext/></w:pPr><w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="$cx" cy="$cy"/><wp:docPr id="$contador" name="$nombre" descr="$(Escapar $item.pie)"/><a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic><pic:nvPicPr><pic:cNvPr id="$contador" name="$nombre"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip r:embed="$id"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="$cx" cy="$cy"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>
"@
            $contenido+=(Parrafo $item.pie $false $true)
        }
        else { throw 'Contenido desconocido' }
        [xml]$fragmento='<root xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'+$contenido+'</root>'
        foreach($n in @($fragmento.DocumentElement.ChildNodes)) {
            $nuevo=$documento.ImportNode($n,$true)
            $null=$cuerpo.InsertAfter($nuevo,$ancla)
            $agregados.Add($nuevo)
            $ancla=$nuevo
        }
    }
}
if(-not $tipos.SelectSingleNode('//*[local-name()="Default" and @Extension="png"]')) {
    $tipo=$tipos.CreateElement('Default','http://schemas.openxmlformats.org/package/2006/content-types')
    $tipo.SetAttribute('Extension','png');$tipo.SetAttribute('ContentType','image/png');$null=$tipos.DocumentElement.AppendChild($tipo)
}
# Comprobar que todos los nodos preexistentes permanecen sin alteraciones.
$conservados=@($cuerpo.ChildNodes | Where-Object { -not $agregados.Contains($_) } | ForEach-Object { $_.OuterXml })
if($conservados.Count -ne $originales.Count) { throw 'Cambio en nodos originales' }
for($i=0;$i -lt $originales.Count;$i++) { if($originales[$i] -cne $conservados[$i]) { throw "Nodo original alterado: $i" } }
$utf8=New-Object System.Text.UTF8Encoding($false)
$cambios=@{'word/document.xml'=$utf8.GetBytes($documento.OuterXml);'word/_rels/document.xml.rels'=$utf8.GetBytes($relaciones.OuterXml);'[Content_Types].xml'=$utf8.GetBytes($tipos.OuterXml)}
$temporal=Join-Path $base 'completado.docx'
$flujo=[IO.File]::Open($temporal,[IO.FileMode]::Create)
$salida=New-Object IO.Compression.ZipArchive($flujo,[IO.Compression.ZipArchiveMode]::Create)
try {
    foreach($entrada in $paquete.Entries) {
        $nueva=$salida.CreateEntry($entrada.FullName)
        $dest=$nueva.Open()
        try {
            if($cambios.ContainsKey($entrada.FullName)) { $bytes=$cambios[$entrada.FullName];$dest.Write($bytes,0,$bytes.Length) }
            else { $fuente=$entrada.Open();try{$fuente.CopyTo($dest)}finally{$fuente.Dispose()} }
        } finally { $dest.Dispose() }
    }
    foreach($nombre in $medios.Keys) { $dest=$salida.CreateEntry($nombre).Open();try{$bytes=$medios[$nombre];$dest.Write($bytes,0,$bytes.Length)}finally{$dest.Dispose()} }
} finally { $salida.Dispose();$flujo.Dispose();$paquete.Dispose() }
Copy-Item -LiteralPath $temporal -Destination $destino -Force
Write-Output "Actualizado: $destino. Nodos originales preservados: $($originales.Count)."
