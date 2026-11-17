"""Verificacion temporal de las actividades 13 a 23."""
from pathlib import Path
from unittest.mock import patch
from collections import Counter
import contextlib
import io
import runpy
import cv2
import numpy as np

root = Path("2132154_Amarrillo_N1_AF1")
cases = [
("13 - Filtro Mediana", "filtro_mediana", "Carro_mediana"),
("14 - Filtro Moda", "filtro_moda", "Carro_moda"),
("15 - Filtro Orden Rango", "filtro_orden_rango", "Carro_orden_rango"),
("16 - Umbral 2", "umbral_2", "Carro_umbral_2"),
("17 - Umbral 4", "umbral_4", "Carro_umbral_4"),
("18 - Umbral 8", "umbral_8", "Carro_umbral_8"),
("19 - Umbral 16", "umbral_16", "Carro_umbral_16"),
("20 - Umbral Varianza", "umbral_varianza", "Carro_umbral_varianza"),
("21 - Umbral Entropía", "umbral_entropia", "Carro_umbral_entropia"),
("22 - Umbral Máxima Probabilidad", "umbral_maxima_probabilidad", "Carro_umbral_maxima_probabilidad"),
("23 - Umbral Valle Global", "umbral_valle_global", "Carro_umbral_valle_global"),
]

def synthetic(path, source):
    with patch.object(cv2, "imread", return_value=source.copy()), \
         patch.object(cv2, "imencode", return_value=(True, np.array([], dtype=np.uint8))), \
         patch.object(Path, "mkdir"), patch.object(Path, "write_bytes"), \
         patch.object(Path, "write_text"), patch.object(Path, "open", return_value=io.StringIO()), \
         contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(path))

def reference_filter(im, name):
    expected=im.copy()
    for i in range(1,im.shape[0]-1):
        for j in range(1,im.shape[1]-1):
            values=im[i-1:i+2,j-1:j+2].ravel().tolist()
            if name=="filtro_mediana":
                expected[i,j]=np.median(values)
            elif name=="filtro_orden_rango":
                expected[i,j]=np.sort(values)[2]
            else:
                counts=Counter(values)
                best=max(counts.values())
                choices=[v for v,c in counts.items() if c==best]
                expected[i,j]=sorted(choices,key=lambda v:(abs(v-int(im[i,j])),v))[0]
    return expected

def entropy_reference(im):
    h=np.bincount(im.ravel(),minlength=256)
    best=-1
    threshold=int(im.min())
    for t in range(255):
        left=h[:t+1];right=h[t+1:]
        if not left.sum() or not right.sum(): continue
        a=left[left>0]/left.sum();b=right[right>0]/right.sum()
        score=-(a*np.log(a)).sum()-(b*np.log(b)).sum()
        if score>best+1e-12:
            best=score;threshold=t
    return threshold

rng=np.random.default_rng(13)
for folder,name,output in cases:
    path=root/folder/(name+".py")
    for im in [np.array([[0]],dtype=np.uint8),np.full((3,3),128,dtype=np.uint8),
               np.full((3,3),255,dtype=np.uint8),rng.integers(0,256,(7,9),dtype=np.uint8)]:
        d=synthetic(path,im)
        out=d["resultado"]
        assert out.shape==im.shape and out.dtype==np.uint8,name
        assert np.array_equal(d["imagen"],im),name
        assert not np.shares_memory(out,d["imagen"]),name
        if name.startswith("filtro"):
            assert np.array_equal(out,reference_filter(im,name)),name
        elif name in ["umbral_2","umbral_4","umbral_8","umbral_16"]:
            n=int(name.split("_")[1])
            assert np.array_equal(out,np.rint((im.astype(int)//(256//n))*255/(n-1))),name
        else:
            assert set(np.unique(out)) <= {0,255},name
            assert np.array_equal(out,np.where(im>d["umbral"],255,0)),name
            assert sum(d["histograma"])==im.size,name
            if im.min()==im.max(): assert not out.any(),name
            if name=="umbral_varianza" and im.min()!=im.max():
                threshold,_=cv2.threshold(im,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
                assert d["umbral"]==int(threshold),(name,d["umbral"],threshold)
            if name=="umbral_entropia":
                assert d["umbral"]==entropy_reference(im),(name,d["umbral"])

    if name.startswith("filtro"):
        spike=np.full((3,3),20,dtype=np.uint8);spike[1,1]=255
        d=synthetic(path,spike)
        assert d["resultado"][1,1]==20,name
        if name=="filtro_mediana":
            sample=np.array([[0,10,20],[30,100,40],[50,60,200]],dtype=np.uint8)
            d=synthetic(path,sample)
            assert d["resultado"][1,1]==40 and d["conservador"][1,1]==100
        if name=="filtro_moda":
            sample=np.array([[10,10,20],[20,15,30],[30,40,50]],dtype=np.uint8)
            assert synthetic(path,sample)["resultado"][1,1]==10
    if name in ["umbral_2","umbral_4","umbral_8","umbral_16"]:
        ramp=np.arange(256,dtype=np.uint8).reshape(16,16)
        d=synthetic(path,ramp)
        n=int(name.split("_")[1])
        assert len(np.unique(d["resultado"]))==n
        assert np.array_equal(d["resultado"],np.rint((ramp.astype(int)//(256//n))*255/(n-1)))
    if name=="umbral_maxima_probabilidad":
        sample=np.array(list(range(30,71))+list(range(186,227)),dtype=np.uint8).reshape(2,41)
        assert synthetic(path,sample)["umbral"]==128
        two=np.array([[0,255]],dtype=np.uint8)
        assert synthetic(path,two)["umbral"] in [127,128]
    if name=="umbral_valle_global":
        two=np.array([[40,200]],dtype=np.uint8)
        assert synthetic(path,two)["umbral"]==120
        flat=np.arange(256,dtype=np.uint8).reshape(16,16)
        assert synthetic(path,flat)["umbral"]==127
    print("PRUEBAS OK:",name,flush=True)

print("GENERANDO RESULTADOS REALES",flush=True)
for folder,name,output in cases:
    path=root/folder/(name+".py")
    with contextlib.redirect_stdout(io.StringIO()):
        d=runpy.run_path(str(path))
    saved=cv2.imdecode(np.frombuffer((d["salida"]/(output+".png")).read_bytes(),dtype=np.uint8),-1)
    assert np.array_equal(saved,d["resultado"]),name
    if "histograma" in d:
        assert d["histograma"]==np.bincount(d["imagen"].ravel(),minlength=256).tolist()
        report=(d["salida"]/"umbral.txt").read_text(encoding="utf-8")
        assert f"Umbral: {d['umbral']}" in report
    if name=="filtro_mediana":
        saved2=cv2.imdecode(np.frombuffer((d["salida"]/"Carro_mediana_variante_clase.png").read_bytes(),dtype=np.uint8),-1)
        assert np.array_equal(saved2,d["conservador"])
        assert np.array_equal(d["resultado"][1:-1,1:-1],cv2.medianBlur(d["imagen"],3)[1:-1,1:-1])
    print("ARCHIVO OK:",name,"T="+str(d.get("umbral","-")),flush=True)
print("TODO CORRECTO",flush=True)
