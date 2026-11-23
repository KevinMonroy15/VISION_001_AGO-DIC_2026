"""P09: esquinas, poligonos y agujeros. python p09.py [imagen]"""
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np


def guardar(ruta,imagen):
    ok,datos=cv2.imencode('.png',imagen)
    if not ok:
        raise OSError(f'No se pudo guardar {ruta}')
    ruta.write_bytes(datos.tobytes())


def tabla(ruta,filas,campos):
    with ruta.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=campos)
        w.writeheader()
        w.writerows(filas)


def analizar(imagen,umbral=100,area_min=2000,area_agujero=1000):
    gris=cv2.cvtColor(imagen,cv2.COLOR_BGR2GRAY)
    binaria=np.uint8(gris<=umbral)*255
    n,etiquetas,stats,_=cv2.connectedComponentsWithStats(binaria,connectivity=8)
    principales=np.zeros_like(binaria)
    figuras=[]
    vertices=[]
    for etiqueta in range(1,n):
        area_pixeles=int(stats[etiqueta,cv2.CC_STAT_AREA])
        if area_pixeles<area_min:
            continue
        objeto=np.uint8(etiquetas==etiqueta)*255
        principales[objeto!=0]=255
        contornos,_=cv2.findContours(objeto,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        c=max(contornos,key=cv2.contourArea)
        area=float(cv2.contourArea(c))
        perimetro=float(cv2.arcLength(c,True))
        pol=cv2.approxPolyDP(c,0.02*perimetro,True).reshape(-1,2)
        circularidad=4*np.pi*area/perimetro**2 if perimetro else 0
        lados=len(pol)
        tipo='circulo' if circularidad>=0.85 and lados>=7 else {3:'triangulo',4:'cuadrilatero',6:'hexagono'}.get(lados,'poligono aproximado')
        numero=len(figuras)+1
        figuras.append(dict(id=numero,etiqueta=etiqueta,tipo=tipo,vertices_aproximacion=lados,
                            area_pixeles=area_pixeles,area_contorno=area,perimetro=perimetro,
                            circularidad=float(circularidad),epsilon=0.02*perimetro))
        for k,(x,y) in enumerate(pol):
            vertices.append(dict(figura=numero,vertice=k+1,x=int(x),y=int(y),es_poligono=int(tipo!='circulo')))
    # Fondo 4-conexo complementa objetos 8-conexos. No se rellenan ni borran islas.
    nf,fondo,st,centros=cv2.connectedComponentsWithStats(255-binaria,connectivity=4)
    exterior=set(np.unique(np.concatenate([fondo[0],fondo[-1],fondo[:,0],fondo[:,-1]])).tolist())
    agujeros=[]
    mascara_agujeros=np.zeros_like(binaria)
    menores=0
    for k in range(1,nf):
        if k in exterior:
            continue
        area=int(st[k,cv2.CC_STAT_AREA])
        if area<area_agujero:
            menores+=1
            continue
        mascara_agujeros[fondo==k]=255
        agujeros.append(dict(id=len(agujeros)+1,area_pixeles=area,x=float(centros[k,0]),y=float(centros[k,1])))
    suave=cv2.GaussianBlur(np.float32(principales)/255,(5,5),1.2)
    respuesta=cv2.cornerHarris(suave,5,3,0.04)
    maximo=float(respuesta.max())
    candidatos=np.argwhere((respuesta==cv2.dilate(respuesta,np.ones((3,3),np.uint8))) & (respuesta>0.01*maximo)) if maximo>0 else []
    esquinas=[]
    for y,x in sorted(candidatos,key=lambda q:float(respuesta[q[0],q[1]]),reverse=True):
        if any(np.hypot(x-e['x'],y-e['y'])<8 for e in esquinas):
            continue
        esquinas.append(dict(id=len(esquinas)+1,x=int(x),y=int(y),respuesta=float(respuesta[y,x])))
    reporte=dict(ancho=imagen.shape[1],alto=imagen.shape[0],umbral=umbral,area_min_componente=area_min,
                 area_min_agujero=area_agujero,componentes_brutas=n-1,componentes_descartadas=n-1-len(figuras),
                 regiones_cerradas_menores=menores,figuras=figuras,agujeros=agujeros,esquinas_harris=esquinas,
                 poligonos=sum(f['tipo']!='circulo' for f in figuras),
                 vertices_poligonales=sum(v['es_poligono'] for v in vertices),
                 parametros=dict(harris_gaussiano=[5,5],harris_sigma=1.2,harris_block=5,harris_ksize=3,harris_k=0.04,harris_umbral_relativo=0.01,
                                 distancia_min_esquinas=8,epsilon_fraccion=0.02,circularidad_circulo=0.85,
                                 conectividad_objeto=8,conectividad_fondo=4),
                 nota='Se excluyen componentes pequenas como la marca y el trazo interior. Los agujeros se miden sobre la mascara original, conservando las islas negras. Harris cuenta esquinas interiores y exteriores; no equivale al numero de vertices geometricos.')
    return reporte,vertices,gris,binaria,principales,mascara_agujeros


def main():
    carpeta=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('imagen',nargs='?',type=Path,default=carpeta/'Poligonos.png')
    parser.add_argument('--umbral',type=int,default=100)
    parser.add_argument('--area-min',type=int,default=2000)
    parser.add_argument('--area-agujero',type=int,default=1000)
    args=parser.parse_args()
    if not 0<=args.umbral<=255 or min(args.area_min,args.area_agujero)<1:
        parser.error('Umbral 0..255 y areas positivas requeridos')
    try:
        imagen=cv2.imdecode(np.frombuffer(args.imagen.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
        if imagen is None:
            raise ValueError('Imagen no valida')
        reporte,vertices,gris,binaria,principales,huecos=analizar(imagen,args.umbral,args.area_min,args.area_agujero)
        salida=carpeta/'resultados'
        salida.mkdir(exist_ok=True)
        esquinas=imagen.copy()
        marcada=imagen.copy()
        agujeros=imagen.copy()
        agujeros[huecos!=0]=(60,190,255)
        for e in reporte['esquinas_harris']:
            cv2.circle(esquinas,(e['x'],e['y']),4,(0,0,255),1)
        for f in reporte['figuras']:
            puntos=np.array([[v['x'],v['y']] for v in vertices if v['figura']==f['id']],np.int32)
            if f['tipo']!='circulo':
                cv2.polylines(marcada,[puntos],True,(0,160,0),2)
                for x,y in puntos:
                    cv2.circle(marcada,(x,y),4,(0,0,255),-1)
            centro=tuple(np.rint(puntos.mean(axis=0)).astype(int))
            cv2.putText(marcada,f"{f['id']}: {f['tipo']}",(centro[0]-55,centro[1]),cv2.FONT_HERSHEY_SIMPLEX,0.43,(160,50,0),1,cv2.LINE_AA)
        for a in reporte['agujeros']:
            cv2.putText(agujeros,str(a['id']),(round(a['x']),round(a['y'])),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,0),2)
        for nombre,im in [('00_original',imagen),('01_grises',gris),('02_binaria',binaria),('03_figuras_principales',principales),
                          ('04_esquinas_harris',esquinas),('05_poligonos',marcada),('06_agujeros',agujeros),('07_mascara_agujeros',huecos)]:
            guardar(salida/f'{nombre}.png',im)
        tabla(salida/'figuras.csv',reporte['figuras'],list(reporte['figuras'][0]) if reporte['figuras'] else ['id'])
        tabla(salida/'vertices.csv',vertices,['figura','vertice','x','y','es_poligono'])
        tabla(salida/'agujeros.csv',reporte['agujeros'],['id','area_pixeles','x','y'])
        tabla(salida/'esquinas.csv',reporte['esquinas_harris'],['id','x','y','respuesta'])
        (salida/'resultados.json').write_text(json.dumps(reporte,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(reporte,ensure_ascii=False,indent=2))
    except (OSError,ValueError,cv2.error) as error:
        parser.error(str(error))


if __name__=='__main__':
    main()
