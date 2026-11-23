"""P05: vecindarios y bordes. Requiere la imagen definitiva: python p05.py imagen.png"""
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from vecindarios import segmentar,colorear


def bordes_regiones(etiquetas):
    alto,ancho=etiquetas.shape
    borde=np.zeros_like(etiquetas,dtype=bool)
    for dy,dx in [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]:
        y0,y1=max(0,-dy),min(alto,alto-dy)
        x0,x1=max(0,-dx),min(ancho,ancho-dx)
        borde[y0:y1,x0:x1]|=etiquetas[y0:y1,x0:x1]!=etiquetas[y0+dy:y1+dy,x0+dx:x1+dx]
    return np.uint8(borde)*255


def vecinos(gris,x,y):
    filas=[]
    for dy in [-1,0,1]:
        for dx in [-1,0,1]:
            xx,yy=x+dx,y+dy
            if (dx or dy) and 0<=xx<gris.shape[1] and 0<=yy<gris.shape[0]:
                filas.append(dict(x=xx,y=yy,intensidad=int(gris[yy,xx]),tipo='N4' if dx==0 or dy==0 else 'ND',
                                  diferencia=abs(int(gris[yy,xx])-int(gris[y,x]))))
    return filas


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('imagen',nargs='?',type=Path,default=Path(__file__).resolve().parent.parent/'wpt_Scarlet-Macaw_1092-47.jpg')
    parser.add_argument('--umbral',type=int,default=10)
    parser.add_argument('--x',type=int)
    parser.add_argument('--y',type=int)
    args=parser.parse_args()
    try:
        imagen=cv2.imdecode(np.frombuffer(args.imagen.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
        if imagen is None:
            raise ValueError('Imagen no valida')
        gris=cv2.cvtColor(imagen,cv2.COLOR_BGR2GRAY)
        x=gris.shape[1]//2 if args.x is None else args.x
        y=gris.shape[0]//2 if args.y is None else args.y
        if not 0<=x<gris.shape[1] or not 0<=y<gris.shape[0]:
            raise ValueError('El pixel seleccionado esta fuera de la imagen')
        etiquetas,regiones=segmentar(gris,args.umbral)
        borde=bordes_regiones(etiquetas)
        salida=Path(__file__).resolve().parent/'resultados'
        salida.mkdir(exist_ok=True)
        marcada=imagen.copy()
        marcada[borde!=0]=(0,0,255)
        for nombre,im in [('original',imagen),('grises',gris),('vecindarios',colorear(etiquetas)),('bordes_binarios',borde),('bordes_original',marcada)]:
            ok,datos=cv2.imencode('.png',im)
            if not ok:
                raise OSError('No se pudo codificar la salida')
            (salida/f'{nombre}.png').write_bytes(datos.tobytes())
        np.savez_compressed(salida/'etiquetas.npz',etiquetas=etiquetas)
        with (salida/'regiones.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f)
            w.writerow(['region','fila_semilla','columna_semilla','referencia','pixeles'])
            w.writerows(regiones)
        muestra=vecinos(gris,x,y)
        reporte=dict(imagen=args.imagen.name,ancho=gris.shape[1],alto=gris.shape[0],umbral=args.umbral,
                     regiones=len(regiones),pixeles_totales=int(gris.size),pixeles_borde=int(np.count_nonzero(borde)),
                     pixeles_no_borde=int(gris.size-np.count_nonzero(borde)),
                     porcentaje_borde=100*np.count_nonzero(borde)/gris.size,
                     pixel=dict(x=x,y=y,intensidad=int(gris[y,x]),vecinos=muestra),
                     criterio='Crecimiento 8-conexo con referencia fija de la semilla. Borde si algun vecino valido tiene otra etiqueta. No se considera borde el marco por si solo.',
                     orden='Semillas y candidatos por fila y columna. Sin redimensionar.')
        (salida/'resultados.json').write_text(json.dumps(reporte,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(reporte,ensure_ascii=False,indent=2))
    except (OSError,ValueError,cv2.error) as error:
        parser.error(str(error))


if __name__=='__main__':
    main()
