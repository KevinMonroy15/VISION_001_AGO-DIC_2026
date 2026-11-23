"""P08: centro por cuerda tangente y semiejes por ajuste centrado."""
import argparse
import json
import csv
from pathlib import Path
import cv2
import numpy as np


def cuerda_tangente(p,gradientes=None):
    p=np.asarray(p,float)
    if len(p)<40:
        return None
    filas=[]; valores=[]; evidencia=[]
    n=len(p)
    for i in range(0,n,max(1,n//32)):
        j=(i+n//4)%n
        direcciones=[]
        for k in (i,j):
            ventana=p[(np.arange(k-4,k+5)%n)]
            _,_,v=np.linalg.svd(ventana-ventana.mean(axis=0),full_matrices=False)
            if gradientes is None:
                direcciones.append(v[0])
            else:
                gx,gy=gradientes
                xx,yy=np.rint(p[k]).astype(int)
                tang=np.array([-gy[yy,xx],gx[yy,xx]])
                direcciones.append(tang/max(np.linalg.norm(tang),1e-9))
        u,v=direcciones
        matriz=np.column_stack((u,-v))
        if abs(np.linalg.det(matriz))<0.15:
            continue
        t=p[i]+np.linalg.solve(matriz,p[j]-p[i])[0]*u
        m=(p[i]+p[j])/2
        d=t-m
        if np.linalg.norm(d)<2:
            continue
        normal=np.array([-d[1],d[0]])/np.linalg.norm(d)
        filas.append(normal);valores.append(normal@m)
        evidencia.append(dict(p=p[i].tolist(),q=p[j].tolist(),t=t.tolist(),m=m.tolist()))
    if len(filas)<6:
        return None
    A=np.array(filas);z=np.array(valores)
    if np.linalg.cond(A)>20:
        return None
    centro=np.linalg.lstsq(A,z,rcond=None)[0]
    for _ in range(3):
        dist=np.abs(A@centro-z)
        validos=dist<=max(2,2.5*np.median(dist))
        if validos.sum()<6:
            return None
        centro=np.linalg.lstsq(A[validos],z[validos],rcond=None)[0]
    x,y=(p-centro).T
    coef=np.linalg.lstsq(np.column_stack((x*x,2*x*y,y*y)),np.ones(n),rcond=None)[0]
    Q=np.array([[coef[0],coef[1]],[coef[1],coef[2]]])
    eig,base=np.linalg.eigh(Q)
    if np.any(eig<=0):
        return None
    a,b=1/np.sqrt(eig)
    local=(p-centro)@base
    radial=np.sqrt((local[:,0]/a)**2+(local[:,1]/b)**2)
    error=float(np.mean(abs(radial-1)))
    fases=np.arctan2(local[:,1]/b,local[:,0]/a)
    cobertura=len(np.unique(np.floor((fases+np.pi)/(2*np.pi)*36).astype(int).clip(0,35)))/36
    return dict(x=float(centro[0]),y=float(centro[1]),a=float(a),b=float(b),
                angulo=float(np.degrees(np.arctan2(base[1,0],base[0,0]))%180),
                error=error,cobertura=cobertura,rectas_centro=int(validos.sum()),
                residuo_centro=float(np.mean(abs(A[validos]@centro-z[validos]))),
                coeficientes=coef.tolist(),cuerdas=evidencia)


def main():
    carpeta=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('imagen',nargs='?',type=Path,default=carpeta/'fotograma_550.png')
    args=parser.parse_args()
    im=cv2.imdecode(np.frombuffer(args.imagen.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
    if im is None:
        parser.error('Imagen no valida')
    gris=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    suave=cv2.GaussianBlur(gris,(5,5),1)
    bordes=cv2.Canny(suave,5,15)
    lineas=cv2.HoughLinesP(bordes,1,np.pi/180,80,minLineLength=150,maxLineGap=12)
    mascara=np.zeros_like(gris)
    rectas=[] if lineas is None else lineas.reshape(-1,4).tolist()
    for x1,y1,x2,y2 in rectas:
        cv2.line(mascara,(x1,y1),(x2,y2),255,3)
    sin_rectas=cv2.bitwise_and(bordes,cv2.bitwise_not(mascara))
    sin_lineas_gris=cv2.inpaint(suave,mascara,3,cv2.INPAINT_TELEA)
    reconstruida=cv2.Canny(sin_lineas_gris,5,15)
    contornos,_=cv2.findContours(reconstruida,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
    circulos=[];mc=np.zeros_like(gris)
    for c in contornos:
        if len(c)<40:
            continue
        p=c[:,0].astype(float);x,y=p.T
        cx,cy,k=np.linalg.lstsq(np.column_stack((2*x,2*y,np.ones(len(p)))),x*x+y*y,rcond=None)[0]
        r2=k+cx*cx+cy*cy
        if r2<=0:
            continue
        r=np.sqrt(r2);err=np.mean(abs(np.linalg.norm(p-[cx,cy],axis=1)-r))/r
        fase=np.arctan2(y-cy,x-cx)
        cobertura=len(np.unique(np.floor((fase+np.pi)/(2*np.pi)*36).astype(int).clip(0,35)))/36
        if 8<=r<=60 and err<0.035 and cobertura>=0.85:
            cv2.drawContours(mc,[c],-1,255,3)
            if not any(np.hypot(cx-v['x'],cy-v['y'])<5 and abs(r-v['r'])<4 for v in circulos):
                circulos.append(dict(x=float(cx),y=float(cy),r=float(r),error=float(err)))
    limpio=cv2.bitwise_and(reconstruida,cv2.bitwise_not(mc))
    contornos,_=cv2.findContours(limpio,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
    aceptados=[];rechazados=[]
    gradientes=(cv2.Sobel(sin_lineas_gris,cv2.CV_64F,1,0),cv2.Sobel(sin_lineas_gris,cv2.CV_64F,0,1))
    for idx,c in enumerate(contornos):
        e=cuerda_tangente(c[:,0],gradientes)
        if e is None or not(10<=e['a']<=100 and 6<=e['b'] and 0.25<=e['b']/e['a']<=0.90 and e['error']<=0.08 and e['cobertura']>=0.75 and e['residuo_centro']<=3):
            rechazados.append(dict(contorno=idx,puntos=len(c),motivo='Sin geometria estable o fuera de limites de tamano, razon de ejes, error, cobertura o residuo'))
            continue
        if any(np.hypot(e['x']-q['x'],e['y']-q['y'])<6 and abs(e['a']-q['a'])<5 and abs(e['b']-q['b'])<4 for q in aceptados):
            continue
        e['id']=len(aceptados)+1;aceptados.append(e)
    marcada=im.copy()
    for e in aceptados:
        centro=(round(e['x']),round(e['y']))
        cv2.ellipse(marcada,centro,(round(e['a']),round(e['b'])),e['angulo'],0,360,(0,0,255),2)
        cv2.putText(marcada,str(e['id']),centro,cv2.FONT_HERSHEY_SIMPLEX,0.4,(255,255,255),1)
    salida=carpeta/'resultados';salida.mkdir(exist_ok=True)
    for nombre,img in [('original',im),('grises',gris),('bordes',bordes),('sin_rectas',sin_rectas),('reconstruida',reconstruida),('sin_rectas_circulos',limpio),('elipses',marcada)]:
        ok,datos=cv2.imencode('.png',img)
        if not ok: raise OSError(nombre)
        (salida/f'{nombre}.png').write_bytes(datos.tobytes())
    reporte=dict(ancho=im.shape[1],alto=im.shape[0],rectas=rectas,circulos=circulos,elipses=aceptados,rechazados=rechazados,
                 parametros=dict(gauss=[5,5,1],canny=[5,15],hough=[1,1,80,150,12],grosor_retiro=3,interpolacion_lineas_radio=3,
                                 radio_circulo=[8,60],error_circulo=0.035,cobertura_circulo=0.85,
                                 semieje_mayor=[10,100],semieje_menor_min=6,razon_ejes=[0.25,0.90],error_max=0.08,cobertura_min=0.75,residuo_centro_max=3),
                 pixeles_borde=int(np.count_nonzero(bordes)),pixeles_restantes=int(np.count_nonzero(limpio)))
    (salida/'resultados.json').write_text(json.dumps(reporte,ensure_ascii=False,indent=2),encoding='utf8')
    campos=['id','x','y','a','b','angulo','error','cobertura','rectas_centro','residuo_centro']
    with (salida/'elipses.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=campos,extrasaction='ignore');w.writeheader();w.writerows(aceptados)
    print(f'Rectas: {len(rectas)}; circulos: {len(circulos)}; elipses: {len(aceptados)}')


if __name__=='__main__':
    main()





