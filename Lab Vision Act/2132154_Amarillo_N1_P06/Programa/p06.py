"""P06: deteccion de rectas con RANSAC y Hough en todas las imagenes de IMG."""
import argparse
import csv
import hashlib
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
from algoritmos import ransac, hough, cobertura

CARPETA = Path(__file__).resolve().parent


def leer(ruta):
    imagen = cv2.imdecode(np.frombuffer(ruta.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if imagen is None:
        raise ValueError(f'Imagen no valida: {ruta.name}')
    return imagen


def png(ruta, imagen):
    correcto, datos = cv2.imencode('.png', imagen)
    if not correcto:
        raise OSError(f'No se pudo codificar {ruta}')
    ruta.write_bytes(datos.tobytes())


def json_archivo(ruta, datos):
    ruta.write_text(json.dumps(datos, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def csv_archivo(ruta, filas, campos=None):
    campos = campos or (list(filas[0]) if filas else ['id'])
    with ruta.open('w', newline='', encoding='utf-8-sig') as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=campos)
        escritor.writeheader()
        escritor.writerows(filas)


def preparar(original, args):
    h, w = original.shape[:2]
    escala = min(1.0, args.max_lado / max(h, w))
    imagen = cv2.resize(original, (round(w*escala), round(h*escala)), interpolation=cv2.INTER_AREA) if escala < 1 else original.copy()
    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    contraste = cv2.createCLAHE(clipLimit=2, tileGridSize=(8,8)).apply(gris) if args.clahe else gris.copy()
    filtrada = cv2.GaussianBlur(contraste, (5,5), 1.2)
    brutos = cv2.Canny(filtrada, args.canny_bajo, args.canny_alto, L2gradient=True)
    # Las capturas incluyen bandas laterales. Se excluyen sus limites artificiales.
    margen = round(imagen.shape[1]*args.margen_lateral)
    zona = np.zeros_like(gris)
    zona[3:-3, margen:imagen.shape[1]-margen] = 255
    bordes = cv2.bitwise_and(brutos, zona)
    y,x = np.nonzero(bordes)
    puntos = np.column_stack([x,y]).astype(float)
    return imagen, gris, contraste, filtrada, brutos, zona, bordes, puntos


def dibujar(imagen, lineas, sx=1.0, sy=1.0):
    vista = imagen.copy()
    grosor = max(1, round(1.5/sx))
    for l in lineas:
        a = (round(l['x1']/sx), round(l['y1']/sy))
        b = (round(l['x2']/sx), round(l['y2']/sy))
        color = tuple(int(v) for v in cv2.cvtColor(np.uint8([[[l['id']*37 % 180, 180, 255]]]), cv2.COLOR_HSV2BGR)[0,0])
        cv2.line(vista, a, b, (0,0,0), grosor+2, cv2.LINE_AA)
        cv2.line(vista, a, b, color, grosor, cv2.LINE_AA)
        cv2.putText(vista, str(l['id']), a, cv2.FONT_HERSHEY_SIMPLEX, 0.4/sx, (0,0,0), grosor+2, cv2.LINE_AA)
        cv2.putText(vista, str(l['id']), a, cv2.FONT_HERSHEY_SIMPLEX, 0.4/sx, color, max(1,grosor-1), cv2.LINE_AA)
    return vista


def panel(imagen, titulo, ancho=640):
    alto = round(imagen.shape[0]*ancho/imagen.shape[1])
    mini = cv2.resize(imagen, (ancho,alto), interpolation=cv2.INTER_AREA)
    if mini.ndim == 2:
        mini = cv2.cvtColor(mini, cv2.COLOR_GRAY2BGR)
    barra = np.full((34, ancho, 3), 28, np.uint8)
    cv2.putText(barra, titulo, (12,23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245,245,245), 1, cv2.LINE_AA)
    return np.vstack([barra,mini])


def exportar_metodo(salida, nombre, lineas, segundos, puntos, original, imagen, borde, p):
    sx,sy = imagen.shape[1]/original.shape[1], imagen.shape[0]/original.shape[0]
    distancia, cercana, cubierta = cobertura(puntos, lineas, p['distancia'])
    filas = []
    for l in lineas:
        fila = {k:v for k,v in l.items() if k != 'indices'}
        fila.update(x1_original=l['x1']/sx, y1_original=l['y1']/sy,
                    x2_original=l['x2']/sx, y2_original=l['y2']/sy)
        filas.append(fila)
    csv_archivo(salida/f'{nombre}_segmentos.csv', filas)
    medidas = [dict(id=i, x=int(x), y=int(y), segmento_cercano=int(cercana[i]),
                    distancia_segmento=float(distancia[i]) if np.isfinite(distancia[i]) else '',
                    cubierto=int(cubierta[i])) for i,(x,y) in enumerate(puntos)]
    csv_archivo(salida/f'{nombre}_puntos.csv', medidas, ['id','x','y','segmento_cercano','distancia_segmento','cubierto'])
    residuos = []
    for l in lineas:
        for indice in l['indices']:
            x,y = puntos[indice]
            residuo = l['A']*x+l['B']*y+l['C']
            residuos.append(dict(segmento=l['id'], punto=indice, x=x, y=y, Ax=l['A']*x,
                                 By=l['B']*y, C=l['C'], residuo_firmado=residuo,
                                 distancia=abs(residuo), cuadrado=residuo**2))
    csv_archivo(salida/f'{nombre}_calculos_inliers.csv', residuos,
                ['segmento','punto','x','y','Ax','By','C','residuo_firmado','distancia','cuadrado'])
    png(salida/f'{nombre}_original.png', dibujar(original, lineas, sx, sy))
    png(salida/f'{nombre}_binaria.png', dibujar(cv2.cvtColor(borde,cv2.COLOR_GRAY2BGR), lineas))
    vista = (imagen*0.4).astype(np.uint8)
    for (x,y), dentro in zip(puntos.astype(int), cubierta):
        vista[y,x] = (60,230,70) if dentro else (40,40,255)
    png(salida/f'{nombre}_cobertura.png', vista)
    no_cubiertos = np.zeros_like(borde)
    q = puntos[~cubierta].astype(int)
    no_cubiertos[q[:,1],q[:,0]] = 255
    png(salida/f'{nombre}_bordes_no_cubiertos.png', no_cubiertos)
    numero, etiquetas, cajas, centroides = cv2.connectedComponentsWithStats(no_cubiertos)
    csv_archivo(salida/f'{nombre}_zonas_no_cubiertas.csv', [dict(id=i, x=int(cajas[i,0]),
         y=int(cajas[i,1]), ancho=int(cajas[i,2]), alto=int(cajas[i,3]), pixeles=int(cajas[i,4])) for i in range(1,numero)])
    return dict(segmentos=len(lineas), segundos=segundos, puntos_cubiertos=int(cubierta.sum()),
                puntos_no_cubiertos=int((~cubierta).sum()),
                cobertura_porcentaje=100*float(cubierta.mean()) if len(puntos) else 0.0,
                alcanzo_limite_segmentos=len(lineas) >= p['max_lineas'], lineas=lineas)


def procesar(ruta, salida, args, p):
    salida.mkdir()
    original = leer(ruta)
    imagen,gris,contraste,filtrada,brutos,zona,bordes,puntos = preparar(original,args)
    for nombre, im in [('00_original',original),('01_procesada',imagen),('02_grises',gris),
                      ('03_contraste',contraste),('04_filtrada',filtrada),('05_bordes_brutos',brutos),
                      ('06_zona_analizada',zona),('07_bordes_binarios',bordes)]:
        png(salida/f'{nombre}.png', im)
    csv_archivo(salida/'puntos_borde.csv', [dict(id=i,x=int(x),y=int(y)) for i,(x,y) in enumerate(puntos)], ['id','x','y'])
    r,hipotesis,tr = ransac(puntos,p)
    h,acumulador,picos,th = hough(puntos,bordes.shape,p)
    csv_archivo(salida/'ransac_hipotesis.csv',hipotesis)
    csv_archivo(salida/'hough_picos.csv',picos)
    diagonal = acumulador.shape[0]//2
    np.savez_compressed(salida/'hough_acumulador.npz', votos=acumulador,
                        rho=np.arange(-diagonal,diagonal+1), theta_grados=np.arange(180))
    vista = np.log1p(acumulador.astype(float))
    vista = (vista*255/max(1,vista.max())).astype(np.uint8)
    png(salida/'hough_acumulador.png',cv2.applyColorMap(vista,cv2.COLORMAP_INFERNO))
    resultados = {}
    for nombre,lineas,segundos in [('ransac',r,tr),('hough',h,th)]:
        resultados[nombre] = exportar_metodo(salida,nombre,lineas,segundos,puntos,original,imagen,bordes,p)
    cv2.setRNGSeed(p['semilla'])
    inicio = time.perf_counter()
    hp = cv2.HoughLinesP(bordes,1,np.pi/180,p['votos'],minLineLength=p['longitud'],maxLineGap=p['salto'])
    tiempo_hp = time.perf_counter()-inicio
    referencia = [] if hp is None else [dict(id=i+1,x1=int(a),y1=int(b),x2=int(c),y2=int(d),
                       longitud=float(np.hypot(c-a,d-b))) for i,(a,b,c,d) in enumerate(hp.reshape(-1,4))]
    csv_archivo(salida/'hough_opencv_referencia.csv', referencia)
    png(salida/'hough_opencv_referencia.png',dibujar(imagen,referencia))
    comparacion = np.vstack([np.hstack([panel(imagen,ruta.name+' | Original'),panel(bordes,'Bordes comunes')]),
                             np.hstack([panel(dibujar(imagen,r),f'RANSAC | {len(r)} segmentos'),
                                        panel(dibujar(imagen,h),f'Hough | {len(h)} segmentos')])])
    png(salida/'comparacion.png',comparacion)
    sx,sy = imagen.shape[1]/original.shape[1],imagen.shape[0]/original.shape[0]
    parametros = dict(**p, canny=[args.canny_bajo,args.canny_alto], gaussiano=[5,5], sigma=1.2,
                      clahe=dict(activado=args.clahe,clip_limit=2,tile_grid=[8,8]),
                      max_lado=args.max_lado, margen_lateral_fraccion=args.margen_lateral,
                      margen_vertical_pixeles=3,rho_resolucion=1,theta_resolucion_grados=1,
                      nms_rho=4,nms_theta=2,muestreo='Ninguno despues del redimensionamiento',
                      zona_x_incluida=[round(imagen.shape[1]*args.margen_lateral), imagen.shape[1]-round(imagen.shape[1]*args.margen_lateral)-1])
    json_archivo(salida/'parametros.json',parametros)
    reporte = dict(imagen=ruta.name,sha256_imagen=hashlib.sha256(ruta.read_bytes()).hexdigest(),
        dimensiones_originales=[original.shape[1],original.shape[0]],
        dimensiones_procesadas=[imagen.shape[1],imagen.shape[0]], escala_x=sx,escala_y=sy,
        pixeles_totales=int(bordes.size),pixeles_borde=len(puntos),pixeles_no_borde=int(bordes.size-len(puntos)),
        porcentaje_borde=100*len(puntos)/bordes.size,pixeles_zona=int(np.count_nonzero(zona)),
        bordes_excluidos_por_marco=int(np.count_nonzero(brutos)-len(puntos)),
        sha256_puntos_comunes=hashlib.sha256(puntos.tobytes()).hexdigest(),
        coordenadas='x=columna, y=fila, base cero, imagen procesada. Extremos originales: x/escala_x, y/escala_y.',
        resultados=resultados,hough_opencv=dict(segmentos=len(referencia),segundos=tiempo_hp),
        versiones=dict(opencv=cv2.__version__,numpy=np.__version__),
        limitaciones=['Las curvas y texturas no son necesariamente rectas.',
          'El bajo contraste, desenfoque y ruido pueden omitir o fragmentar lineas.',
          'Cobertura de bordes no equivale a precision, recall o F1; no hay anotacion de referencia.',
          'RANSAC es aleatorio reproducible con semilla fija y busqueda limitada.',
          'Los bordes de las bandas laterales y tres filas superiores/inferiores se excluyen de la deteccion.',
          'No se fuerzan detecciones ni se completan trazos manualmente.'])
    json_archivo(salida/'resultados.json',reporte)
    return reporte


def escribir_informe(lote, reportes, errores):
    filas = []
    for reporte in reportes:
        for nombre,resultado in reporte['resultados'].items():
            filas.append(dict(imagen=reporte['imagen'],metodo=nombre,puntos_borde=reporte['pixeles_borde'],
                 **{k:v for k,v in resultado.items() if k != 'lineas'}))
    csv_archivo(lote/'resumen.csv',filas)
    vistos,duplicados = {},[]
    for r in reportes:
        digest = r['sha256_imagen']
        if digest in vistos:
            duplicados.append([vistos[digest],r['imagen']])
        else:
            vistos[digest]=r['imagen']
    json_archivo(lote/'resumen.json',dict(imagenes_procesadas=len(reportes),errores=errores,
                  duplicados_exactos=duplicados,resultados=filas,
                  sha256_codigo={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [CARPETA/'p06.py',CARPETA/'algoritmos.py']}))
    texto = ['P06 - RESULTADOS REALES DEL LOTE', '',
      'Se analizaron todas las imagenes de IMG, sin segmentacion de animales.',
      'Grises -> CLAHE opcional -> gaussiano -> Canny -> exclusion de marco -> puntos comunes.',
      'La imagen original se conserva. parametros.json registra reduccion, contraste, Canny y zona analizada.',
      'RANSAC y Hough reciben exactamente los mismos puntos, sin submuestreo adicional.',
      'Los parametros son comunes al lote; no se cambian para producir un conteo deseado.', '',
      'Imagen | Bordes | RANSAC | Hough | Cobertura RANSAC % | Cobertura Hough %']
    for rep in reportes:
        r,h=rep['resultados']['ransac'],rep['resultados']['hough']
        texto.append(f"{rep['imagen']} | {rep['pixeles_borde']} | {r['segmentos']} | {h['segmentos']} | {r['cobertura_porcentaje']:.3f} | {h['cobertura_porcentaje']:.3f}")
    texto += ['', 'Duplicados exactos (ambos archivos se procesaron): '+str(duplicados),
      'Errores de archivos: '+str(errores), '', 'CALCULOS REPRODUCIBLES',
      'RANSAC: n=(-dy,dx)/sqrt(dx^2+dy^2), rho=n dot p1; Ax+By+C=0 con C=-rho.',
      'Se ensayan parejas de puntos, se separan discontinuidades y se selecciona mayor soporte.',
      'Refinamiento por SVD; solo se retiran los inliers del segmento aceptado.',
      'Normalizacion: A^2+B^2=1. Distancia perpendicular=abs(Ax+By+C).',
      'Longitud=sqrt((x2-x1)^2+(y2-y1)^2). Error medio=sum(d)/n. RMSE=sqrt(sum(d^2)/n).',
      'Soporte=100*inliers/puntos_evaluados. El denominador de RANSAC disminuye en cada ronda.',
      'Hough: rho=x*cos(theta)+y*sin(theta), redondeado a entero; theta=0..179 grados.',
      'Se guarda el acumulador entero y sus ejes en NPZ; la imagen usa log(1+votos).',
      'Votos del pico: recta cuantizada completa. Inliers: soporte del segmento finito.',
      'HoughLinesP es referencia adicional; sus votos internos no estan disponibles.',
      'Cada *_calculos_inliers.csv permite verificar Ax, By, C, distancia y cuadrado por punto.',
      'Cada *_segmentos.csv contiene extremos, angulos, longitud, soporte y errores reales.',
      'ransac_hipotesis.csv conserva las parejas y consensos; hough_picos.csv conserva los picos examinados.',
      'Cobertura=100*puntos a distancia <= tolerancia de un segmento finito / total de puntos.',
      '', 'LIMITACIONES Y ZONAS NO DETECTADAS',
      'En *_cobertura.png: verde=cubierto, rojo=no cubierto. Los CSV *_puntos incluyen cada distancia.',
      '*_zonas_no_cubiertas.csv registra las cajas de componentes de bordes restantes.',
      'Los bordes que Canny no detecto tampoco entran al denominador de cobertura.',
      'No se puede medir cuantos segmentos verdaderos faltaron sin anotacion manual independiente.',
      'Una curva puede producir aproximaciones cortas. Mas lineas no implica mayor exactitud.',
      'Las capturas oscuras y borrosas dificultan deteccion. CLAHE tambien puede amplificar ruido.',
      'Al alcanzar max-lineas, la busqueda se detiene aunque puedan existir mas segmentos.',
      'Los tiempos son mediciones locales de cada ejecucion, no una comparacion de hardware.',
      'La resolucion procesada y el margen lateral son decisiones explicitas y configurables.',
      '', 'EVIDENCIAS',
      'Por imagen: etapas PNG, comparacion.png, overlays originales y binarios, cobertura, CSV, NPZ y JSON.',
      'resumen.csv compara imagenes y metodos. No mezclar este lote con la version archivada de la vaca.']
    (lote/'DATOS_INFORME.txt').write_text('\n'.join(texto)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__, epilog='Dependencias: python -m pip install numpy opencv-python. Ejecutar sin argumentos procesa IMG completa.')
    parser.add_argument('--entrada',type=Path,default=CARPETA/'IMG',help='Carpeta de imagenes o una imagen')
    parser.add_argument('--max-lado',type=int,default=1280)
    parser.add_argument('--margen-lateral',type=float,default=0.104,help='Fraccion excluida en cada lateral; 0 analiza todo el ancho')
    parser.add_argument('--clahe',action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument('--canny-bajo',type=float,default=40)
    parser.add_argument('--canny-alto',type=float,default=100)
    parser.add_argument('--distancia',type=float,default=1.5)
    parser.add_argument('--longitud',type=float,default=40)
    parser.add_argument('--salto',type=float,default=4)
    parser.add_argument('--min-inliers',type=int,default=30)
    parser.add_argument('--max-lineas',type=int,default=30)
    parser.add_argument('--iteraciones',type=int,default=800)
    parser.add_argument('--semilla',type=int,default=42)
    parser.add_argument('--votos',type=int,default=40)
    args=parser.parse_args()
    p={nombre:getattr(args,nombre) for nombre in ['distancia','longitud','salto','min_inliers','max_lineas','iteraciones','semilla','votos']}
    p['max_picos']=500
    if (not all(np.isfinite(v) for v in [*p.values(),args.margen_lateral,args.canny_bajo,args.canny_alto])
        or any(v<=0 for k,v in p.items() if k!='semilla') or args.semilla<0 or args.min_inliers<2
        or args.max_lado<32 or not 0<=args.margen_lateral<0.45 or not 0<=args.canny_bajo<args.canny_alto):
        parser.error('Parametros fuera de rango: valores positivos, semilla >=0 y Canny bajo < alto')
    if not args.entrada.exists():
        parser.error(f'No existe: {args.entrada}')
    rutas=list(args.entrada.iterdir()) if args.entrada.is_dir() else [args.entrada]
    rutas=[ruta for ruta in rutas if ruta.is_file() and ruta.suffix.lower() in {'.png','.jpg','.jpeg','.bmp'}]
    rutas.sort(key=lambda ruta: [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)',ruta.name)])
    if not rutas:
        parser.error('No se encontraron imagenes compatibles')
    raiz=CARPETA/'resultados'
    raiz.mkdir(exist_ok=True)
    numero=1
    while (raiz/f'lote_{numero:03d}').exists():
        numero+=1
    lote=raiz/f'lote_{numero:03d}'
    lote.mkdir()
    reportes,errores=[],[]
    for i,ruta in enumerate(rutas,1):
        print(f'[{i}/{len(rutas)}] {ruta.name}',flush=True)
        try:
            reporte=procesar(ruta,lote/f'{i:02d}_{ruta.stem}',args,p)
            reportes.append(reporte)
            print('  '+', '.join(f"{k}: {v['segmentos']}" for k,v in reporte['resultados'].items()),flush=True)
        except (OSError,ValueError,cv2.error) as error:
            errores.append(dict(imagen=ruta.name,error=str(error)))
            print(f'  ERROR: {error}',flush=True)
    escribir_informe(lote,reportes,errores)
    print(f'Resultados: {lote.resolve()}')
    if errores:
        raise SystemExit(1)


if __name__=='__main__':
    main()
