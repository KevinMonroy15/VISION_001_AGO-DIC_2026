"""P06: silueta visible de la vaca y comparacion reproducible RANSAC/Hough."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
from algoritmos import ransac, hough, cobertura, arcos_no_cubiertos
from segmentacion import POLIGONO, COLA, HUECO_PATAS, segmentar, silueta_exterior, editar, vista_editor

CARPETA = Path(__file__).resolve().parent


def leer(ruta, modo=cv2.IMREAD_COLOR):
    imagen = cv2.imdecode(np.frombuffer(Path(ruta).read_bytes(), np.uint8), modo)
    if imagen is None:
        raise ValueError(f'No se pudo leer la imagen: {ruta}')
    return imagen


def png(ruta, imagen):
    correcto, datos = cv2.imencode('.png', imagen)
    if not correcto:
        raise OSError(f'No se pudo guardar {ruta}')
    ruta.write_bytes(datos.tobytes())


def json_archivo(ruta, datos):
    ruta.write_text(json.dumps(datos, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def csv_archivo(ruta, filas, campos=None):
    with ruta.open('w', encoding='utf-8-sig', newline='') as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=campos or list(filas[0]) if filas else campos or ['id'])
        escritor.writeheader()
        escritor.writerows(filas)


def dibujar(imagen, lineas):
    vista = imagen.copy()
    for l in lineas:
        color = tuple(int(c) for c in cv2.cvtColor(np.uint8([[[l['id']*37 % 180, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])
        a, b = (round(l['x1']), round(l['y1'])), (round(l['x2']), round(l['y2']))
        cv2.line(vista, a, b, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.line(vista, a, b, color, 2, cv2.LINE_AA)
        cv2.putText(vista, str(l['id']), a, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vista, str(l['id']), a, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return vista


def ejecutar(args):
    imagen = leer(args.imagen)
    p = dict(distancia=args.distancia, salto=args.salto, longitud=args.longitud,
             min_inliers=args.min_inliers, max_lineas=args.max_lineas,
             iteraciones=args.iteraciones, semilla=args.semilla, votos=args.votos, max_picos=500)
    if min(p.values()) <= 0 or p['min_inliers'] < 2:
        raise ValueError('Los parametros deben ser positivos y min-inliers debe ser al menos 2')
    raiz = CARPETA / 'resultados'
    raiz.mkdir(exist_ok=True)
    numero = 1
    while (raiz / f'ejecucion_{numero:03d}').exists():
        numero += 1
    salida = raiz / f'ejecucion_{numero:03d}'
    salida.mkdir()
    png(salida / '00_original.png', imagen)
    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    suave = cv2.GaussianBlur(gris, (5, 5), 1.2)
    png(salida / '01_grises.png', gris)
    png(salida / '02_filtrada.png', suave)
    # Referencia visual: Canny de la foto NO entra a RANSAC ni Hough.
    png(salida / '03_canny_fotografia_referencia.png', cv2.Canny(suave, 80, 160, L2gradient=True))
    inicio = time.perf_counter()
    if args.mascara:
        cruda = leer(args.mascara, cv2.IMREAD_GRAYSCALE)
        if cruda.shape != imagen.shape[:2]:
            raise ValueError('La mascara y la imagen deben tener las mismas dimensiones')
        if not np.isin(cruda, [0, 255]).all():
            raise ValueError('La mascara importada debe tener solo valores 0 y 255')
        procedencia = dict(metodo='Mascara importada', archivo=str(args.mascara),
                           sha256=hashlib.sha256(Path(args.mascara).read_bytes()).hexdigest())
    else:
        inicial, etiquetas, cruda = segmentar(imagen)
        png(salida / '04_inicializacion_manual.png', inicial)
        np.save(salida / 'etiquetas_grabcut.npy', etiquetas)
        procedencia = dict(metodo='GrabCut inicializado mediante poligono manual aproximado',
                           poligono=POLIGONO, semilla_cola=COLA, semilla_fondo_entre_patas=HUECO_PATAS,
                           banda_incierta_radio=8, kernel_eliptico=[17,17],
                           iteraciones=5, semilla=42,
                           advertencia='La segmentacion es semiautomatica; no constituye una verdad de referencia independiente.')
    png(salida / '05_segmentacion_antes_correccion.png', cruda)
    trazos = []
    if args.editar:
        corregida, trazos = editar(imagen, cruda)
    else:
        corregida = cruda.copy()
    png(salida / '06_mascara_corregida.png', corregida)
    mascara, contorno, limpieza = silueta_exterior(corregida)
    tiempo_segmentacion = time.perf_counter()-inicio
    puntos = contorno.astype(float)
    borde = np.zeros_like(mascara)
    borde[contorno[:, 1], contorno[:, 0]] = 255
    png(salida / '07_silueta_binaria.png', mascara)
    png(salida / '08_contorno_exterior.png', borde)
    png(salida / '09_vaca_segmentada.png', cv2.bitwise_and(imagen, imagen, mask=mascara))
    png(salida / '10_revision_segmentacion.png', vista_editor(imagen, mascara, 8))
    csv_archivo(salida / 'puntos_contorno.csv', [dict(id=i, x=int(x), y=int(y)) for i, (x,y) in enumerate(puntos)])
    json_archivo(salida / 'segmentacion.json', dict(**procedencia, trazos=trazos, limpieza=limpieza,
                  pixeles_corregidos=int(np.count_nonzero(corregida != cruda)),
                  criterio='Se conserva el mayor componente con huecos anatomicos. Se extrae solo su contorno exterior. No se reconstruyen partes ocultas.',
                  tiempo_segundos_incluye_edicion=tiempo_segmentacion))
    json_archivo(salida / 'parametros.json', dict(**p, rho_resolucion=1, theta_resolucion_grados=1,
                  nms_rho=4, nms_theta=2, muestreo_puntos='Ninguno: todos los puntos del contorno',
                  preprocesamiento_referencia=dict(gaussiano=[5,5], sigma=1.2, canny=[80,160]),
                  contorno='RETR_EXTERNAL + CHAIN_APPROX_NONE; mismo arreglo para ambos metodos'))
    print(f'Silueta: {len(puntos)} puntos de contorno. Ejecutando RANSAC...', flush=True)
    lineas_r, hipotesis, tiempo_r = ransac(puntos, p)
    print('Ejecutando acumulador Hough...', flush=True)
    lineas_h, acumulador, picos, tiempo_h = hough(puntos, mascara.shape, p)
    np.savez_compressed(salida / 'acumulador_hough.npz', votos=acumulador,
                        rho=np.arange(-(acumulador.shape[0]//2), acumulador.shape[0]//2+1), theta_grados=np.arange(180))
    vista = np.log1p(acumulador.astype(float))
    vista = (255*vista/max(1, vista.max())).astype(np.uint8)
    png(salida / 'hough_acumulador.png', cv2.applyColorMap(vista, cv2.COLORMAP_INFERNO))
    csv_archivo(salida / 'ransac_hipotesis.csv', hipotesis)
    csv_archivo(salida / 'hough_picos.csv', picos)
    resumen = {}
    for nombre, lineas, segundos in [('ransac', lineas_r, tiempo_r), ('hough', lineas_h, tiempo_h)]:
        distancia, cercana, cubierta = cobertura(puntos, lineas, p['distancia'])
        arcos = arcos_no_cubiertos(puntos, cubierta)
        csv_archivo(salida / f'{nombre}_segmentos.csv', [{k:v for k,v in l.items() if k != 'indices'} for l in lineas])
        csv_archivo(salida / f'{nombre}_arcos_no_detectados.csv', arcos)
        csv_archivo(salida / f'{nombre}_puntos.csv', [dict(id=i, x=int(x), y=int(y),
                      segmento_cercano=int(cercana[i]), distancia_segmento=float(distancia[i]) if np.isfinite(distancia[i]) else '',
                      cubierto=int(cubierta[i])) for i,(x,y) in enumerate(puntos)])
        # Cada residuo permite reconstruir el error, la media y el RMSE publicados.
        residuos = []
        for l in lineas:
            for indice in l['indices']:
                x,y = puntos[indice]
                firmado = l['A']*x+l['B']*y+l['C']
                residuos.append(dict(segmento=l['id'], punto=indice, x=x, y=y,
                                     Ax=l['A']*x, By=l['B']*y, C=l['C'],
                                     residuo_firmado=firmado, distancia=abs(firmado), cuadrado=firmado**2))
        csv_archivo(salida / f'{nombre}_calculos_inliers.csv', residuos)
        png(salida / f'{nombre}_original.png', dibujar(imagen, lineas))
        png(salida / f'{nombre}_silueta.png', dibujar(cv2.cvtColor(mascara, cv2.COLOR_GRAY2BGR), lineas))
        evidencia = (imagen*0.5).astype(np.uint8)
        for (x,y), cubierta_i in zip(contorno, cubierta):
            cv2.circle(evidencia, (int(x), int(y)), 1, (50,230,70) if cubierta_i else (40,40,255), -1)
        png(salida / f'{nombre}_cobertura.png', evidencia)
        resumen[nombre] = dict(segmentos=len(lineas), segundos=segundos, puntos_cubiertos=int(cubierta.sum()),
                               puntos_no_cubiertos=int((~cubierta).sum()), cobertura_porcentaje=100*float(cubierta.mean()),
                               arcos_no_cubiertos=len(arcos), lineas=lineas)
    # Referencia adicional; los votos internos de HoughLinesP no estan disponibles.
    cv2.setRNGSeed(p['semilla'])
    inicio = time.perf_counter()
    hp = cv2.HoughLinesP(borde, 1, np.pi/180, p['votos'], minLineLength=p['longitud'], maxLineGap=p['salto'])
    segundos_hp = time.perf_counter()-inicio
    referencia = [] if hp is None else [dict(id=i+1, x1=int(a),y1=int(b),x2=int(c),y2=int(d),
                    longitud=float(np.hypot(c-a,d-b))) for i,(a,b,c,d) in enumerate(hp.reshape(-1,4))]
    csv_archivo(salida / 'hough_opencv_referencia.csv', referencia)
    png(salida / 'hough_opencv_referencia.png', dibujar(imagen, referencia))
    reporte = dict(imagen=args.imagen.name, sha256_imagen=hashlib.sha256(args.imagen.read_bytes()).hexdigest(),
                   ancho=imagen.shape[1], alto=imagen.shape[0], pixeles_totales=int(mascara.size),
                   pixeles_silueta=int(np.count_nonzero(mascara)), pixeles_borde=len(puntos),
                   pixeles_no_borde=int(mascara.size-len(puntos)), porcentaje_borde=100*len(puntos)/mascara.size,
                   sha256_puntos=hashlib.sha256(puntos.tobytes()).hexdigest(),
                   coordenadas='Pixeles originales, sin redimensionar. x=columna, y=fila; origen superior izquierdo, base cero.',
                   resultados=resumen, hough_opencv=dict(segmentos=len(referencia), segundos=segundos_hp),
                   versiones=dict(opencv=cv2.__version__, numpy=np.__version__),
                   limitaciones=['La cobertura es proximidad geometrica al contorno segmentado, no exactitud ni recall.',
                     'Sin verdad de referencia independiente no se calculan precision, recall ni F1.',
                     'La anatomia oculta por superposicion y el pasto no puede recuperarse a partir de esta vista.',
                     'Cabeza, hocico, vientre y articulaciones son curvos; las rectas solo aproximan tramos.',
                     'La inicializacion manual condiciona GrabCut y puede introducir error en la silueta.',
                     'Los accesorios exteriores (parte colgante del collar) se excluyen de la anotacion anatomica.',
                     'Longitud, tolerancia, votos y limites de busqueda pueden dejar segmentos sin detectar.'])
    json_archivo(salida / 'resultados.json', reporte)
    informe(salida, reporte, p)
    print(json.dumps({k:{a:b for a,b in v.items() if a != 'lineas'} for k,v in resumen.items()}, indent=2))
    print(f'Evidencias: {salida.resolve()}')
    return salida


def informe(salida, reporte, parametros):
    r,h = reporte['resultados']['ransac'], reporte['resultados']['hough']
    texto = f'''PRACTICA 06 - DATOS REALES DE LA EJECUCION

Imagen: {reporte['imagen']}, {reporte['ancho']} x {reporte['alto']} pixeles.
Silueta: {reporte['pixeles_silueta']} pixeles. Contorno: {reporte['pixeles_borde']}.
No borde: {reporte['pixeles_no_borde']}. Porcentaje de borde: {reporte['porcentaje_borde']:.6f}%.
No se redujo la resolucion ni se muestrearon los puntos.

Procedimiento: inicializacion manual de GrabCut (o mascara importada), correccion
opcional por pincel y mayor componente conservando huecos anatomicos. Canny de la foto
se conserva como referencia y no alimenta a los detectores: contiene pasto,
horizonte y manchas internas. Los dos metodos reciben el mismo contorno exterior.
La correccion de mascara antecede a la deteccion; no se dibujan lineas a mano.

PARAMETROS
{json.dumps(parametros, indent=2)}
Hough: rho de 1 px, theta de 1 grado en [0,180); supresion +/-4 px y +/-2 grados.
GrabCut y correcciones exactas: segmentacion.json. Todos los parametros: parametros.json.

RESULTADOS
RANSAC: {r['segmentos']} segmentos, {r['segundos']:.6f} segundos.
Contorno cubierto: {r['puntos_cubiertos']} puntos ({r['cobertura_porcentaje']:.4f}%).
Sin cubrir: {r['puntos_no_cubiertos']} puntos en {r['arcos_no_cubiertos']} arcos.
Hough propio: {h['segmentos']} segmentos, {h['segundos']:.6f} segundos.
Contorno cubierto: {h['puntos_cubiertos']} puntos ({h['cobertura_porcentaje']:.4f}%).
Sin cubrir: {h['puntos_no_cubiertos']} puntos en {h['arcos_no_cubiertos']} arcos.
Los tiempos son mediciones de esta ejecucion, no un benchmark general.

CALCULOS
Recta: A*x+B*y+C=0; A^2+B^2=1. Distancia perpendicular=abs(A*x+B*y+C).
Longitud=sqrt((x2-x1)^2+(y2-y1)^2). Error medio=sum(d)/n.
RMSE=sqrt(sum(d^2)/n). Soporte=100*n/puntos_evaluados.
RANSAC: dos puntos generan cada hipotesis, se separan grupos discontinuos,
se elige el mayor soporte de segmento, se refina por SVD y se retiran solo
sus inliers. Los puntos descartados de una hipotesis no aceptada se conservan.
Hough: rho=x*cos(theta)+y*sin(theta), redondeado al entero mas cercano.
Cada punto vota en cada uno de los 180 angulos. Los votos del pico corresponden
a la recta cuantizada completa, no al soporte de un unico segmento.
Cobertura: 100*puntos a distancia <= {parametros['distancia']} px de un segmento / puntos del contorno.
La distancia de cobertura es a un segmento finito; su proyeccion se limita a [0,1].
Los CSV calculos_inliers incluyen Ax, By, C, residuo, distancia y cuadrado por punto.
El acumulador entero se conserva en acumulador_hough.npz (incluye ejes).
La imagen de intensidad usa log(1+votos), normalizado a 0..255; no sustituye los votos.

SEGMENTOS NO DETECTADOS
Consultar *_arcos_no_detectados.csv: cada arco tiene indices, caja y longitud.
Consultar *_puntos.csv para todas las coordenadas y distancias al segmento mas cercano.
En *_cobertura.png, verde significa cubierto y rojo significa no cubierto.
No se identifica automaticamente cada arco con una parte anatomica; revisar la imagen.

LIMITACIONES
''' + '\n'.join('- '+s for s in reporte['limitaciones']) + '\n'
    (salida / 'DATOS_INFORME.txt').write_text(texto, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--imagen', type=Path, default=CARPETA/'vaca.png')
    parser.add_argument('--mascara', type=Path, help='PNG binario del mismo tamano para continuar o reproducir una correccion')
    parser.add_argument('--editar', action='store_true', help='Abrir pincel de correccion antes de detectar')
    parser.add_argument('--distancia', type=float, default=2)
    parser.add_argument('--longitud', type=float, default=60)
    parser.add_argument('--salto', type=float, default=5)
    parser.add_argument('--min-inliers', type=int, default=40)
    parser.add_argument('--max-lineas', type=int, default=20)
    parser.add_argument('--iteraciones', type=int, default=600)
    parser.add_argument('--semilla', type=int, default=42)
    parser.add_argument('--votos', type=int, default=50)
    try:
        ejecutar(parser.parse_args())
    except (OSError, ValueError, cv2.error) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
