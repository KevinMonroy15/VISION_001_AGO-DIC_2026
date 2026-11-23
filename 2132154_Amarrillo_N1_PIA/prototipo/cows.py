"""PIA principal: baseline COW_MOTS de color, DCT, kNN y seguimiento."""
import argparse
from datetime import datetime
import html
import json
from pathlib import Path

import cv2
import numpy as np
from pia import firma, caracteristicas, entrenar, predecir, Seguimiento, escribir_png, escribir_csv


def leer_imagen(ruta, modo):
    imagen = cv2.imdecode(np.fromfile(ruta, dtype=np.uint8), modo)
    if imagen is None:
        raise ValueError(f'Imagen ilegible: {ruta}')
    return imagen


def cargar(ruta, ancho=680):
    imagen = leer_imagen(ruta, cv2.IMREAD_COLOR)
    alto = round(imagen.shape[0]*min(1, ancho/imagen.shape[1]))
    return cv2.resize(imagen, (min(ancho, imagen.shape[1]), alto), interpolation=cv2.INTER_AREA)


def anotacion(ruta, forma):
    mask = leer_imagen(ruta, cv2.IMREAD_UNCHANGED)
    if mask.ndim != 2 or mask.dtype != np.uint16:
        raise ValueError('Se esperaba mascara uint16 de instancias')
    mask = cv2.resize(mask, (forma[1], forma[0]), interpolation=cv2.INTER_NEAREST)
    ids = np.unique(mask)
    if any(int(i) != 0 and not 1000 <= int(i) < 2000 for i in ids):
        raise ValueError('Clase de anotacion inesperada; revisar convencion MOTS')
    return mask


def describir(saturacion, mascara):
    puntos = cv2.findNonZero(mascara)
    if puntos is None:
        return None
    x, y, w, h = cv2.boundingRect(puntos)
    # Recortar con margen conserva las capas y evita erosionar el frame completo por candidato.
    x0, y0 = max(0, x-2), max(0, y-2)
    x1, y1 = min(mascara.shape[1], x+w+2), min(mascara.shape[0], y+h+2)
    curva = firma(saturacion[y0:y1, x0:x1].astype(float), mascara[y0:y1, x0:x1])
    if len(curva) < 3:
        return None
    vector, reconstruida = caracteristicas(curva, 255.)
    ys, xs = np.nonzero(mascara)
    return dict(x=x, y=y, ancho=w, alto=h, area=len(xs), centro=np.array([xs.mean(), ys.mean()]),
                mascara=mascara, firma=curva, dct=vector, reconstruida=reconstruida)


def detectar_color(imagen, umbral=60, area_min=20):
    if imagen.ndim != 3 or imagen.shape[2] != 3 or imagen.dtype != np.uint8:
        raise ValueError('Se espera una imagen BGR uint8')
    if not 0 <= umbral <= 255 or area_min < 1:
        raise ValueError('Umbral o area invalida')
    saturacion = cv2.cvtColor(imagen, cv2.COLOR_BGR2HSV)[:, :, 1]
    binaria = (saturacion >= umbral).astype(np.uint8)
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binaria, connectivity=8)
    candidatos = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < area_min:
            continue
        d = describir(saturacion, (labels == i).astype(np.uint8))
        if d is not None:
            candidatos.append(d)
    return candidatos, binaria*255, saturacion


def ious(candidatos, gt):
    ids = [int(i) for i in np.unique(gt) if i]
    areas = {i: int(np.count_nonzero(gt == i)) for i in ids}
    tabla = np.zeros((len(candidatos), len(ids)))
    for j, d in enumerate(candidatos):
        for k, i in enumerate(ids):
            inter = np.count_nonzero(gt[d['mascara'] != 0] == i)
            tabla[j, k] = inter/(d['area']+areas[i]-inter)
    return tabla, ids


def emparejar(tabla, umbral=.5):
    # shortcut: matching greedy por IoU, no metrica MOTS oficial; usar evaluador oficial al comparar papers.
    pares = sorted(((float(tabla[j,k]), j, k) for j,k in zip(*np.nonzero(tabla >= umbral))), reverse=True)
    usados, vistos, matches = set(), set(), []
    for valor, j, k in pares:
        if j not in usados and k not in vistos:
            usados.add(j)
            vistos.add(k)
            matches.append((j, k, valor))
    return matches


def secuencias(root, particion):
    carpetas = sorted(p for p in (root/particion/'images').iterdir() if p.is_dir() and not p.name.startswith('.'))
    if not carpetas:
        raise ValueError(f'Sin secuencias en {particion}')
    return carpetas


def entrenar_cows(root, umbral):
    muestras, clases, procedencia = [], [], []
    for sec in secuencias(root, 'train'):
        for ruta in sorted(sec.glob('*.png'))[::20]:
            imagen = cargar(ruta)
            gt = anotacion(root/'train/instances'/sec.name/ruta.name, imagen.shape)
            candidatos, _, saturacion = detectar_color(imagen, umbral)
            tabla, _ = ious(candidatos, gt)
            for j, d in enumerate(candidatos):
                mejor = float(tabla[j].max()) if tabla.shape[1] else 0.
                if .1 < mejor < .5:
                    continue
                muestras.append(d['dct'])
                clases.append(int(mejor >= .5))
                procedencia.append(f'{sec.name}/{ruta.name}:candidato{j}')
            # Fondo anotado: negativos sin vacas; no significa ejemplos de todas las especies no animales.
            for y in range(8, gt.shape[0]-24, 80):
                for x in range(8, gt.shape[1]-24, 80):
                    if np.any(gt[y-2:y+22, x-2:x+22]):
                        continue
                    mascara = np.zeros(gt.shape, np.uint8)
                    mascara[y:y+20, x:x+20] = 1
                    d = describir(saturacion, mascara)
                    muestras.append(d['dct'])
                    clases.append(0)
                    procedencia.append(f'{sec.name}/{ruta.name}:fondo{x},{y}')
    modelo = entrenar(muestras, clases)
    if len(clases) < 11:
        raise ValueError('Menos de once muestras')
    return modelo, procedencia


def main():
    carpeta = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datos', type=Path, default=carpeta.parent/'DataSet/COW_MOTS_dataset/COW_MOTS dataset')
    parser.add_argument('--salida', type=Path)
    parser.add_argument('--frames', type=int, default=0, help='0 = todos los frames de testing')
    parser.add_argument('--umbral', type=int, default=60, help='Saturacion HSV, no temperatura')
    args = parser.parse_args()
    if args.frames < 0 or not 1 <= args.umbral <= 255:
        parser.error('Frames >=0 y umbral entre 1 y 255')
    testing = secuencias(args.datos, 'testing')
    train = secuencias(args.datos, 'train')
    if set(p.name for p in testing) & set(p.name for p in train):
        raise ValueError('Las secuencias train y testing deben ser distintas')
    salida = args.salida or carpeta/'resultados_cows'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    if salida.exists() and any(salida.iterdir()):
        parser.error('Usa una carpeta vacia para conservar ejecuciones previas')
    print('Entrenando con mascaras de train; testing no participa...', flush=True)
    modelo, origen = entrenar_cows(args.datos, args.umbral)
    salida.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(salida/'modelo_cows.npz', **modelo, procedencia=np.array(origen))
    print(f'Muestras train: {len(origen)}; positivas: {int(modelo["y"].sum())}', flush=True)
    resumen, galeria = [], []
    for sec in testing:
        destino = salida/sec.name
        destino.mkdir()
        rutas = sorted(sec.glob('*.png'))
        if args.frames:
            rutas = rutas[:args.frames]
        tracker = Seguimiento(radio=30)
        filas, por_frame, tracks = [], [], {}
        total_tp = total_fp = total_fn = inter_total = union_total = 0
        video = None
        try:
            for numero, ruta in enumerate(rutas):
                imagen = cargar(ruta)
                candidatos, binaria, _ = detectar_color(imagen, args.umbral)
                aceptados = []
                for j, d in enumerate(candidatos):
                    d['voto'] = predecir(modelo, d['dct'])
                    d['candidato'] = j
                    if d['voto'] > .5:
                        aceptados.append(d)
                tracker.actualizar(int(ruta.stem), aceptados)
                # Anotaciones de testing solo se abren DESPUES de predecir y asignar IDs.
                gt = anotacion(args.datos/'testing/instances'/sec.name/ruta.name, imagen.shape)
                tabla, ids = ious(aceptados, gt)
                matches = emparejar(tabla)
                asignados = {j:(ids[k], valor) for j,k,valor in matches}
                tp, fp, fn = len(matches), len(aceptados)-len(matches), len(ids)-len(matches)
                total_tp, total_fp, total_fn = total_tp+tp, total_fp+fp, total_fn+fn
                pred = np.zeros(gt.shape, bool)
                panel = imagen.copy()
                for j, d in enumerate(aceptados):
                    pred |= d['mascara'] != 0
                    gt_id, iou = asignados.get(j, ('', 0.))
                    filas.append(dict(frame=ruta.stem, candidato=d['candidato'], track=d['track'],
                        x=d['x'], y=d['y'], ancho=d['ancho'], alto=d['alto'], area=d['area'],
                        voto_knn=d['voto'], creencia_demo=d['creencia_demo'], gt_id_evaluacion=gt_id, iou=iou))
                    t = tracks.setdefault(d['track'], dict(track=d['track'], inicio=ruta.stem, fin=ruta.stem, observaciones=0))
                    t['fin'], t['observaciones'] = ruta.stem, t['observaciones']+1
                    cv2.rectangle(panel, (d['x'],d['y']), (d['x']+d['ancho'], d['y']+d['alto']), (0,255,0), 1)
                    cv2.putText(panel, f"ID{d['track']}", (d['x'], max(12,d['y']-3)), 0, .4, (0,255,0), 1)
                inter_total += int(np.count_nonzero(pred & (gt > 0)))
                union_total += int(np.count_nonzero(pred | (gt > 0)))
                por_frame.append(dict(frame=ruta.stem, candidatos=len(candidatos), aceptados=len(aceptados),
                                      vacas_anotadas=len(ids), tp=tp, fp=fp, fn=fn))
                cabecera = np.zeros((60, imagen.shape[1], 3), np.uint8)
                cv2.putText(cabecera, f'COW_MOTS {sec.name}/{ruta.stem} | Detecciones: {len(aceptados)}', (8,22), 0,.5,(255,255,255),1)
                cv2.putText(cabecera, 'Color renderizado, NO Celsius | IDs geometricos, no identidad validada', (8,45), 0,.4,(255,255,255),1)
                panel = np.vstack([cabecera, panel])
                if video is None:
                    video = cv2.VideoWriter(str(destino/'detecciones.avi'), cv2.VideoWriter_fourcc(*'MJPG'), 9, (panel.shape[1],panel.shape[0]))
                    if not video.isOpened():
                        raise OSError('No se pudo crear el video')
                video.write(panel)
                if numero in (0, len(rutas)//2, len(rutas)-1):
                    escribir_png(destino/f'{ruta.stem}.png', panel)
                    escribir_png(destino/f'{ruta.stem}_mascara.png', binaria)
                if numero == len(rutas)//2:
                    galeria.append((sec.name, ruta.stem))
                if numero % 25 == 0:
                    print(f'{sec.name}: {numero+1}/{len(rutas)} frames', flush=True)
        finally:
            if video is not None:
                video.release()
        escribir_csv(destino/'detecciones.csv', filas, ['frame','candidato','track','x','y','ancho','alto','area','voto_knn','creencia_demo','gt_id_evaluacion','iou'])
        escribir_csv(destino/'frames.csv', por_frame, ['frame','candidatos','aceptados','vacas_anotadas','tp','fp','fn'])
        escribir_csv(destino/'tracks.csv', list(tracks.values()), ['track','inicio','fin','observaciones'])
        resumen.append(dict(secuencia=sec.name, frames=len(rutas), tp=total_tp, fp=total_fp, fn=total_fn,
            precision=total_tp/(total_tp+total_fp) if total_tp+total_fp else None,
            recall=total_tp/(total_tp+total_fn) if total_tp+total_fn else None,
            iou_pixeles=inter_total/union_total if union_total else None, tracks_creados=len(tracks)))
    reporte = dict(dataset='COW_MOTS', metodo='baseline saturacion HSV + firma de color DCT + kNN + seguimiento geometrico',
        unidades='Color PNG, no Celsius', ancho_maximo=680, umbral_saturacion=args.umbral, k=11,
        train_secuencias=[p.name for p in train], train_paso=20, train_muestras=len(origen),
        train_positivas=int(modelo['y'].sum()), evaluacion=resumen, iou_minimo=.5,
        limites=['No reproduce firma termica radiometrica del articulo', 'Negativos de fondo, no diversidad de objetos no animales',
                 'Matching greedy de mascaras, no evaluador MOTS oficial', 'Seguimiento sin validar identidad',
                 'Vacas juntas pueden fusionarse; cuenta detecciones por frame, no individuos unicos',
                 'Sin ajuste de parametros sobre testing; falta validacion externa'])
    (salida/'resumen.json').write_text(json.dumps(reporte, indent=2, ensure_ascii=False), encoding='utf-8')
    secciones = ''.join(f'<section><h2>Secuencia {s}</h2><img alt="Detecciones de vacas" src="{s}/{f}.png">'
        f'<p><a href="{s}/detecciones.avi">Video</a> | <a href="{s}/detecciones.csv">Detecciones</a> | '
        f'<a href="{s}/frames.csv">Evaluacion por frame</a> | <a href="{s}/tracks.csv">Tracks</a></p></section>' for s,f in galeria)
    (salida/'index.html').write_text('<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        '<title>PIA COW_MOTS</title><style>body{font-family:Arial;max-width:900px;margin:auto;padding:24px}img{max-width:100%}pre{white-space:pre-wrap}</style>'
        '<h1>PIA: deteccion y seguimiento de vacas</h1><p>Baseline de color. No temperatura Celsius ni reproduccion del articulo.</p>'
        '<p><a href="resumen.json">Parametros y limitaciones</a></p><h2>Evaluacion de deteccion</h2><pre>'
        +html.escape(json.dumps(resumen, indent=2))+ '</pre>'+secciones+'</html>', encoding='utf-8')
    print(f'Resultados: {salida}', flush=True)


if __name__ == '__main__':
    main()
