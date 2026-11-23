"""PIA: candidatos termicos RAW, firma morfologica, DCT, kNN y seguimiento."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path

import cv2
import h5py
import numpy as np

CRUZ = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)
CLIPS = [('1486055', 'train', 1, 'rabbit'), ('1543027', 'train', 0, 'false-positive'),
         ('1535920', 'test', 1, 'rabbit'), ('1543039', 'test', 0, 'false-positive')]


def firma(frame, mascara):
    actual = cv2.dilate(mascara, CRUZ, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    medias = []
    while actual.any():
        erosion = cv2.erode(actual, CRUZ, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        medias.append(float(frame[(actual != 0) & (erosion == 0)].mean()))
        actual = erosion
    return np.array(medias)


def base_dct(n):
    base = np.sqrt(2/n)*np.cos(np.pi*(np.arange(n)[None, :]+.5)*np.arange(n)[:, None]/n)
    base[0] /= np.sqrt(2)
    return base


BASE = base_dct(32)


def caracteristicas(curva, rango):
    curva = np.asarray(curva, float)
    if curva.ndim != 1 or len(curva) < 3 or not np.isfinite(curva).all() or not np.isfinite(rango) or rango <= 0:
        raise ValueError('Firma finita de al menos tres capas y rango positivo requeridos')
    # shortcut: interpolar iguala longitudes, no crea detalle; revisar con firmas radiometricas reales.
    uniforme = np.interp(np.linspace(0, 1, 32), np.linspace(0, 1, len(curva)), (curva-curva[0])/rango)
    vector = (BASE @ uniforme)[:7]
    return vector, BASE[:7].T @ vector


def detectar(frame, fraccion=.2, area_min=9):
    if frame.ndim != 2 or not frame.size or not np.isfinite(frame).all():
        raise ValueError('Frame 2D finito requerido')
    if not 0 < fraccion <= 1 or area_min < 1:
        raise ValueError('Fraccion en (0,1] y area minima positiva')
    raw = frame.astype(float)
    rango = max(float(np.percentile(raw, 95)-np.percentile(raw, 5)), 1.)
    umbral = float(np.median(raw)+fraccion*rango)
    binaria = (raw > umbral).astype(np.uint8)
    n, labels, stats, centros = cv2.connectedComponentsWithStats(binaria, connectivity=4)
    candidatos = []
    descartes = dict(pequenos=0, tocan_marco=0, firmas_menores_3_capas=0)
    h, w = raw.shape
    for i in range(1, n):
        x, y, ancho, alto, area = map(int, stats[i])
        if area < area_min:
            descartes['pequenos'] += 1
            continue
        if x == 0 or y == 0 or x+ancho == w or y+alto == h:
            descartes['tocan_marco'] += 1
            continue
        mascara = (labels == i).astype(np.uint8)
        curva = firma(raw, mascara)
        if len(curva) < 3:
            descartes['firmas_menores_3_capas'] += 1
            continue
        vector, reconstruida = caracteristicas(curva, rango)
        candidatos.append(dict(x=x, y=y, ancho=ancho, alto=alto, area=area, centro=centros[i],
                               mascara=mascara, firma=curva, dct=vector, reconstruida=reconstruida))
    return candidatos, binaria*255, umbral, rango, descartes


def entrenar(x, y):
    x, y = np.asarray(x, float), np.asarray(y)
    if x.ndim != 2 or x.shape[1] != 7 or y.ndim != 1 or len(x) != len(y) or set(y) != {0, 1} or not np.isfinite(x).all():
        raise ValueError('Se requieren vectores finitos de siete valores y ambas clases 0/1')
    media, escala = x.mean(axis=0), x.std(axis=0)
    escala[escala < 1e-9] = 1
    return dict(x=(x-media)/escala, y=y.astype(int), media=media, escala=escala)


def predecir(modelo, vector, k=11):
    vector = np.asarray(vector, float)
    if vector.shape != (7,) or not np.isfinite(vector).all() or k < 1 or len(modelo['y']) < k:
        raise ValueError('Vector invalido o entrenamiento insuficiente para k vecinos')
    distancias = np.sum((modelo['x']-(vector-modelo['media'])/modelo['escala'])**2, axis=1)
    return float(modelo['y'][np.argsort(distancias, kind='stable')[:k]].mean())


class Seguimiento:
    def __init__(self, radio=12, ausencias=3):
        self.radio, self.ausencias = radio, ausencias
        self.activos, self.siguiente, self.ultimo = {}, 1, -1

    def actualizar(self, frame, detecciones):
        if frame <= self.ultimo:
            raise ValueError('Los frames deben llegar en orden estrictamente creciente')
        self.ultimo = frame
        self.activos = {i:t for i,t in self.activos.items() if frame-t['frame'] <= self.ausencias+1}
        pares = []
        for i, t in self.activos.items():
            predicha = t['centro']+t['velocidad']*(frame-t['frame'])
            for j, d in enumerate(detecciones):
                distancia = np.linalg.norm(predicha-d['centro'])
                if distancia <= self.radio:
                    pares.append((float(distancia), i, j))
        usados, asignados = set(), set()
        for _, i, j in sorted(pares):
            if i not in usados and j not in asignados:
                usados.add(i)
                asignados.add(j)
                detecciones[j]['track'] = i
        for j, d in enumerate(detecciones):
            if j not in asignados:
                d['track'] = self.siguiente
                self.siguiente += 1
            anterior = self.activos.get(d['track'])
            velocidad = (d['centro']-anterior['centro'])/(frame-anterior['frame']) if anterior else np.zeros(2)
            logit = anterior['logit'] if anterior else 0.
            if d.get('voto') is not None:
                voto = np.clip(d['voto'], .05, .95)
                logit = float(np.clip(logit+np.log(voto/(1-voto)), -30, 30))
                d['creencia_demo'] = float(1/(1+np.exp(-logit)))
            else:
                d['creencia_demo'] = None
            self.activos[d['track']] = dict(frame=frame, centro=d['centro'].copy(), velocidad=velocidad, logit=logit)


def escribir_png(ruta, imagen):
    ok, datos = cv2.imencode('.png', imagen)
    if not ok:
        raise OSError('No se pudo codificar PNG')
    ruta.write_bytes(datos.tobytes())


def vista(frame, candidatos, clip, indice, modo):
    low, high = np.percentile(frame, [2, 98])
    gris = np.clip((frame.astype(float)-low)*255/max(1, high-low), 0, 255).astype(np.uint8)
    imagen = cv2.resize(cv2.applyColorMap(gris, cv2.COLORMAP_INFERNO), (640, 480), interpolation=cv2.INTER_NEAREST)
    for d in candidatos:
        color = (0, 255, 0) if d['voto'] > .5 else (0, 160, 255)
        cv2.rectangle(imagen, (d['x']*4, d['y']*4), ((d['x']+d['ancho'])*4, (d['y']+d['alto'])*4), color, 1)
        cv2.putText(imagen, f"ID{d['track']} V={d['voto']:.2f}", (d['x']*4, max(12, d['y']*4-3)), 0, .35, color, 1)
    panel = np.zeros((560, 640, 3), np.uint8)
    panel[80:] = imagen
    for i, texto in enumerate([f'RAW - NO CELSIUS | {clip} frame {indice}', f'Modelo: {modo}',
                               'V = voto kNN; no probabilidad calibrada ni conteo de animales']):
        cv2.putText(panel, texto, (8, 20+i*23), 0, .43, (255, 255, 255), 1)
    return panel


def escribir_csv(ruta, filas, campos):
    with ruta.open('w', newline='', encoding='utf-8') as archivo:
        writer = csv.DictWriter(archivo, fieldnames=campos)
        writer.writeheader()
        writer.writerows(filas)


def abrir_frames(archivo):
    frames = archivo['frames/thermals']
    if frames.ndim != 3 or frames.shape[1:] != (120, 160) or not len(frames):
        raise ValueError('HDF Cacophony no vacio, frames de 120 x 160 requeridos')
    return frames


def main():
    from revision import leer_revisiones, evaluar
    carpeta = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datos', type=Path, default=carpeta.parent/'DataSet/Cacophony')
    parser.add_argument('--salida', type=Path)
    parser.add_argument('--frames', type=int, default=120, help='0 procesa todos los frames')
    parser.add_argument('--fraccion', type=float, default=.2)
    parser.add_argument('--revisiones', nargs='+', type=Path, help='CSV con etiquetas por candidato: 0 o 1')
    args = parser.parse_args()
    if args.frames < 0 or not 0 < args.fraccion <= 1:
        parser.error('Frames >= 0 y fraccion en (0,1]')
    for clip, *_ in CLIPS:
        if not (args.datos/f'{clip}.hdf5').is_file():
            parser.error(f'Falta {clip}.hdf5')
    salida = args.salida or carpeta/'resultados'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    if salida.exists() and any(salida.iterdir()):
        parser.error('La salida debe estar vacia: se evita sobrescribir revisiones')
    limite = lambda frames: min(args.frames, len(frames)) if args.frames else len(frames)
    revisiones = leer_revisiones(args.revisiones or [])
    muestras, clases, origen = [], [], []
    if args.revisiones:
        for r in revisiones:
            if r['particion'] == 'train':
                muestras.append(r['vector'])
                clases.append(r['clase'])
                origen.append(r['clip'])
        modo = 'etiquetas_por_candidato'
    else:
        # shortcut: etiquetas de clip solo prueban el flujo; sustituir por revision por candidato.
        modo = 'DEMO_etiquetas_de_clip'
        for clip, particion, clase, _ in CLIPS:
            if particion != 'train':
                continue
            with h5py.File(args.datos/f'{clip}.hdf5', 'r') as archivo:
                frames = abrir_frames(archivo)
                for indice in range(0, limite(frames), 5):
                    for d in detectar(frames[indice], args.fraccion)[0]:
                        muestras.append(d['dct'])
                        clases.append(clase)
                        origen.append(clip)
    modelo = entrenar(muestras, clases)
    if len(muestras) < 11:
        raise ValueError('Se necesitan al menos once candidatos revisados de train y ambas clases')
    salida.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(salida/'modelo.npz', **modelo, clips=np.array(origen), modo=np.array(modo))
    campos = ['clip', 'particion', 'frame', 'candidato', 'track', 'x', 'y', 'ancho', 'alto', 'area', 'capas',
              'firma_corta', 'umbral_raw', 'etiqueta_clip_debil', 'etiqueta_objeto_revisada',
              'voto_knn', 'creencia_track_demo']+[f'dct{k}' for k in range(7)]
    resumen = []
    for clip, particion, _, etiqueta in CLIPS:
        destino = salida/clip
        destino.mkdir()
        tracker = Seguimiento()
        filas, curvas, tracks = [], [], {}
        descartes_total = {}
        mejor = None
        with h5py.File(args.datos/f'{clip}.hdf5', 'r') as archivo:
            frames = abrir_frames(archivo)
            cantidad = limite(frames)
            video = cv2.VideoWriter(str(destino/'demo.avi'), cv2.VideoWriter_fourcc(*'MJPG'), 9, (640, 560))
            if not video.isOpened():
                raise OSError('No se pudo abrir el video de salida')
            try:
                for indice in range(cantidad):
                    frame = frames[indice]
                    candidatos, binaria, umbral, _, descartes = detectar(frame, args.fraccion)
                    for nombre, valor in descartes.items():
                        descartes_total[nombre] = descartes_total.get(nombre, 0)+valor
                    for d in candidatos:
                        d['voto'] = predecir(modelo, d['dct'])
                    tracker.actualizar(indice, candidatos)
                    for j, d in enumerate(candidatos):
                        filas.append(dict(clip=clip, particion=particion, frame=indice, candidato=j,
                            **{key:d[key] for key in ['track', 'x', 'y', 'ancho', 'alto', 'area']},
                            capas=len(d['firma']), firma_corta=len(d['firma']) < 7, umbral_raw=umbral,
                            etiqueta_clip_debil=etiqueta, etiqueta_objeto_revisada='', voto_knn=d['voto'],
                            creencia_track_demo=d['creencia_demo'], **{f'dct{k}':float(v) for k,v in enumerate(d['dct'])}))
                        t = tracks.setdefault(d['track'], dict(track=d['track'], inicio=indice, fin=indice, observaciones=0))
                        t['fin'], t['observaciones'] = indice, t['observaciones']+1
                        for capa, valor in enumerate(d['firma']):
                            curvas.append(dict(frame=indice, candidato=j, capa=capa-1, media_raw=float(valor),
                                               diferencia_exterior_raw=float(valor-d['firma'][0])))
                        if mejor is None or len(d['firma']) > len(mejor['firma']):
                            mejor = dict(frame=indice, raw=frame.copy(), mascara=d['mascara'], firma=d['firma'],
                                         dct=d['dct'], reconstruida=d['reconstruida'])
                    panel = vista(frame, candidatos, clip, indice, modo)
                    video.write(panel)
                    if indice in (0, cantidad//2, cantidad-1):
                        escribir_png(destino/f'frame_{indice:04d}.png', panel)
                        escribir_png(destino/f'mascara_{indice:04d}.png', binaria)
            finally:
                video.release()
        escribir_csv(destino/'candidatos_revision.csv', filas, campos)
        escribir_csv(destino/'firmas_raw.csv', curvas, ['frame', 'candidato', 'capa', 'media_raw', 'diferencia_exterior_raw'])
        escribir_csv(destino/'tracks.csv', list(tracks.values()), ['track', 'inicio', 'fin', 'observaciones'])
        if mejor is not None:
            np.savez_compressed(destino/'ejemplo_firma.npz', **mejor)
        resumen.append(dict(clip=clip, particion=particion, frames=cantidad, candidatos_acumulados=len(filas),
                            tracks_creados=len(tracks), descartes=descartes_total,
                            sha256=hashlib.sha256((args.datos/f'{clip}.hdf5').read_bytes()).hexdigest()))
        print(f'{clip}: {cantidad} frames, {len(filas)} candidatos, {len(tracks)} tracks', flush=True)
    reporte = dict(modo=modo, unidades='RAW sin calibracion Celsius', fraccion=args.fraccion, k=11,
        muestras_train=len(muestras), clips=resumen, evaluacion=evaluar(modelo, revisiones),
        limites=['Etiqueta de clip no etiqueta cada objeto', 'No vista aerea ni reproduccion radiometrica',
                 'Clips negativos comparten estacion', 'Votos y creencias no calibrados; IDs pueden intercambiarse',
                 'Candidatos y tracks no equivalen a animales', 'La evaluacion cubre candidatos revisados, no objetos omitidos'])
    (salida/'resumen.json').write_text(json.dumps(reporte, indent=2, ensure_ascii=False), encoding='utf-8')
    secciones = ''.join(f'<section><h2>{r["clip"]} ({r["particion"]})</h2><p>{r["candidatos_acumulados"]} detecciones acumuladas; '
        f'{r["tracks_creados"]} tracks, no animales.</p><img alt="Detecciones termicas" src="{r["clip"]}/frame_{r["frames"]//2:04d}.png">'
        f'<p><a href="{r["clip"]}/demo.avi">Video AVI</a> | <a href="{r["clip"]}/candidatos_revision.csv">Revisar candidatos</a> | '
        f'<a href="{r["clip"]}/tracks.csv">Tracks</a></p></section>' for r in resumen)
    (salida/'index.html').write_text('<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        '<title>PIA: resultados</title><style>body{font-family:Arial;max-width:900px;margin:30px auto;padding:16px}img{max-width:100%}</style>'
        f'<h1>PIA: procesamiento termico RAW</h1><p>Modelo: {modo}. No Celsius ni probabilidades calibradas.</p>'
        '<p><a href="resumen.json">Parametros y resumen</a></p>'+secciones+'</html>', encoding='utf-8')
    print(f'Resultados: {salida}', flush=True)


if __name__ == '__main__':
    main()
