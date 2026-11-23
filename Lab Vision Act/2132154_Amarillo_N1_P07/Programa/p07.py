"""P07: bordes, eliminacion de rectas y circulos mediante Hough."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from hough_circulos import detectar


def bordes_y_rectas(imagen):
    gris = cv2.GaussianBlur(cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY), (5, 5), 1)
    # Umbrales bajos conservan los circulos amarillos sobre el fondo blanco.
    bordes = cv2.Canny(gris, 15, 35, L2gradient=True)
    mascara = np.zeros_like(bordes)
    segmentos = cv2.HoughLinesP(bordes, 1, np.pi / 180, threshold=50,
                               minLineLength=70, maxLineGap=3)
    lineas = []
    if segmentos is not None:
        for x1, y1, x2, y2 in segmentos.reshape(-1, 4):
            cv2.line(mascara, (x1, y1), (x2, y2), 255, 3)
            lineas.append([int(x1), int(y1), int(x2), int(y2)])
    limpios = cv2.bitwise_and(bordes, cv2.bitwise_not(mascara))
    return gris, bordes, mascara, limpios, lineas


def guardar(ruta, imagen):
    ok, datos = cv2.imencode('.png', imagen)
    if not ok:
        raise OSError(f'No se pudo guardar {ruta}')
    ruta.write_bytes(datos.tobytes())


def main():
    carpeta = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('imagen', nargs='?', type=Path, default=carpeta / 'frame_550.png')
    parser.add_argument('--salida', type=Path, default=carpeta / 'resultados')
    args = parser.parse_args()
    try:
        original = cv2.imdecode(np.frombuffer(args.imagen.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if original is None:
            raise ValueError('El archivo no contiene una imagen valida')
        alto, ancho = original.shape[:2]
        escala = min(1.0, 1280 / max(alto, ancho))
        imagen = cv2.resize(original, (round(ancho * escala), round(alto * escala)),
                            interpolation=cv2.INTER_AREA)
        gris, bordes, mascara, limpios, lineas = bordes_y_rectas(imagen)
        circulos, votos = detectar(gris, limpios, radio_min=5, radio_max=45, cobertura_min=0.65)
        circulos.sort(key=lambda c: (c['y'], c['x']))
        marcada = imagen.copy()
        filas = []
        for numero, c in enumerate(circulos, 1):
            centro = (c['x'], c['y'])
            cv2.circle(marcada, centro, c['radio'], (0, 0, 0), 2, cv2.LINE_AA)
            cv2.circle(marcada, centro, 2, (0, 0, 255), -1)
            cv2.putText(marcada, str(numero), (c['x'] + 3, c['y'] - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1, cv2.LINE_AA)
            filas.append(dict(id=numero, **c))
        args.salida.mkdir(parents=True, exist_ok=True)
        for nombre, resultado in [('00_entrada', imagen), ('01_grises', gris),
                                  ('02_bordes_binarios', bordes), ('03_rectas', mascara),
                                  ('04_bordes_sin_rectas', limpios), ('05_circulos', marcada),
                                  ('06_votos_hough', np.rint(votos * (255 / max(1, votos.max()))).astype(np.uint8))]:
            guardar(args.salida / f'{nombre}.png', resultado)
        with (args.salida / 'circulos.csv').open('w', newline='', encoding='utf-8') as archivo:
            tabla = csv.DictWriter(archivo, fieldnames=['id', 'x', 'y', 'radio', 'cobertura', 'votos'])
            tabla.writeheader()
            tabla.writerows(filas)
        reporte = dict(circulos=len(circulos), rectas=len(lineas), segmentos_rectos=lineas,
                       dimensiones_originales=[ancho, alto], dimensiones_procesadas=list(imagen.shape[1::-1]),
                       coordenadas='Pixeles de 00_entrada.png; x=columna, y=fila, origen superior izquierdo',
                       escala_x=imagen.shape[1] / ancho, escala_y=imagen.shape[0] / alto,
                       radios=[5, 45], cobertura_minima=0.65, canny=[15, 35],
                       metodo='Hough explicito: votos de centros guiados por gradiente para cada radio',
                       limite='Excluye circunferencias que salen de la imagen; admite oclusion parcial hasta la cobertura exigida')
        (args.salida / 'reporte.json').write_text(json.dumps(reporte, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'Circulos: {len(circulos)} | Rectas eliminadas: {len(lineas)}')
        print(f'Resultados: {args.salida.resolve()}')
    except (OSError, ValueError, cv2.error) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
