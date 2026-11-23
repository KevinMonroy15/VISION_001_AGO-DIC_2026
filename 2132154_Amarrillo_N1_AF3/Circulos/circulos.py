"""Circulos mediante acumulacion de votos de Hough guiada por gradientes."""
import sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utilidades import argumentos, leer, png, resultados, bordes


def detectar(gris, binaria, radio_min=5, radio_max=45, cobertura_min=0.72):
    if radio_min < 2 or radio_max < radio_min or not 0 < cobertura_min <= 1:
        raise ValueError("Rangos de radio o cobertura invalidos")
    if gris.ndim != 2 or gris.shape != binaria.shape:
        raise ValueError("Gris y bordes deben tener las mismas dimensiones 2D")
    h, w = gris.shape
    gx = cv2.Sobel(gris, cv2.CV_64F, 1, 0)
    gy = cv2.Sobel(gris, cv2.CV_64F, 0, 1)
    y, x = np.nonzero(binaria)
    norma = np.hypot(gx[y, x], gy[y, x])
    validos = norma > 0
    x, y, norma = x[validos], y[validos], norma[validos]
    nx, ny = gx[y, x] / norma, gy[y, x] / norma
    distancia = cv2.distanceTransform(255 - binaria, cv2.DIST_L2, 3)
    candidatos = []
    mapa = np.zeros((h, w), np.float32)
    angulos = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    for radio in range(radio_min, radio_max + 1):
        acumulador = np.zeros((h, w), np.float32)
        for signo in (-1, 1):
            cx = np.rint(x + signo * radio * nx).astype(int)
            cy = np.rint(y + signo * radio * ny).astype(int)
            dentro = (cx >= 0) & (cx < w) & (cy >= 0) & (cy < h)
            np.add.at(acumulador, (cy[dentro], cx[dentro]), 1)
        votos_crudos = acumulador.copy()
        acumulador = cv2.boxFilter(acumulador, -1, (3, 3), normalize=False)
        mapa = np.maximum(mapa, acumulador)
        maximos = (acumulador == cv2.dilate(acumulador, np.ones((5, 5), np.uint8)))
        yy, xx = np.nonzero(maximos & (acumulador >= max(10, radio * 0.8)))
        for cy, cx in zip(yy, xx):
            votos = float(acumulador[cy, cx])
            y0, y1 = max(0, cy-1), min(h, cy+2)
            x0, x1 = max(0, cx-1), min(w, cx+2)
            pesos = votos_crudos[y0:y1, x0:x1]
            if pesos.sum() > 0:
                # Promediar el grupo de votos afina la posicion del centro.
                cx = round(float((pesos * np.arange(x0, x1)[None, :]).sum() / pesos.sum()))
                cy = round(float((pesos * np.arange(y0, y1)[:, None]).sum() / pesos.sum()))
            px = np.rint(cx + radio * np.cos(angulos)).astype(int)
            py = np.rint(cy + radio * np.sin(angulos)).astype(int)
            if px.min() < 0 or py.min() < 0 or px.max() >= w or py.max() >= h:
                continue
            cobertura = float(np.mean(distancia[py, px] <= 1.5))
            if cobertura >= cobertura_min:
                candidatos.append((cobertura, votos, int(cx), int(cy), radio))
    aceptados = []
    for cobertura, votos, cx, cy, radio in sorted(candidatos, key=lambda c: (c[0], c[1]), reverse=True):
        if any(np.hypot(cx - q["x"], cy - q["y"]) < max(4, min(radio, q["radio"]) * 0.7)
               and abs(radio - q["radio"]) < max(4, radio * 0.4) for q in aceptados):
            continue
        aceptados.append(dict(x=cx, y=cy, radio=radio, cobertura=cobertura, votos=votos))
        if len(aceptados) == 200:
            break
    return aceptados, mapa


def main():
    carpeta = Path(__file__).resolve().parent
    parser = argumentos(__doc__, carpeta / "Infinity room.jpg", carpeta / "resultados")
    parser.add_argument("--radio-min", type=int, default=5)
    parser.add_argument("--radio-max", type=int, default=45)
    parser.add_argument("--cobertura", type=float, default=0.72)
    args = parser.parse_args()
    try:
        imagen, reporte = leer(args.imagen)
        gris, binaria = bordes(imagen)
        circulos, mapa = detectar(gris, binaria, args.radio_min, args.radio_max, args.cobertura)
    except (OSError, ValueError, cv2.error) as error:
        parser.error(str(error))
    marcada = imagen.copy()
    for c in circulos:
        cv2.circle(marcada, (c["x"], c["y"]), c["radio"], (0, 0, 255), 1, cv2.LINE_AA)
        cv2.circle(marcada, (c["x"], c["y"]), 1, (0, 255, 0), -1)
    reporte.update(metodo="Hough de centros y radios guiado por gradiente", radio_min=args.radio_min,
                   radio_max=args.radio_max, cobertura_minima=args.cobertura, limite_detecciones=200,
                   canny=[60, 120])
    resultados(args.salida, imagen, marcada, circulos, ["x", "y", "radio", "cobertura", "votos"], reporte)
    png(args.salida / "bordes_binarios.png", binaria)
    png(args.salida / "votos_centros.png", np.rint(mapa * (255 / max(1, mapa.max()))).astype(np.uint8))


if __name__ == "__main__":
    main()
