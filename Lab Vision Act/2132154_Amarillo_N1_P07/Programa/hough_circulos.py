"""Detector de circulos mediante la transformada de Hough por gradientes."""
import cv2
import numpy as np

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
        if any(np.hypot(cx - q["x"], cy - q["y"]) < max(6, min(radio, q["radio"]) * 0.7)
               and abs(radio - q["radio"]) < max(4, radio * 0.4) for q in aceptados):
            continue
        aceptados.append(dict(x=cx, y=cy, radio=radio, cobertura=cobertura, votos=votos))
        if len(aceptados) == 200:
            break
    return aceptados, mapa



