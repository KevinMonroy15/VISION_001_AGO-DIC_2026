"""Aproximacion poligonal de contornos mediante Douglas-Peucker explicito."""
import sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utilidades import argumentos, leer, png, resultados


def simplificar(puntos, tolerancia):
    puntos = np.asarray(puntos, dtype=float)
    if tolerancia <= 0:
        raise ValueError("La tolerancia debe ser positiva")
    if len(puntos) <= 2:
        return puntos
    conservar = {0, len(puntos)-1}
    pendientes = [(0, len(puntos)-1)]
    while pendientes:
        i, j = pendientes.pop()
        if j-i < 2:
            continue
        delta = puntos[j]-puntos[i]
        norma = delta @ delta
        candidatos = puntos[i+1:j]
        if norma == 0:
            distancias = np.linalg.norm(candidatos-puntos[i], axis=1)
        else:
            t = np.clip((candidatos-puntos[i]) @ delta / norma, 0, 1)
            distancias = np.linalg.norm(candidatos-(puntos[i]+t[:, None]*delta), axis=1)
        k = int(np.argmax(distancias))
        if distancias[k] > tolerancia:
            k += i+1
            conservar.add(k)
            pendientes.extend([(i, k), (k, j)])
    return puntos[sorted(conservar)]


def poligono_cerrado(puntos, tolerancia):
    puntos = np.asarray(puntos, dtype=float)
    if len(puntos) < 3:
        return puntos
    extremo = int(np.argmax(np.linalg.norm(puntos-puntos[0], axis=1)))
    if extremo == 0:
        return puntos[:1]
    a = simplificar(puntos[:extremo+1], tolerancia)
    b = simplificar(np.vstack((puntos[extremo:], puntos[:1])), tolerancia)
    return np.vstack((a[:-1], b[:-1]))


def detectar(mascara, area_min=60, tolerancia=0.02):
    contornos, _ = cv2.findContours(mascara, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    poligonos = []
    for contorno in contornos:
        area = abs(cv2.contourArea(contorno))
        if not area_min <= area <= mascara.size * 0.4:
            continue
        perimetro = cv2.arcLength(contorno, True)
        puntos = poligono_cerrado(contorno[:, 0, :], max(1, perimetro * tolerancia))
        if 3 <= len(puntos) <= 12 and abs(cv2.contourArea(puntos.astype(np.float32))) >= area_min:
            poligonos.append((area, puntos))
    return sorted(poligonos, key=lambda p: p[0], reverse=True)[:200]


def main():
    carpeta = Path(__file__).resolve().parent
    parser = argumentos(__doc__, carpeta / "Tapete.png", carpeta / "resultados" / "Tapete")
    parser.add_argument("--area-min", type=float, default=60)
    parser.add_argument("--tolerancia", type=float, default=0.02)
    args = parser.parse_args()
    if args.area_min <= 0 or not 0 < args.tolerancia < 0.2:
        parser.error("Area positiva y tolerancia entre 0 y 0.2 requeridas")
    try:
        imagen, reporte = leer(args.imagen)
        gris = cv2.GaussianBlur(cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY), (3, 3), 0.7)
        mascara = cv2.adaptiveThreshold(gris, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 7)
        poligonos = detectar(mascara, args.area_min, args.tolerancia)
    except (OSError, ValueError, cv2.error) as error:
        parser.error(str(error))
    marcada = imagen.copy()
    filas = []
    for n, (area, puntos) in enumerate(poligonos, 1):
        vertices = np.rint(puntos).astype(np.int32)
        cv2.polylines(marcada, [vertices], True, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(marcada, str(n), tuple(vertices[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)
        filas.append(dict(id=n, lados=len(vertices), area_contorno=area,
                          vertices="; ".join(f"{x},{y}" for x, y in vertices)))
    reporte.update(metodo="Aproximacion poligonal Douglas-Peucker; no reconocimiento semantico",
                   area_min=args.area_min, tolerancia_fraccion_perimetro=args.tolerancia,
                   umbral_adaptativo_bloque=31, umbral_adaptativo_C=7, limite_detecciones=200)
    resultados(args.salida, imagen, marcada, filas, ["id", "lados", "area_contorno", "vertices"], reporte)
    png(args.salida / "mascara_binaria.png", mascara)


if __name__ == "__main__":
    main()
