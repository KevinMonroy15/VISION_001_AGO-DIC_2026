"""Elipses por ajuste algebraico de conicas a contornos."""
import sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utilidades import argumentos, leer, png, resultados, bordes


def ajustar(puntos):
    puntos = np.asarray(puntos, dtype=float)
    if len(puntos) < 6 or puntos.ndim != 2 or puntos.shape[1] != 2:
        return None
    media = puntos.mean(axis=0)
    escala = np.std(puntos - media)
    if escala < 1e-9:
        return None
    x, y = ((puntos - media) / escala).T
    matriz = np.column_stack((x*x, x*y, y*y, x, y, np.ones(len(x))))
    _, _, v = np.linalg.svd(matriz, full_matrices=False)
    A, B, C, D, E, F = v[-1]
    q = np.array([[A, B/2], [B/2, C]])
    if np.linalg.det(q) <= 1e-10:
        return None
    centro = -0.5 * np.linalg.solve(q, [D, E])
    valor = centro @ q @ centro - F
    autovalores, ejes = np.linalg.eigh(q)
    razones = valor / autovalores
    if np.any(razones <= 0):
        return None
    radios = np.sqrt(razones) * escala
    orden = np.argsort(radios)[::-1]
    a, b = radios[orden]
    base = ejes[:, orden]
    centro = centro * escala + media
    locales = (puntos - centro) @ base
    error = float(np.mean(np.abs(np.sqrt((locales[:, 0]/a)**2 + (locales[:, 1]/b)**2) - 1)))
    fase = np.arctan2(locales[:, 1]/b, locales[:, 0]/a)
    cobertura = len(np.unique(np.floor((fase + np.pi) / (2*np.pi) * 36).astype(int).clip(0, 35))) / 36
    return dict(x=float(centro[0]), y=float(centro[1]), semieje_mayor=float(a), semieje_menor=float(b),
                angulo=float(np.rad2deg(np.arctan2(base[1, 0], base[0, 0])) % 180),
                error=error, cobertura=float(cobertura))


def detectar(binaria, error_max=0.12):
    contornos, _ = cv2.findContours(binaria, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    h, w = binaria.shape
    candidatos = []
    for contorno in contornos:
        if len(contorno) < 40:
            continue
        e = ajustar(contorno[:, 0, :])
        if e is None:
            continue
        a, b = e["semieje_mayor"], e["semieje_menor"]
        if (25 <= a <= np.hypot(h, w)*0.6 and b >= 8 and 0.12 <= b/a <= 0.95
                and 0 <= e["x"] < w and 0 <= e["y"] < h and e["error"] <= error_max
                and e["cobertura"] >= 0.55):
            candidatos.append(e)
    aceptados = []
    for e in sorted(candidatos, key=lambda q: q["error"]):
        if any(np.hypot(e["x"]-q["x"], e["y"]-q["y"]) < 10
               and abs(e["semieje_mayor"]-q["semieje_mayor"]) < 10
               and abs(e["semieje_menor"]-q["semieje_menor"]) < 6 for q in aceptados):
            continue
        aceptados.append(e)
    return aceptados[:30]


def main():
    carpeta = Path(__file__).resolve().parent
    parser = argumentos(__doc__, carpeta / "Espacio.png", carpeta / "resultados")
    parser.add_argument("--error", type=float, default=0.12)
    args = parser.parse_args()
    if not 0 < args.error < 1:
        parser.error("El error relativo debe estar entre 0 y 1")
    try:
        imagen, reporte = leer(args.imagen)
        _, binaria = bordes(imagen)
        elipses = detectar(binaria, args.error)
    except (OSError, ValueError, cv2.error) as error:
        parser.error(str(error))
    marcada = imagen.copy()
    for n, e in enumerate(elipses, 1):
        centro = (round(e["x"]), round(e["y"]))
        cv2.ellipse(marcada, centro, (round(e["semieje_mayor"]), round(e["semieje_menor"])),
                    e["angulo"], 0, 360, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(marcada, str(n), centro, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    reporte.update(metodo="Conica ajustada por SVD; validacion de tipo eliptico y cobertura",
                   error_max=args.error, cobertura_min=0.55, limite_detecciones=30, canny=[60, 120])
    resultados(args.salida, imagen, marcada, elipses,
               ["x", "y", "semieje_mayor", "semieje_menor", "angulo", "error", "cobertura"], reporte)
    png(args.salida / "bordes_binarios.png", binaria)


if __name__ == "__main__":
    main()
