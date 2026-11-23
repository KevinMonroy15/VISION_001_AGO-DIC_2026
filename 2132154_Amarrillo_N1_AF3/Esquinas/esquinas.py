"""Esquinas por matriz de gradientes: respuesta det(M)/traza(M)."""
import sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utilidades import argumentos, leer, png, resultados


def detectar(gris, calidad=0.05, separacion=10):
    if gris.ndim != 2 or gris.size == 0 or not 0 < calidad <= 1 or separacion < 1:
        raise ValueError("Imagen o parametros invalidos")
    suave = cv2.GaussianBlur(gris.astype(np.float64), (5, 5), 1)
    gx = cv2.Sobel(suave, cv2.CV_64F, 1, 0)
    gy = cv2.Sobel(suave, cv2.CV_64F, 0, 1)
    a = cv2.GaussianBlur(gx*gx, (7, 7), 1.5)
    b = cv2.GaussianBlur(gx*gy, (7, 7), 1.5)
    c = cv2.GaussianBlur(gy*gy, (7, 7), 1.5)
    respuesta = np.maximum(0, a*c-b*b) / np.maximum(a+c, 1e-12)
    respuesta[:4] = respuesta[-4:] = 0
    respuesta[:, :4] = respuesta[:, -4:] = 0
    maximos = respuesta == cv2.dilate(respuesta, np.ones((3, 3), np.uint8))
    y, x = np.nonzero(maximos & (respuesta > calidad * respuesta.max()))
    orden = np.argsort(respuesta[y, x])[::-1]
    esquinas = []
    for k in orden:
        cx, cy = int(x[k]), int(y[k])
        if all((cx-q["x"])**2 + (cy-q["y"])**2 >= separacion**2 for q in esquinas):
            esquinas.append(dict(x=cx, y=cy, respuesta=float(respuesta[cy, cx])))
        if len(esquinas) == 200:
            break
    return esquinas, respuesta


def main():
    carpeta = Path(__file__).resolve().parent
    parser = argumentos(__doc__, carpeta / "Carro.jpeg", carpeta / "resultados")
    parser.add_argument("--calidad", type=float, default=0.05)
    parser.add_argument("--separacion", type=int, default=10)
    args = parser.parse_args()
    try:
        imagen, reporte = leer(args.imagen)
        puntos, respuesta = detectar(cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY), args.calidad, args.separacion)
    except (OSError, ValueError, cv2.error) as error:
        parser.error(str(error))
    marcada = imagen.copy()
    for n, punto in enumerate(puntos, 1):
        cv2.circle(marcada, (punto["x"], punto["y"]), 4, (0, 0, 255), 1)
        cv2.putText(marcada, str(n), (punto["x"]+5, punto["y"]), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 140, 0), 1)
    reporte.update(metodo="Matriz de segundo momento, det/traza (variante Noble)", calidad=args.calidad,
                   separacion=args.separacion, limite_detecciones=200,
                   seleccion_imagen="Carro elegido como ejemplo; no asignado expresamente por el profesor")
    resultados(args.salida, imagen, marcada, puntos, ["x", "y", "respuesta"], reporte)
    png(args.salida / "respuesta.png", np.rint(respuesta * (255 / max(1, respuesta.max()))).astype(np.uint8))


if __name__ == "__main__":
    main()
