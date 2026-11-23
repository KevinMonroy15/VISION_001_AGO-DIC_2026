"""Agujeros: componentes negras de fondo sin contacto con el marco."""
import sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utilidades import argumentos, leer, png, resultados


def detectar(binaria):
    if binaria.ndim != 2 or not binaria.size or not np.isin(binaria, [0, 255]).all():
        raise ValueError("Se requiere una matriz binaria 0/255")
    h, w = binaria.shape
    visitados = np.zeros((h, w), bool)
    etiquetas = np.zeros((h, w), np.int32)
    agujeros = []
    for i in range(h):
        for j in range(w):
            if binaria[i, j] or visitados[i, j]:
                continue
            pendientes = [(i, j)]
            visitados[i, j] = True
            componente = []
            exterior = False
            while pendientes:
                y, x = pendientes.pop()
                componente.append((y, x))
                exterior |= y == 0 or x == 0 or y == h-1 or x == w-1
                for yy, xx in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)):
                    if 0 <= yy < h and 0 <= xx < w and not binaria[yy, xx] and not visitados[yy, xx]:
                        visitados[yy, xx] = True
                        pendientes.append((yy, xx))
            if not exterior:
                numero = len(agujeros)+1
                ys, xs = np.array(componente).T
                etiquetas[ys, xs] = numero
                agujeros.append(dict(id=numero, area=len(componente), x=float(xs.mean()), y=float(ys.mean())))
    return agujeros, etiquetas


def main():
    carpeta = Path(__file__).resolve().parent
    parser = argumentos(__doc__, carpeta / "Prueba_agujeros.png", carpeta / "resultados")
    parser.add_argument("--umbral", type=int, default=127)
    parser.add_argument("--invertir", action="store_true", help="Objetos oscuros sobre fondo claro")
    args = parser.parse_args()
    if not 0 <= args.umbral <= 255:
        parser.error("Umbral entre 0 y 255 requerido")
    try:
        # Conservar la resolucion: reducir puede cerrar o abrir agujeros.
        imagen, reporte = leer(args.imagen, max_lado=1000000)
        gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
        binaria = ((gris <= args.umbral) if args.invertir else (gris > args.umbral)).astype(np.uint8)*255
        agujeros, etiquetas = detectar(binaria)
    except (OSError, ValueError, cv2.error) as error:
        parser.error(str(error))
    marcada = imagen.copy()
    marcada[etiquetas > 0] = (0, 0, 255)
    for a in agujeros:
        cv2.putText(marcada, str(a["id"]), (round(a["x"]), round(a["y"])), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    reporte.update(metodo="Crecimiento de fondo 4-conexo; se excluyen regiones que tocan el marco",
                   conectividad_objeto=8, conectividad_fondo=4, umbral=args.umbral, invertir=args.invertir,
                   nota=("Prueba sintetica con 3 agujeros conocidos; no proporcionada por el profesor"
                         if args.imagen.resolve() == (carpeta / "Prueba_agujeros.png").resolve()
                         else "Imagen del usuario; cantidad real de agujeros no verificada"))
    resultados(args.salida, imagen, marcada, agujeros, ["id", "area", "x", "y"], reporte)
    png(args.salida / "mascara_binaria.png", binaria)
    np.savez_compressed(args.salida / "etiquetas_agujeros.npz", etiquetas=etiquetas)


if __name__ == "__main__":
    main()
