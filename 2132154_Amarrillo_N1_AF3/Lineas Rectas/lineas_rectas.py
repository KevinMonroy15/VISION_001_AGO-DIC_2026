"""AF3: deteccion de segmentos mediante Hough y RANSAC explicitos."""
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np


def puntos_borde(binaria):
    if binaria.ndim != 2 or binaria.size == 0 or not np.isin(binaria, [0, 255]).all():
        raise ValueError("Se requiere una imagen binaria 2D, con valores 0 y 255")
    y, x = np.nonzero(binaria)
    return np.column_stack((x, y)).astype(float)


def segmento(puntos, normal, rho, distancia=1.5, longitud=60, salto=5, normales=None):
    compatibles = np.abs(puntos @ normal - rho) <= distancia
    if normales is not None:
        compatibles &= np.abs(normales @ normal) >= np.cos(np.deg2rad(20))
    indices = np.flatnonzero(compatibles)
    if len(indices) < longitud * 0.65:
        return None
    direccion = np.array([-normal[1], normal[0]])
    proyeccion = puntos[indices] @ direccion
    orden = np.argsort(proyeccion)
    indices, proyeccion = indices[orden], proyeccion[orden]
    cortes = np.flatnonzero(np.diff(proyeccion) > salto) + 1
    mejor = None
    for grupo in np.split(np.arange(len(indices)), cortes):
        t0, t1 = proyeccion[grupo[0]], proyeccion[grupo[-1]]
        largo = t1 - t0
        if largo < longitud:
            continue
        cobertura = len(np.unique(np.rint(proyeccion[grupo]).astype(int))) / (int(largo) + 1)
        if cobertura < 0.65:
            continue
        if mejor is None or largo > mejor["longitud"]:
            inicio, fin = rho * normal + t0 * direccion, rho * normal + t1 * direccion
            mejor = dict(x1=float(inicio[0]), y1=float(inicio[1]),
                         x2=float(fin[0]), y2=float(fin[1]), longitud=float(largo),
                         apoyo=len(grupo), cobertura=float(min(1, cobertura)))
    return mejor


def repetido(linea, existentes):
    a = np.array([linea["x1"], linea["y1"]])
    b = np.array([linea["x2"], linea["y2"]])
    direccion = (b - a) / np.linalg.norm(b - a)
    for otra in existentes:
        c = np.array([otra["x1"], otra["y1"]])
        d = np.array([otra["x2"], otra["y2"]])
        v = (d - c) / np.linalg.norm(d - c)
        normal = np.array([-v[1], v[0]])
        if abs(direccion @ v) < np.cos(np.deg2rad(3)):
            continue
        if max(abs((a - c) @ normal), abs((b - c) @ normal)) > 5:
            continue
        p = sorted([float((a - c) @ v), float((b - c) @ v)])
        if min(p[1], np.linalg.norm(d - c)) - max(p[0], 0) > 0.5 * min(linea["longitud"], otra["longitud"]):
            return True
    return False


def hough(binaria, votos=60, longitud=60, max_lineas=20, normales=None):
    puntos = puntos_borde(binaria)
    diagonal = int(np.ceil(np.hypot(*binaria.shape)))
    angulos = np.deg2rad(np.arange(180))
    acumulador = np.zeros((2 * diagonal + 1, 180), dtype=np.int32)
    for k, theta in enumerate(angulos):
        normal = np.array([np.cos(theta), np.sin(theta)])
        votantes = puntos if normales is None else puntos[np.abs(normales @ normal) >= np.cos(np.deg2rad(20))]
        rho = np.rint(votantes @ normal).astype(int)
        acumulador[:, k] = np.bincount(rho + diagonal, minlength=2 * diagonal + 1)
    trabajo = acumulador.copy()
    lineas = []
    # Limite de picos examinados para que las texturas no prolonguen la busqueda.
    for _ in range(500):
        r, k = np.unravel_index(np.argmax(trabajo), trabajo.shape)
        apoyo = int(trabajo[r, k])
        if apoyo < votos or len(lineas) >= max_lineas:
            break
        normal = np.array([np.cos(angulos[k]), np.sin(angulos[k])])
        linea = segmento(puntos, normal, r - diagonal, longitud=longitud, normales=normales)
        if linea is not None and not repetido(linea, lineas):
            linea["votos"] = apoyo
            lineas.append(linea)
        # En los extremos angulares, theta + pi equivale a invertir rho.
        for dk in range(-3, 4):
            kk = k + dk
            rr = r if 0 <= kk < 180 else 2 * diagonal - r
            trabajo[max(0, rr - 5):rr + 6, kk % 180] = 0
    return lineas, acumulador


def ransac(binaria, longitud=60, max_lineas=20, iteraciones=600, semilla=42, normales=None):
    puntos = puntos_borde(binaria)
    generador = np.random.default_rng(semilla)
    restantes = puntos.copy()
    lineas = []
    for _ in range(max_lineas * 3):
        if len(restantes) < max(2, longitud * 0.65) or len(lineas) >= max_lineas:
            break
        # shortcut: hasta 6000 puntos puntuan hipotesis; aumentar para lineas poco representadas.
        seleccion = generador.choice(len(restantes), min(6000, len(restantes)), replace=False)
        muestra = restantes[seleccion]
        mejor, cantidad = None, 0
        for _ in range(iteraciones):
            a, b = muestra[generador.choice(len(muestra), 2, replace=False)]
            delta = b - a
            norma = np.linalg.norm(delta)
            if norma < 5:
                continue
            normal = np.array([-delta[1], delta[0]]) / norma
            rho = a @ normal
            compatible = np.abs(muestra @ normal - rho) <= 1.5
            if normales is not None:
                compatible &= np.abs(normales[seleccion] @ normal) >= np.cos(np.deg2rad(20))
            apoyo = int(np.count_nonzero(compatible))
            if apoyo > cantidad:
                mejor, cantidad = (normal, rho), apoyo
        if mejor is None:
            break
        normal, rho = mejor
        mascara = np.abs(restantes @ normal - rho) <= 1.5
        if normales is not None:
            mascara &= np.abs(normales @ normal) >= np.cos(np.deg2rad(20))
        consenso = restantes[mascara]
        if len(consenso) < 2:
            break
        centro = consenso.mean(axis=0)
        _, _, vectores = np.linalg.svd(consenso - centro, full_matrices=False)
        normal = vectores[-1]
        rho = centro @ normal
        linea = segmento(restantes, normal, rho, longitud=longitud, normales=normales)
        if linea is not None and not repetido(linea, lineas):
            linea["votos"] = cantidad
            lineas.append(linea)
        # Quitar el consenso inicial garantiza avance aun si el ajuste cambia.
        restantes = restantes[~mascara]
        if normales is not None:
            normales = normales[~mascara]
    return lineas


def guardar_png(ruta, imagen):
    correcto, datos = cv2.imencode(".png", imagen)
    if not correcto:
        raise OSError(f"No se pudo codificar {ruta}")
    ruta.write_bytes(datos.tobytes())


def main():
    carpeta = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("imagen", type=Path)
    parser.add_argument("--salida", type=Path, default=carpeta / "resultados")
    parser.add_argument("--votos", type=int, default=60)
    parser.add_argument("--longitud", type=int, default=60)
    parser.add_argument("--max-lineas", type=int, default=20)
    args = parser.parse_args()
    if min(args.votos, args.longitud, args.max_lineas) <= 0:
        parser.error("Votos, longitud y max-lineas deben ser positivos")
    try:
        contenido = args.imagen.read_bytes()
        if not contenido:
            raise ValueError("Archivo vacio")
        original = cv2.imdecode(np.frombuffer(contenido, dtype=np.uint8), cv2.IMREAD_COLOR)
        if original is None:
            raise ValueError("No se pudo leer la imagen")
    except (OSError, ValueError, cv2.error) as error:
        parser.error(str(error))
    escala = min(1.0, 960 / max(original.shape[:2]))
    imagen = cv2.resize(original, (round(original.shape[1] * escala), round(original.shape[0] * escala)),
                        interpolation=cv2.INTER_AREA) if escala < 1 else original.copy()
    grises = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    suavizada = cv2.GaussianBlur(grises, (5, 5), 1.2)
    binaria = cv2.Canny(suavizada, 80, 160, L2gradient=True)
    gx = cv2.Sobel(suavizada, cv2.CV_64F, 1, 0)
    gy = cv2.Sobel(suavizada, cv2.CV_64F, 0, 1)
    normales = np.column_stack((gx[binaria != 0], gy[binaria != 0]))
    normales /= np.maximum(np.linalg.norm(normales, axis=1, keepdims=True), 1e-12)
    args.salida.mkdir(parents=True, exist_ok=True)
    guardar_png(args.salida / "entrada.png", imagen)
    guardar_png(args.salida / "bordes_binarios.png", binaria)
    lineas_h, acumulador = hough(binaria, args.votos, args.longitud, args.max_lineas, normales)
    lineas_r = ransac(binaria, args.longitud, args.max_lineas, normales=normales)
    vista = np.log1p(acumulador.astype(float))
    if vista.max():
        vista *= 255 / vista.max()
    guardar_png(args.salida / "acumulador_hough.png", np.rint(vista).astype(np.uint8))
    for nombre, lineas in [("hough", lineas_h), ("ransac", lineas_r)]:
        marcada = imagen.copy()
        for n, linea in enumerate(lineas, 1):
            a = (round(linea["x1"]), round(linea["y1"]))
            b = (round(linea["x2"]), round(linea["y2"]))
            cv2.line(marcada, a, b, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.putText(marcada, str(n), a, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        guardar_png(args.salida / f"{nombre}.png", marcada)
        with (args.salida / f"{nombre}.csv").open("w", newline="", encoding="utf-8") as archivo:
            escritor = csv.DictWriter(archivo, fieldnames=["x1", "y1", "x2", "y2", "longitud", "apoyo", "cobertura", "votos"])
            escritor.writeheader()
            escritor.writerows(lineas)
    reporte = dict(entrada=str(args.imagen.resolve()), dimensiones_originales=list(original.shape[:2]),
                   dimensiones_procesadas=list(imagen.shape[:2]), umbrales_canny=[80, 160],
                   longitud_minima=args.longitud, votos_hough=args.votos, max_lineas=args.max_lineas,
                   semilla_ransac=42, iteraciones_ransac=600, tolerancia_orientacion_grados=20,
                   pixeles_borde=int(np.count_nonzero(binaria)),
                   lineas_hough=len(lineas_h), lineas_ransac=len(lineas_r),
                   coordenadas="x=columna, y=fila, en entrada.png; base cero")
    (args.salida / "reporte.json").write_text(json.dumps(reporte, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(reporte, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
