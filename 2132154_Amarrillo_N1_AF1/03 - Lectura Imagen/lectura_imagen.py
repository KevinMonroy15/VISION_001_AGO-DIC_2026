"""Actividad 03: lectura de imagen y matrices RGB con OpenCV."""
from pathlib import Path
import cv2


def main():
    carpeta = Path(__file__).resolve().parent
    ruta = carpeta / "Carro.jpeg"

    # OpenCV lee en orden BGR: azul, verde y rojo.
    imagen = cv2.imread(str(ruta), cv2.IMREAD_COLOR)
    if imagen is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {ruta}")

    matriz_b, matriz_g, matriz_r = cv2.split(imagen)
    matriz_rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
    alto, ancho, canales = matriz_rgb.shape

    print(f"Imagen: {ruta.name}")
    print(f"Dimensiones: {alto} filas x {ancho} columnas")
    print(f"Forma RGB: {matriz_rgb.shape}")
    print(f"Tipo: {matriz_rgb.dtype}; intensidades de 0 a 255")
    print(f"Pixel superior izquierdo [R, G, B]: {matriz_rgb[0, 0]}")
    print(f"Pixel central [R, G, B]: {matriz_rgb[alto // 2, ancho // 2]}")

    salida = carpeta / "resultados"
    salida.mkdir(exist_ok=True)
    for nombre, matriz in (("R", matriz_r), ("G", matriz_g), ("B", matriz_b)):
        # Guardar con Python: una linea por fila, valores separados por espacios.
        with (salida / f"matriz_{nombre}.txt").open("w", encoding="utf-8") as archivo:
            for fila in matriz:
                archivo.write(" ".join(str(int(valor)) for valor in fila) + "\n")
        print(f"\nMuestra 5 x 5 del canal {nombre}:")
        print(matriz[:5, :5])
    print(f"\nMatrices completas guardadas en: {salida}")


if __name__ == "__main__":
    main()
