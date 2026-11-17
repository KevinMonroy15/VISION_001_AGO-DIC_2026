# Actividad 09: Elongacion y reduccion de contraste

Dos programas independientes usan la escala de grises de la actividad 04. Cada uno recorre filas y columnas con dos ciclos.

## Formula

La pagina 37 de la presentacion VC AD26 UT1, 2 muestra Q0 = P0 * gamma + beta.

Elegimos beta = 128 * (1 - gamma) para mantener fijo el gris 128. Esto equivale a:

salida = 128 + gamma * (pixel - 128)

Se redondea al entero mas cercano y se limita entre 0 y 255. Aqui gamma es el factor de una transformacion lineal, no un exponente de correccion gamma.

- elongacion_contraste.py: gamma = 1.5 y beta = -64. Aleja los tonos del gris 128: los oscuros se oscurecen y los claros se aclaran.
- reduccion_contraste.py: gamma = 0.5 y beta = 64. Acerca los tonos al gris 128 y reduce sus diferencias.

Los valores 1.5, 0.5 y el centro 128 son elecciones para esta actividad, no valores exigidos por la diapositiva.

| Entrada | Elongacion | Reduccion |
| --- | --- | --- |
| 0 | 0 | 64 |
| 64 | 32 | 96 |
| 128 | 128 | 128 |
| 192 | 224 | 160 |
| 255 | 255 | 192 |

La elongacion puede perder detalle por recorte a 0 o 255. La reduccion comprime los tonos; el redondeo puede hacer que intensidades distintas terminen iguales.

## Ejecutar desde esta carpeta

```powershell
uv run --with opencv-python elongacion_contraste.py
uv run --with opencv-python reduccion_contraste.py
```

O con Python:

```powershell
python -m pip install -r requirements.txt
python elongacion_contraste.py
python reduccion_contraste.py
```

## Entrada y salidas

- Entrada: ../04 - Escala Grises/resultados/Carro_grises.png. Ejecuta primero la actividad 04 si no existe.
- Elongacion: resultados/Carro_contraste_elongado.png.
- Reduccion: resultados/Carro_contraste_reducido.png.

Cada programa conserva el original y reemplaza solamente su propia salida. La consola muestra la formula, los parametros y un pixel antes y despues. Las comprobaciones internas verifican las dimensiones y que el gris central se conserve.

Solo se importa cv2 y Path de la biblioteca estandar. OpenCV utiliza NumPy internamente, pero los programas no lo importan directamente.
