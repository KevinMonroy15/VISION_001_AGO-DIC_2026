# Actividad 08: Aumento y reduccion de brillo

La pagina 37 de la presentacion VC AD26 UT1, 2 muestra la formula Q0 = P0 + beta. P0 es la intensidad de entrada y Q0 la intensidad de salida. Una constante positiva aumenta el brillo; una negativa lo reduce.

## Formulas

En ambos programas beta = 40 es la magnitud del cambio:

- Aumento: salida[i, j] = min(imagen[i, j] + beta, 255).
- Reduccion: salida[i, j] = max(imagen[i, j] - beta, 0).

Se limita el resultado al intervalo de 0 a 255. Antes de operar se convierte cada pixel a int para evitar desbordamientos de los valores de 8 bits.

Cada programa usa dos ciclos para recorrer la escala de grises de la actividad 04. Son independientes y calculan su salida directamente desde esa misma entrada.

Ejemplos con beta = 40:

| Entrada | Aumento | Reduccion |
| --- | --- | --- |
| 0 | 40 | 0 |
| 20 | 60 | 0 |
| 128 | 168 | 88 |
| 240 | 255 | 200 |
| 255 | 255 | 215 |

Puedes cambiar beta por un entero entre 0 y 255. Con 0 ambas salidas son iguales a la entrada. Los valores que se recortan a 0 o 255 pierden detalle; por eso aumentar y luego reducir no siempre recupera la imagen original.

## Ejecutar desde esta carpeta

```powershell
uv run --with opencv-python aumento_brillo.py
uv run --with opencv-python reduccion_brillo.py
```

O con Python:

```powershell
python -m pip install -r requirements.txt
python aumento_brillo.py
python reduccion_brillo.py
```

## Entrada y salida

- Entrada: ../04 - Escala Grises/resultados/Carro_grises.png. Ejecuta primero la actividad 04 si no existe.
- Salida con aumento: resultados/Carro_brillo_aumentado.png.
- Salida con reduccion: resultados/Carro_brillo_reducido.png.

El original se conserva. Cada programa reemplaza solamente su propia salida. La consola muestra la formula, beta, las dimensiones y el pixel central antes y despues. Las comprobaciones internas verifican las dimensiones y el sentido del cambio de intensidad.

El aumento coincide con el aclarado de la actividad 05, que se ajusto para conservar visible el carro sumando 40.

Solo se importa cv2 y Path de la biblioteca estandar. OpenCV utiliza NumPy internamente, pero el programa no lo importa directamente.
