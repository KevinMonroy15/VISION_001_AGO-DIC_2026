# Shifting horizontal: simulacion de iluminacion

Esta version sustituye el desplazamiento espacial por una rampa de intensidad. Mantiene cada pixel en su posicion y simula mayor iluminacion desde izquierda, disminuyendo hacia derecha.

Es una aproximacion visual solicitada, inspirada en la rampa de iluminacion del video https://www.youtube.com/watch?v=_Vo9Vcecwo0 (desde 0:38). No implementa el calculo de profundidad por cociente de dos fotografias ni phase shifting con tres capturas. Tampoco es una formula confirmada del profesor.

## Programas por direccion

La luz disminuye desde el origen hacia el destino. Cada programa es independiente y genera su propia imagen en resultados.

| Programa | Direccion de mayor a menor intensidad |
| --- | --- |
| shifting_h.py | izquierda a derecha |
| shifting_h_derecha_izquierda.py | derecha a izquierda |

Ejecuta cualquiera con `uv run --with opencv-python nombre_del_programa.py`. Su salida se llama `Carro_nombre_del_programa.png`.

## Formula

- posicion = j / max(ancho - 1, 1)
- factor = 1 - (1 - minimo) * posicion
- salida[i, j] = round(imagen[i, j] * factor)

minimo = 0.35 conserva el 35 % de la intensidad en el extremo oscuro; el extremo iluminado conserva el 100 %. La division usa la posicion dentro de la imagen, no el cociente entre pixeles vecinos. El maximo con 1 evita dividir entre cero en imagenes de una fila o columna.

Ejemplo: un pixel de intensidad 200 produce 200 con factor 1, 135 con factor 0.675 y 70 con factor 0.35. Con minimo = 1 no hay cambio.

Se usan dos ciclos y una matriz de salida independiente. La rampa afecta tambien al fondo y no calcula nuevas sombras, volumen ni la direccion fisica del sol.

## Ejecutar desde esta carpeta

```powershell
uv run --with opencv-python shifting_h.py
```

O instalar requirements.txt y ejecutar python shifting_h.py.

- Entrada: ../04 - Escala Grises/resultados/Carro_grises.png.
- Salida: resultados/Carro_shifting_h.png.

Cada ejecucion actualiza la salida y conserva la imagen original. Solo se importan cv2 y Path; no se importa NumPy directamente.
