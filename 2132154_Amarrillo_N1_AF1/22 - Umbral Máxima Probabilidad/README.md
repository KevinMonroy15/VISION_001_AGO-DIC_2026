# 22 - Umbral Máxima Probabilidad

La diapositiva 64 muestra la densidad gaussiana p_i(x). Se modelan dos clases por sus medias y varianzas. Se busca entre sus medias el entero T donde las probabilidades ponderadas P0*p0(T) y P1*p1(T) sean lo mas parecidas posible, usando logaritmos para evitar subdesbordamiento.

Como no se proporcionaron muestras etiquetadas, se estiman las clases a partir del histograma: se empieza con la media global y se actualiza el corte al promedio de las medias de ambas clases hasta estabilizar su parte entera. Los pesos son las proporciones de pixeles de las clases estimadas. No es un entrenamiento supervisado ni una garantia de ajuste gaussiano.

Se fija un minimo de 1 para cada varianza para poder procesar clases constantes. Se elige la primera intensidad en caso de empate. Si no hay cruce exacto, se usa la mayor igualdad entre las medias; es una aproximacion discreta. Una imagen constante produce negro.

La condicion de igualdad de probabilidades gaussianas aparece en E. R. Davies, Computer Vision, seccion 4.5.3 (ecuaciones 4.18-4.20). Esta implementacion agrega una estimacion sencilla de parametros y busqueda discreta.
Referencia: https://aw.gsais.kyoto-u.ac.jp/wiki/lib/exe/fetch.php?media=public%3Acomputer-vision.pdf

## Ejecutar desde esta carpeta

```powershell
uv run --with opencv-python umbral_maxima_probabilidad.py
```

O con Python:

```powershell
python -m pip install -r requirements.txt
python umbral_maxima_probabilidad.py
```

## Entrada y salida

- Entrada: ../04 - Escala Grises/resultados/Carro_grises.png.
- Salida principal: resultados/Carro_umbral_maxima_probabilidad.png.
- histograma.txt: frecuencias de las 256 intensidades.
- umbral.txt: umbral seleccionado y regla de binarizacion.

Se conserva el archivo original. Cada ejecucion reemplaza los resultados de esta actividad. No se modifica el tamano de la imagen. La regla final es: pixel > T produce 255; pixel <= T produce 0.

El calculo se escribe con ciclos, listas y operaciones basicas. OpenCV lee y codifica las imagenes. No se importa NumPy directamente; OpenCV lo utiliza internamente.
