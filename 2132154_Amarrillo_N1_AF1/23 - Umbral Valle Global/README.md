# 23 - Umbral Valle Global

Implementa la aproximacion aritmetica F_j de la diapositiva 64:

F(T) = (max(max(h[0:T])-h[T],0) + max(max(h[T+1:256])-h[T],0)) / 2

h es el histograma. Se buscan las mayores alturas a izquierda y derecha de cada candidato T. La funcion s(u) de la formula significa max(u,0), no el signo de u. Solo se buscan candidatos dentro del intervalo de intensidades presentes.

Se elige el maximo F; si varios candidatos empatan, se toma el candidato central de la lista. Si no existe valle positivo, se usa el punto medio del intervalo ocupado y se informa en consola. Una imagen constante produce negro.

Limite: esta es la aproximacion aritmetica mostrada en clase. Puede favorecer depresiones apoyadas principalmente por un solo pico. Davies desarrolla despues una variante geometrica y suavizado para el GVM completo; no se presentan aqui como si fueran la misma formula.
Referencia: E. R. Davies, Computer Vision, seccion 4.6, ecuacion 4.22.
https://aw.gsais.kyoto-u.ac.jp/wiki/lib/exe/fetch.php?media=public%3Acomputer-vision.pdf

## Ejecutar desde esta carpeta

```powershell
uv run --with opencv-python umbral_valle_global.py
```

O con Python:

```powershell
python -m pip install -r requirements.txt
python umbral_valle_global.py
```

## Entrada y salida

- Entrada: ../04 - Escala Grises/resultados/Carro_grises.png.
- Salida principal: resultados/Carro_umbral_valle_global.png.
- histograma.txt: frecuencias de las 256 intensidades.
- umbral.txt: umbral seleccionado y regla de binarizacion.

Se conserva el archivo original. Cada ejecucion reemplaza los resultados de esta actividad. No se modifica el tamano de la imagen. La regla final es: pixel > T produce 255; pixel <= T produce 0.

El calculo se escribe con ciclos, listas y operaciones basicas. OpenCV lee y codifica las imagenes. No se importa NumPy directamente; OpenCV lo utiliza internamente.
