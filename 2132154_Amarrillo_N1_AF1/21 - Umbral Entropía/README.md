# 21 - Umbral Entropía

La diapositiva 64 nombra el metodo sin desarrollar la formula. Se elige la variante de maxima entropia de Kapur, Sahoo y Wong.

Para cada T divide el histograma en dos clases, normaliza las frecuencias dentro de cada clase y calcula H = -sum(p*ln(p)). Elige el T que maximiza H0+H1.

Omite frecuencias cero antes del logaritmo y clases vacias. En empate conserva el primer T. En una imagen constante usa su intensidad como umbral y produce negro.

Referencia: https://www.sciencedirect.com/science/article/pii/0734189X85901252

## Ejecutar desde esta carpeta

```powershell
uv run --with opencv-python umbral_entropia.py
```

O con Python:

```powershell
python -m pip install -r requirements.txt
python umbral_entropia.py
```

## Entrada y salida

- Entrada: ../04 - Escala Grises/resultados/Carro_grises.png.
- Salida principal: resultados/Carro_umbral_entropia.png.
- histograma.txt: frecuencias de las 256 intensidades.
- umbral.txt: umbral seleccionado y regla de binarizacion.

Se conserva el archivo original. Cada ejecucion reemplaza los resultados de esta actividad. No se modifica el tamano de la imagen. La regla final es: pixel > T produce 255; pixel <= T produce 0.

El calculo se escribe con ciclos, listas y operaciones basicas. OpenCV lee y codifica las imagenes. No se importa NumPy directamente; OpenCV lo utiliza internamente.
