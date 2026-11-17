# 20 - Umbral Varianza

Implementa la varianza entre clases de la diapositiva 63 (Otsu), sin llamar cv2.threshold.

Para cada T de 0 a 254 separa [0,T] y [T+1,255]. Calcula los pesos w0, w1 y medias mu0, mu1. Selecciona T que maximiza w0*w1*(mu0-mu1)^2, equivalente a la varianza entre clases mostrada.

Omite clases vacias. En empate conserva el primer T. Si la imagen es constante, usa esa intensidad como T y produce negro: no hay dos clases que separar.

## Ejecutar desde esta carpeta

```powershell
uv run --with opencv-python umbral_varianza.py
```

O con Python:

```powershell
python -m pip install -r requirements.txt
python umbral_varianza.py
```

## Entrada y salida

- Entrada: ../04 - Escala Grises/resultados/Carro_grises.png.
- Salida principal: resultados/Carro_umbral_varianza.png.
- histograma.txt: frecuencias de las 256 intensidades.
- umbral.txt: umbral seleccionado y regla de binarizacion.

Se conserva el archivo original. Cada ejecucion reemplaza los resultados de esta actividad. No se modifica el tamano de la imagen. La regla final es: pixel > T produce 255; pixel <= T produce 0.

El calculo se escribe con ciclos, listas y operaciones basicas. OpenCV lee y codifica las imagenes. No se importa NumPy directamente; OpenCV lo utiliza internamente.
