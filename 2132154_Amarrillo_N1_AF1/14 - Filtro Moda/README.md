# 14 - Filtro Moda

Cuenta las frecuencias de los nueve valores en una ventana 3 x 3 y selecciona la intensidad mas frecuente. Un valor aislado 255 rodeado de ocho valores 20 pasa a 20.

Multimodalidad: si varias intensidades tienen la misma frecuencia maxima, elige la mas cercana al pixel central; si la distancia tambien empata, elige la menor. Si todos los valores son distintos, conserva el centro. Esta regla de desempate es una decision explicita de implementacion.

Se conserva el borde de un pixel y se calcula cada ventana desde la entrada original. La diapositiva 51 describe mediana trunca como estimacion de moda; aqui se calcula la moda directamente contando frecuencias.

## Ejecutar desde esta carpeta

```powershell
uv run --with opencv-python filtro_moda.py
```

O con Python:

```powershell
python -m pip install -r requirements.txt
python filtro_moda.py
```

## Entrada y salida

- Entrada: ../04 - Escala Grises/resultados/Carro_grises.png.
- Salida principal: resultados/Carro_moda.png.

Se conserva el archivo original. Cada ejecucion reemplaza los resultados de esta actividad. No se modifica el tamano de la imagen. 

El calculo se escribe con ciclos, listas y operaciones basicas. OpenCV lee y codifica las imagenes. No se importa NumPy directamente; OpenCV lo utiliza internamente.
