# 15 - Filtro Orden Rango

Sigue la diapositiva 52: ordenar ascendentemente los nueve valores de una ventana 3 x 3 y seleccionar el de posicion rango.

Se eligio rango = 3 para distinguirlo de la mediana. Puede cambiarse entre 1 y 9: 1 selecciona el minimo, 5 la mediana y 9 el maximo. El indice de Python es rango - 1.

Se conserva el borde de un pixel. El rango elegido puede oscurecer o aclarar detalles, y su resistencia a valores atipicos depende de la posicion seleccionada.

## Ejecutar desde esta carpeta

```powershell
uv run --with opencv-python filtro_orden_rango.py
```

O con Python:

```powershell
python -m pip install -r requirements.txt
python filtro_orden_rango.py
```

## Entrada y salida

- Entrada: ../04 - Escala Grises/resultados/Carro_grises.png.
- Salida principal: resultados/Carro_orden_rango.png.

Se conserva el archivo original. Cada ejecucion reemplaza los resultados de esta actividad. No se modifica el tamano de la imagen. 

El calculo se escribe con ciclos, listas y operaciones basicas. OpenCV lee y codifica las imagenes. No se importa NumPy directamente; OpenCV lo utiliza internamente.
