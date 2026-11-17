# 16 - Umbral 2

Se interpreta "2" como 2 niveles de salida, con 1 cortes. Se divide el intervalo 0..255 en bloques de ancho 128.

grupo = pixel // 128
salida = round(grupo * 255 / 1)

Cortes: 128.
Niveles de salida: 0, 255.

La igualdad con un corte pertenece al intervalo superior. Para 2 niveles equivale a la regla de la diapositiva 44 con T = 127: pixel > 127 produce 255. Los niveles multiples son una extension uniforme; la presentacion no fija otros cortes.

## Ejecutar desde esta carpeta

```powershell
uv run --with opencv-python umbral_2.py
```

O con Python:

```powershell
python -m pip install -r requirements.txt
python umbral_2.py
```

## Entrada y salida

- Entrada: ../04 - Escala Grises/resultados/Carro_grises.png.
- Salida principal: resultados/Carro_umbral_2.png.

Se conserva el archivo original. Cada ejecucion reemplaza los resultados de esta actividad. No se modifica el tamano de la imagen. 

El calculo se escribe con ciclos, listas y operaciones basicas. OpenCV lee y codifica las imagenes. No se importa NumPy directamente; OpenCV lo utiliza internamente.
