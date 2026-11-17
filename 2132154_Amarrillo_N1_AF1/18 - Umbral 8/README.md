# 18 - Umbral 8

Se interpreta "8" como 8 niveles de salida, con 7 cortes. Se divide el intervalo 0..255 en bloques de ancho 32.

grupo = pixel // 32
salida = round(grupo * 255 / 7)

Cortes: 32, 64, 96, 128, 160, 192, 224.
Niveles de salida: 0, 36, 73, 109, 146, 182, 219, 255.

La igualdad con un corte pertenece al intervalo superior. Para 2 niveles equivale a la regla de la diapositiva 44 con T = 127: pixel > 127 produce 255. Los niveles multiples son una extension uniforme; la presentacion no fija otros cortes.

## Ejecutar desde esta carpeta

```powershell
uv run --with opencv-python umbral_8.py
```

O con Python:

```powershell
python -m pip install -r requirements.txt
python umbral_8.py
```

## Entrada y salida

- Entrada: ../04 - Escala Grises/resultados/Carro_grises.png.
- Salida principal: resultados/Carro_umbral_8.png.

Se conserva el archivo original. Cada ejecucion reemplaza los resultados de esta actividad. No se modifica el tamano de la imagen. 

El calculo se escribe con ciclos, listas y operaciones basicas. OpenCV lee y codifica las imagenes. No se importa NumPy directamente; OpenCV lo utiliza internamente.
