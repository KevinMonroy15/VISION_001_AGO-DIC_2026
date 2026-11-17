# 17 - Umbral 4

Se interpreta "4" como 4 niveles de salida, con 3 cortes. Se divide el intervalo 0..255 en bloques de ancho 64.

grupo = pixel // 64
salida = round(grupo * 255 / 3)

Cortes: 64, 128, 192.
Niveles de salida: 0, 85, 170, 255.

La igualdad con un corte pertenece al intervalo superior. Para 2 niveles equivale a la regla de la diapositiva 44 con T = 127: pixel > 127 produce 255. Los niveles multiples son una extension uniforme; la presentacion no fija otros cortes.

## Ejecutar desde esta carpeta

```powershell
uv run --with opencv-python umbral_4.py
```

O con Python:

```powershell
python -m pip install -r requirements.txt
python umbral_4.py
```

## Entrada y salida

- Entrada: ../04 - Escala Grises/resultados/Carro_grises.png.
- Salida principal: resultados/Carro_umbral_4.png.

Se conserva el archivo original. Cada ejecucion reemplaza los resultados de esta actividad. No se modifica el tamano de la imagen. 

El calculo se escribe con ciclos, listas y operaciones basicas. OpenCV lee y codifica las imagenes. No se importa NumPy directamente; OpenCV lo utiliza internamente.
