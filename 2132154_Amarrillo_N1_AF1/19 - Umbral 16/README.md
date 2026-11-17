# 19 - Umbral 16

Se interpreta "16" como 16 niveles de salida, con 15 cortes. Se divide el intervalo 0..255 en bloques de ancho 16.

grupo = pixel // 16
salida = round(grupo * 255 / 15)

Cortes: 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240.
Niveles de salida: 0, 17, 34, 51, 68, 85, 102, 119, 136, 153, 170, 187, 204, 221, 238, 255.

La igualdad con un corte pertenece al intervalo superior. Para 2 niveles equivale a la regla de la diapositiva 44 con T = 127: pixel > 127 produce 255. Los niveles multiples son una extension uniforme; la presentacion no fija otros cortes.

## Ejecutar desde esta carpeta

```powershell
uv run --with opencv-python umbral_16.py
```

O con Python:

```powershell
python -m pip install -r requirements.txt
python umbral_16.py
```

## Entrada y salida

- Entrada: ../04 - Escala Grises/resultados/Carro_grises.png.
- Salida principal: resultados/Carro_umbral_16.png.

Se conserva el archivo original. Cada ejecucion reemplaza los resultados de esta actividad. No se modifica el tamano de la imagen. 

El calculo se escribe con ciclos, listas y operaciones basicas. OpenCV lee y codifica las imagenes. No se importa NumPy directamente; OpenCV lo utiliza internamente.
