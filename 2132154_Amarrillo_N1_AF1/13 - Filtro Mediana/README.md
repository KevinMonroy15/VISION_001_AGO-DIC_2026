# 13 - Filtro Mediana

Mediana clasica: ordenar los nueve valores de la ventana 3 x 3 y elegir el quinto (indice 4). Reduce valores atipicos aislados: un centro 255 rodeado de ocho valores 20 pasa a 20.

La diapositiva 49 llama mediana a otra operacion: limitar el centro entre el minimo y el maximo de sus ocho vecinos. El mismo programa guarda esta variante por separado en Carro_mediana_variante_clase.png. No son operaciones equivalentes: con vecinos [0,10,20,30,40,50,60,200] y centro 100, la mediana da 40 y la variante de clase conserva 100.

Ambas usan la entrada original en cada ventana y conservan el borde de un pixel. En imagenes menores que 3 x 3 se conserva toda la entrada. No se agrega ruido artificial al carro.

## Ejecutar desde esta carpeta

```powershell
uv run --with opencv-python filtro_mediana.py
```

O con Python:

```powershell
python -m pip install -r requirements.txt
python filtro_mediana.py
```

## Entrada y salida

- Entrada: ../04 - Escala Grises/resultados/Carro_grises.png.
- Salida principal: resultados/Carro_mediana.png.

Se conserva el archivo original. Cada ejecucion reemplaza los resultados de esta actividad. No se modifica el tamano de la imagen. 

El calculo se escribe con ciclos, listas y operaciones basicas. OpenCV lee y codifica las imagenes. No se importa NumPy directamente; OpenCV lo utiliza internamente.
