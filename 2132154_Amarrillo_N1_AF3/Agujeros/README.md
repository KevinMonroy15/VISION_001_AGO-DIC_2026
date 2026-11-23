# AF3 - Agujeros

Entrada: Prueba_agujeros.png. Es una imagen sintetica creada para verificar tres huecos conocidos y una figura abierta; no es material proporcionado por el profesor.

## Ejecutar desde esta carpeta

    uv run --with opencv-python python -B agujeros.py
    uv run --with opencv-python python -B agujeros.py otra_imagen.png --umbral 127 --salida resultados/otra

Si los objetos son oscuros sobre fondo claro, agregar --invertir.

Alternativa: python -m pip install -r requirements.txt y python -B agujeros.py. Conservar ../utilidades.py.

## Definicion y metodo

Un agujero es una componente de fondo que queda encerrada y no toca el marco. No es cualquier mancha oscura de una fotografia.

Se convierte a grises y se umbraliza: con la configuracion normal, intensidad mayor que 127 es objeto blanco; lo demas es fondo negro. Se conserva la resolucion para no alterar la conectividad por redimensionamiento.

Se recorren las componentes negras mediante una pila. El fondo utiliza cuatro vecinos y el objeto se interpreta con ocho vecinos: esta convencion complementaria evita la ambiguedad de conexiones diagonales. Las componentes que tocan el marco se excluyen. Las restantes reciben un identificador, un area y un centroide.

El crecimiento esta programado explicitamente, sin floodFill ni connectedComponents. No se eliminan huecos pequenos.

## Salidas y verificacion

entrada.png, mascara_binaria.png, detecciones.png, detecciones.csv, etiquetas_agujeros.npz y reporte.json. Los agujeros se rellenan en rojo y numeran. El CSV contiene area y centroide x,y.

Resultado esperado y obtenido: tres agujeros. La figura abierta a la derecha no se cuenta. Las pruebas comprueban tambien conexiones diagonales y fondos uniformes. El generador de la imagen se conserva fuera de la entrega, en material_apoyo/AF3/crear_prueba_agujeros.py.

## Referencias y limites

Davies, Computer Vision, 5a ed., capitulo 8: conectividad, etiquetado y analisis de formas binarias. El conteo depende de la binarizacion y de la convencion de conectividad; un mal umbral puede cerrar entradas o crear agujeros. Falta validar con la imagen del profesor si despues proporciona una.

Cada ejecucion reemplaza la carpeta de salida seleccionada y conserva la imagen original.
