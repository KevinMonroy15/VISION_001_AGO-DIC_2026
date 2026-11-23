# AF3 - Figuras

Cada actividad contiene su programa, entradas, instrucciones y resultados. Conservar la estructura completa: Circulos, Elipses, Esquinas, Poligonos y Agujeros importan utilidades.py desde esta carpeta. Lineas Rectas conserva su programa independiente.

Instalar las dependencias de cualquier requirements.txt con python -m pip install -r requirements.txt. Los ejemplos con uv instalan las mismas dependencias. Ejecutar con python -B evita crear __pycache__.

| Actividad | Entrada | Resultado incluido |
| --- | --- | --- |
| Lineas Rectas | Carro y bosque | Hough: 13 y 18; RANSAC: 20 y 9 |
| Circulos | Infinity room | 200 candidatos, limite alcanzado |
| Elipses | Espacio | 1 elipse central aceptada |
| Esquinas | Carro | 23 puntos |
| Poligonos | Tapete y fresa | 103 y 122 aproximaciones de contornos |
| Agujeros | Prueba sintetica | 3 huecos, verificados |

Los conteos de fotografias son salidas de los algoritmos, no cantidades verdaderas verificadas. Los resultados dependen de los parametros. Las imagenes se reducen proporcionalmente a un lado mayor de 960 pixeles cuando es necesario, excepto Agujeros, que conserva la resolucion.

## Alcance pendiente de confirmar con el profesor

Circulos usa Hough, segun lo indicado. Lineas Rectas usa Hough y RANSAC. Elipses usa ajuste de conicas, no biseccion del diametro ni cuerda-tangente. Poligonos aproxima contornos, sin clasificar objetos. El carro para Esquinas y la prueba sintetica para Agujeros son entradas provisionales elegidas para poder ejecutar y verificar esas actividades.

Los README individuales explican el algoritmo, referencias, parametros y limites. Las pruebas y generadores permanecen en material_apoyo/AF3, fuera de la entrega. No se deben eliminar utilidades.py, las imagenes de entrada ni los archivos necesarios para reproducir las salidas.
