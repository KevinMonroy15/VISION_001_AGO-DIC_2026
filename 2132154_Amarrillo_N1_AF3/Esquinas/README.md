# AF3 - Esquinas

Entrada de ejemplo: Carro.jpeg, seleccionada para completar la actividad. No hay una imagen asignada expresamente por el profesor en esta conversacion.

## Ejecutar desde esta carpeta

    uv run --with opencv-python python -B esquinas.py
    uv run --with opencv-python python -B esquinas.py otra_imagen.jpg --calidad 0.05 --separacion 10 --salida resultados/otra

Alternativa: python -m pip install -r requirements.txt y python -B esquinas.py. Conservar ../utilidades.py.

## Metodo

Se reduce proporcionalmente a lado mayor de 960 pixeles. Se calculan derivadas Ix e Iy con Sobel sobre una imagen suavizada. Las sumas ponderadas gaussianas de Ix^2, Ix*Iy e Iy^2 forman la matriz M de segundo momento.

    respuesta = det(M) / traza(M)

La formula se calcula explicitamente, protegiendo la division por cero. Corresponde a la variante det/traza (Noble) discutida en la seccion del operador Harris; no es la formula alternativa det(M)-k*traza(M)^2. No se llama a cornerHarris ni goodFeaturesToTrack.

Se conservan maximos locales superiores al 5 % del maximo global y separados por al menos 10 pixeles. Se excluye un marco de cuatro pixeles y se limita a 200 puntos.

## Salidas

entrada.png, detecciones.png, respuesta.png, detecciones.csv y reporte.json. El CSV registra x, y y respuesta sin normalizar. respuesta.png normaliza para visualizacion.

Resultado incluido: 23 puntos de interes en el carro. Son respuestas locales de esquina: tambien pueden corresponder a textura, intersecciones o cambios de curvatura, no necesariamente vertices geometricos exactos.

## Referencia

Davies, Computer Vision, 5a ed., seccion 6.5, pp. 156-158; matriz de gradientes y cociente determinante/traza. Los parametros de ventana y seleccion son decisiones de esta implementacion.

Las medidas corresponden a entrada.png. Cada ejecucion reemplaza la salida seleccionada sin modificar la fuente.
