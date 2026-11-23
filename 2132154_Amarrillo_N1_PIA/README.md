# PIA: detección y seguimiento con COW_MOTS

**Programa principal:** `prototipo/cows.py`. Se conservó también el flujo RAW de Cacophony en `prototipo/pia.py`. Los datasets se leen sin modificarlos.

## Ejecutar desde la raíz del repositorio

```powershell
& '.venv/Scripts/python.exe' -B '2132154_Amarrillo_N1_PIA/prototipo/cows.py'
```

Procesa las dos secuencias completas de `testing` y aprende exclusivamente de las cinco secuencias de `train`. Cada ejecución crea una carpeta nueva en `prototipo/resultados_cows`. Abre su `index.html` para ver capturas, resultados y enlaces a videos/CSV. Los AVI pueden requerir un reproductor externo.

Primera ejecución completa: [abrir resultados](prototipo/resultados_cows/inicial/index.html).

Resultado inicial comprobado: 2649 muestras de entrenamiento (584 positivas) y 161 frames de prueba, sin ajustar parámetros sobre testing.

| Secuencia de prueba | Frames | Precisión | Recall | IoU global de píxeles |
|---|---:|---:|---:|---:|
| 0003 | 100 | 91.54 % | 76.31 % | 91.50 % |
| 0005 | 61 | 43.62 % | 41.00 % | 37.99 % |

La segunda secuencia muestra una limitación real del baseline. Estos porcentajes miden detección por frame con matching greedy e IoU 0.5; no avance del proyecto ni exactitud de identificación temporal. Se comprobaron todos los frames de ambos videos, los enlaces del informe y la consistencia entre CSV y JSON.

Para una prueba breve agrega `--frames 10`. Para elegir la carpeta agrega `--salida ruta_vacia`. El programa rechaza carpetas con contenido para proteger resultados y revisiones. En otra computadora, instala `prototipo/requirements.txt` en un entorno Python y conserva la estructura del dataset.

## Lo que ya funciona

1. Lectura de imágenes y máscaras uint16; redimensionamiento a máximo 680 píxeles de ancho, con vecino más cercano para mantener los IDs anotados.
2. Detección independiente mediante saturación HSV, umbral 60, cierre morfológico 3×3 y componentes de ocho vecinos, mínimo 20 píxeles.
3. Firma por dilatación y erosiones con cruz, resta de la capa exterior y escala 255. Interpolación a 32 valores y siete coeficientes DCT-II ortonormales.
4. Entrenamiento kNN de once vecinos, normalizado solo con train. Se toma un frame cada veinte. Los candidatos con IoU >= 0.5 son positivos; los de IoU <= 0.1 son negativos. Los ambiguos se excluyen. También se extraen parches de fondo anotado como negativos.
5. Predicción sin consultar la máscara de prueba; después se abre esa máscara únicamente para evaluar.
6. Seguimiento por predicción de movimiento y asociación geométrica, radio 30 píxeles, hasta tres frames ausentes. Voto temporal acumulado como demostración, no probabilidad calibrada.
7. Evaluación de detección por máscara con IoU >= 0.5 y asociación greedy uno a uno: TP, FP, FN, precisión, recall e IoU global de píxeles.
8. Videos a 9 fps de visualización, capturas, máscaras, CSV de detecciones, evaluación por frame y resumen de tracks.
9. Modelo guardado en NPZ con media, escala, clases, vectores y procedencia de entrenamiento; resumen JSON con parámetros y limitaciones. Pruebas automatizadas incluidas.

## Qué falta para la entrega

El flujo principal está programado de principio a fin. No se afirma un “90 %” medido: no hay una lista final aprobada de requisitos del profesor. La etapa pendiente comprende:

- Confirmar que se acepta adaptar el artículo a color renderizado en lugar de temperatura radiométrica. Los PNG no dan Celsius; no se implementa una conversión inventada ni el umbral de 5 °C.
- Separar vacas que aparecen unidas y mejorar objetos pequeños, usando una partición de validación de train para ajustar parámetros. No ajustar contra testing.
- Validar identidad temporal y métricas MOTS con un evaluador oficial; por ahora las métricas son de detección, y los IDs son aproximados.
- Revisar resultados con el profesor y preparar el informe final. Validar en otro escenario si se quiere afirmar generalización.

La saturación aprovecha el color ya presente en estas imágenes; no demuestra reconocimiento general de animales. Los negativos de fondo no representan todas las clases de objetos no animales. Las firmas DCT son de **color**, no firmas térmicas radiométricas. Los tracks no equivalen a individuos únicos, y varias vacas pueden formar un solo componente.

## Cacophony, conservado como alternativa

```powershell
& '.venv/Scripts/python.exe' -B '2132154_Amarrillo_N1_PIA/prototipo/pia.py'
```

Usa cuatro clips en `DataSet/Cacophony`, 120 frames por clip, umbral mediana + 0.2 × máximo(P95 − P5, 1), componentes de cuatro vecinos y área mínima nueve. Genera firma RAW, DCT, kNN, videos, CSV y tracks. No necesita los directorios de auditoría eliminados.

Se volvió a ejecutar sobre 480 frames: [resultados recuperados](prototipo/resultados_cacophony/restaurado/index.html).

Por defecto hereda etiquetas de clip: es una demostración, no una clasificación animal validada. Para usar revisión humana, completa `etiqueta_objeto_revisada` en copias de los CSV: `1` animal, `0` no animal, vacío sin revisar. Pasa las rutas mediante `--revisiones archivo1.csv archivo2.csv`. Se requieren ambas clases y al menos once candidatos de train. Las etiquetas de test se reservan para evaluar candidatos revisados. No se mide recall de animales omitidos y no hay calibración Celsius.

## Pruebas

```powershell
& '.venv/Scripts/python.exe' -B -m unittest discover -s material_apoyo/PIA -p 'test_*.py' -v
```

Comprueban capas, DCT, kNN, detección de color, conservación de IDs uint16, matching sin duplicados, seguimiento y separación train/test en revisiones. No sustituyen la validación del método científico.

Última comprobación: 11 pruebas aprobadas. El reentrenamiento Cacophony con etiquetas humanas queda disponible, pero no se ha validado con anotaciones reales revisadas.
