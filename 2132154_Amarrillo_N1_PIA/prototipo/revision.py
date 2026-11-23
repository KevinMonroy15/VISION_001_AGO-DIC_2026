"""Revision opcional por candidato para el prototipo Cacophony."""
import csv
import numpy as np


def leer_revisiones(rutas):
    particiones = {'1486055':'train', '1543027':'train', '1535920':'test', '1543039':'test'}
    registros, vistos = [], set()
    for ruta in rutas:
        with ruta.open(encoding='utf-8-sig', newline='') as archivo:
            for fila in csv.DictReader(archivo):
                etiqueta = fila['etiqueta_objeto_revisada'].strip()
                if not etiqueta:
                    continue
                if etiqueta not in ('0', '1') or fila['clip'] not in particiones:
                    raise ValueError('Etiqueta 0/1 o clip invalido')
                particion = particiones[fila['clip']]
                if fila['particion'] != particion:
                    raise ValueError('No se permite mezclar clips de train y test')
                clave = (fila['clip'], int(fila['frame']), int(fila['candidato']))
                vector = np.array([float(fila[f'dct{k}']) for k in range(7)])
                if clave in vistos or not np.isfinite(vector).all():
                    raise ValueError('Candidato duplicado o vector no finito')
                vistos.add(clave)
                registros.append(dict(clip=fila['clip'], particion=particion, vector=vector, clase=int(etiqueta)))
    return registros


def evaluar(modelo, registros):
    from pia import predecir
    prueba = [r for r in registros if r['particion'] == 'test']
    if not prueba:
        return None
    matriz = np.zeros((2, 2), int)
    for r in prueba:
        matriz[r['clase'], int(predecir(modelo, r['vector']) > .5)] += 1
    return dict(alcance='Solo candidatos revisados, no recall de deteccion',
                matriz_real_por_predicha=matriz.tolist(), n=len(prueba), exactitud=float(np.trace(matriz)/len(prueba)))
