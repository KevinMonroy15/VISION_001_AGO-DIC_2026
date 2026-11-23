"""RANSAC y Hough explicitos sobre un mismo conjunto de puntos (x, y)."""
import time
import numpy as np


def grupos(puntos, normal, rho, distancia, salto):
    indices = np.flatnonzero(np.abs(puntos @ normal - rho) <= distancia)
    if not len(indices):
        return []
    direccion = np.array([-normal[1], normal[0]])
    proyecciones = puntos[indices] @ direccion
    orden = np.argsort(proyecciones)
    indices, proyecciones = indices[orden], proyecciones[orden]
    return np.split(indices, np.flatnonzero(np.diff(proyecciones) > salto) + 1)


def ajustar(puntos):
    centro = puntos.mean(axis=0)
    _, _, vt = np.linalg.svd(puntos - centro, full_matrices=False)
    normal = vt[-1]
    if normal[1] < 0 or (abs(normal[1]) < 1e-12 and normal[0] < 0):
        normal = -normal
    return normal, float(centro @ normal)


def medir(puntos, normal, rho):
    # Mantener rho y theta coherentes incluso si una hipotesis no pudo refinarse.
    if np.arctan2(normal[1], normal[0]) % (2*np.pi) >= np.pi:
        normal, rho = -normal, -rho
    direccion = np.array([-normal[1], normal[0]])
    t = puntos @ direccion
    a, b = rho * normal + t.min() * direccion, rho * normal + t.max() * direccion
    errores = np.abs(puntos @ normal - rho)
    return dict(x1=float(a[0]), y1=float(a[1]), x2=float(b[0]), y2=float(b[1]),
                A=float(normal[0]), B=float(normal[1]), C=-float(rho),
                rho=float(rho), theta_grados=float(np.degrees(np.arctan2(normal[1], normal[0])) % 180),
                angulo_segmento_grados=float(np.degrees(np.arctan2(b[1]-a[1], b[0]-a[0])) % 180),
                longitud=float(np.linalg.norm(b-a)), inliers=len(puntos),
                error_medio=float(errores.mean()), rmse=float(np.sqrt(np.mean(errores**2))),
                error_maximo=float(errores.max()))


def candidatos(puntos, normal, rho, p, refinar=False):
    salida = []
    for grupo in grupos(puntos, normal, rho, p['distancia'], p['salto']):
        if len(grupo) < p['min_inliers']:
            continue
        n, r = ajustar(puntos[grupo]) if refinar else (normal, rho)
        # Tras refinar se vuelve a comprobar la tolerancia y las discontinuidades.
        for subgrupo in grupos(puntos[grupo], n, r, p['distancia'], p['salto']):
            indices = grupo[subgrupo]
            if len(indices) < p['min_inliers']:
                continue
            linea = medir(puntos[indices], n, r)
            if linea['longitud'] >= p['longitud']:
                salida.append((linea, indices))
    return salida


def ransac(puntos, p):
    inicio = time.perf_counter()
    rng = np.random.default_rng(p['semilla'])
    activos = np.arange(len(puntos))
    lineas, registros = [], []
    for ronda in range(p['max_lineas']):
        if len(activos) < max(2, p['min_inliers']):
            break
        restantes = puntos[activos]
        mejor, puntuacion = None, (0, 0.0)
        for intento in range(p['iteraciones']):
            pareja = rng.choice(len(restantes), 2, replace=False)
            a, b = restantes[pareja]
            delta = b-a
            if np.linalg.norm(delta) < 5:
                continue
            normal = np.array([-delta[1], delta[0]]) / np.linalg.norm(delta)
            rho = float(a @ normal)
            opciones = candidatos(restantes, normal, rho, p)
            elegido = max(opciones, key=lambda c: (c[0]['inliers'], c[0]['longitud']), default=None)
            soporte = elegido[0]['inliers'] if elegido else 0
            registros.append(dict(ronda=ronda+1, intento=intento+1,
                                   punto_1=int(activos[pareja[0]]), punto_2=int(activos[pareja[1]]),
                                   A=float(normal[0]), B=float(normal[1]), C=-rho,
                                   consenso_recta=int(np.count_nonzero(np.abs(restantes @ normal-rho) <= p['distancia'])),
                                   soporte_segmento=soporte, puntos_evaluados=len(restantes)))
            if elegido and (soporte, elegido[0]['longitud']) > puntuacion:
                mejor = elegido
                puntuacion = (soporte, elegido[0]['longitud'])
        if mejor is None:
            break
        linea, indices = mejor
        normal, rho = ajustar(restantes[indices])
        refinados = candidatos(restantes, normal, rho, p)
        if refinados:
            linea, indices = max(refinados, key=lambda c: (c[0]['inliers'], c[0]['longitud']))
        linea.update(id=len(lineas)+1, puntos_evaluados=len(restantes),
                     soporte_porcentaje=100*len(indices)/len(restantes),
                     indices=activos[indices].tolist())
        lineas.append(linea)
        conservar = np.ones(len(activos), bool)
        conservar[indices] = False
        activos = activos[conservar]
    return lineas, registros, time.perf_counter()-inicio


def hough(puntos, forma, p):
    inicio = time.perf_counter()
    diagonal = int(np.ceil(np.hypot(*forma)))
    radios = np.arange(-diagonal, diagonal+1, dtype=float)
    angulos = np.deg2rad(np.arange(180, dtype=float))
    acumulador = np.zeros((len(radios), len(angulos)), np.int32)
    for k, theta in enumerate(angulos):
        rho = np.rint(puntos @ np.array([np.cos(theta), np.sin(theta)])).astype(int)
        acumulador[:, k] = np.bincount(rho+diagonal, minlength=len(radios))
    trabajo = acumulador.copy()
    lineas, picos = [], []
    for _ in range(p['max_picos']):
        r, k = np.unravel_index(np.argmax(trabajo), trabajo.shape)
        votos = int(trabajo[r, k])
        if votos < p['votos'] or len(lineas) >= p['max_lineas']:
            break
        normal = np.array([np.cos(angulos[k]), np.sin(angulos[k])])
        opciones = candidatos(puntos, normal, radios[r], p)
        aceptadas = 0
        for linea, indices in sorted(opciones, key=lambda c: c[0]['inliers'], reverse=True):
            # Evita duplicados por soporte compartido, no obliga a cubrir el contorno.
            if any(len(np.intersect1d(indices, otra['indices'])) / min(len(indices), len(otra['indices'])) > 0.5
                   for otra in lineas):
                continue
            linea.update(id=len(lineas)+1, votos=votos, puntos_evaluados=len(puntos),
                         soporte_porcentaje=100*len(indices)/len(puntos), indices=indices.tolist())
            lineas.append(linea)
            aceptadas += 1
            if len(lineas) >= p['max_lineas']:
                break
        picos.append(dict(rho=float(radios[r]), theta_grados=int(k), votos=votos, segmentos_aceptados=aceptadas))
        for dk in range(-2, 3):
            kk = k+dk
            rr = r if 0 <= kk < 180 else 2*diagonal-r
            trabajo[max(0, rr-4):rr+5, kk % 180] = 0
    return lineas, acumulador, picos, time.perf_counter()-inicio


def distancias_segmento(puntos, linea):
    a = np.array([linea['x1'], linea['y1']])
    b = np.array([linea['x2'], linea['y2']])
    v = b-a
    t = np.clip((puntos-a) @ v / (v @ v), 0, 1)
    return np.linalg.norm(puntos-(a+t[:, None]*v), axis=1)


def cobertura(puntos, lineas, tolerancia):
    distancias = np.column_stack([distancias_segmento(puntos, l) for l in lineas]) if lineas else np.empty((len(puntos), 0))
    if not lineas:
        return np.full(len(puntos), np.inf), np.zeros(len(puntos), int), np.zeros(len(puntos), bool)
    mas_cercana = np.argmin(distancias, axis=1)
    minima = distancias[np.arange(len(puntos)), mas_cercana]
    return minima, mas_cercana+1, minima <= tolerancia


def arcos_no_cubiertos(puntos, cubierta):
    pendientes = np.flatnonzero(~cubierta)
    if not len(pendientes):
        return []
    grupos_indices = list(np.split(pendientes, np.flatnonzero(np.diff(pendientes) > 1)+1))
    if len(grupos_indices) > 1 and grupos_indices[0][0] == 0 and grupos_indices[-1][-1] == len(puntos)-1:
        grupos_indices = [np.concatenate([grupos_indices[-1], grupos_indices[0]])] + grupos_indices[1:-1]
    salida = []
    for i, grupo in enumerate(grupos_indices, 1):
        q = puntos[grupo]
        salida.append(dict(id=i, puntos=len(q), inicio_indice=int(grupo[0]), fin_indice=int(grupo[-1]),
                           x_min=int(q[:, 0].min()), y_min=int(q[:, 1].min()),
                           x_max=int(q[:, 0].max()), y_max=int(q[:, 1].max()),
                           longitud_arco=float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum())))
    return salida
