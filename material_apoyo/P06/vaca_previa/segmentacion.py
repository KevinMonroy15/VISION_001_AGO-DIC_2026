"""Segmentacion semiautomatica y correccion de la silueta visible."""
import cv2
import numpy as np


# Anotacion aproximada sobre la fotografia, no resultado de deteccion de rectas.
# Solo inicializa GrabCut; los algoritmos de lineas no conocen estos vertices.
POLIGONO = [
    [242,501],[234,480],[235,455],[246,413],[249,367],[249,280],
    [252,238],[262,213],[280,195],[310,184],[361,184],[410,179],
    [447,172],[470,178],[560,178],[630,176],[700,166],[758,153],
    [816,151],[870,159],[917,167],[986,167],[1040,160],[1081,156],
    [1109,141],[1110,126],[1126,117],[1143,120],[1158,137],
    [1165,166],[1185,190],[1201,219],[1222,253],[1243,279],
    [1274,298],[1279,314],[1270,331],[1251,341],[1226,345],
    [1204,337],[1174,342],[1139,335],[1106,335],[1071,333],
    [1048,347],[1031,368],[1015,401],[991,442],[966,475],
    [940,508],[918,527],[892,538],[858,538],[847,566],
    [837,601],[831,635],[832,661],[841,691],[839,705],
    [821,713],[802,708],[794,694],[792,658],[797,624],
    [807,588],[814,552],[811,524],[801,564],[789,607],
    [786,644],[786,678],[799,700],[790,717],[767,721],
    [748,710],[746,693],[752,672],[757,635],[758,596],
    [757,554],[756,521],[758,494],[733,496],[700,509],
    [664,521],[628,535],[595,555],[579,554],[557,542],
    [529,537],[510,529],[486,528],[459,538],[436,547],
    [435,561],[429,571],[422,570],[417,551],[408,553],
    [408,565],[401,574],[394,568],[390,551],[382,549],
    [381,579],[375,607],[382,643],[397,681],[415,703],
    [425,721],[421,734],[400,739],[382,730],[367,713],
    [354,687],[345,655],[335,620],[329,598],[332,645],
    [344,685],[344,705],[327,714],[306,716],[296,707],
    [297,690],[303,663],[301,624],[300,592],[293,564],
    [295,539],[312,504],[303,478],[294,445],[286,407],
    [274,360],[264,307],[262,371],[259,413],[257,451],
    [250,481]
]

# Semillas anatomicas revisadas contra la fotografia: cola y fondo entre patas.
COLA = [[243,470], [244,479], [241,493], [241,498]]
HUECO_PATAS = [[808,590],[803,613],[798,638],[795,663],[794,681],
               [795,691],[797,699],[795,703],[790,692],[789,680],
               [791,657],[795,631],[800,608]]


def silueta_exterior(mascara):
    if mascara.ndim != 2 or not np.isin(mascara, [0, 255]).all():
        raise ValueError('La mascara debe ser binaria: 0 o 255')
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contornos:
        raise ValueError('La mascara esta vacia; agrega la vaca con el pincel')
    mayor = max(contornos, key=cv2.contourArea)
    # Conservar huecos de fondo entre patas: rellenarlos uniria anatomia visible.
    _, etiquetas = cv2.connectedComponents(mascara)
    x, y = mayor.reshape(-1, 2)[0]
    limpia = np.where(etiquetas == etiquetas[y, x], 255, 0).astype(np.uint8)
    info = dict(componentes_antes=len(contornos), componentes_descartados=len(contornos)-1,
                pixeles_descartados=int(np.count_nonzero(limpia != mascara)))
    return limpia, mayor.reshape(-1, 2), info


def segmentar(imagen):
    if imagen.shape[:2] != (864, 1536):
        raise ValueError('La inicializacion incluida corresponde a vaca.png de 1536 x 864. Usa --mascara para otra imagen.')
    inicial = np.zeros(imagen.shape[:2], np.uint8)
    cv2.fillPoly(inicial, [np.array(POLIGONO, np.int32)], 255)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    interior = cv2.erode(inicial, kernel)
    exterior = cv2.dilate(inicial, kernel)
    etiquetas = np.full(inicial.shape, cv2.GC_BGD, np.uint8)
    etiquetas[exterior != 0] = cv2.GC_PR_BGD
    etiquetas[inicial != 0] = cv2.GC_PR_FGD
    etiquetas[interior != 0] = cv2.GC_FGD
    cv2.polylines(etiquetas, [np.array(COLA, np.int32)], False, cv2.GC_FGD, 3)
    cv2.fillPoly(etiquetas, [np.array(HUECO_PATAS, np.int32)], cv2.GC_BGD)
    cv2.setRNGSeed(42)
    cv2.grabCut(imagen, etiquetas, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
    cruda = np.where((etiquetas == cv2.GC_FGD) | (etiquetas == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    return inicial, etiquetas, cruda


def pintar(mascara, inicio, fin, radio, valor):
    cv2.line(mascara, inicio, fin, valor, radio * 2 + 1)
    cv2.circle(mascara, fin, radio, valor, -1)


def vista_editor(imagen, mascara, radio, escala=0.8):
    vista = imagen.copy()
    zona = mascara != 0
    vista[zona] = (vista[zona] * 0.55 + np.array([90, 220, 40]) * 0.45).astype(np.uint8)
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vista, contornos, -1, (255, 255, 255), 1)
    vista = cv2.resize(vista, None, fx=escala, fy=escala)
    panel = np.full((92, vista.shape[1], 3), 28, np.uint8)
    textos = ['P06 | Corregir silueta: verde = vaca',
              'Izquierdo: agregar | Derecho: quitar | Z: deshacer | +/-: pincel | S: guardar | Esc: cancelar',
              f'Radio: {radio} px | Conserva solo anatomia visible. No dibujes partes ocultas.']
    for y, texto in zip([24, 51, 78], textos):
        cv2.putText(panel, texto, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)
    return np.vstack([panel, vista])


def editar(imagen, mascara):
    nombre = 'P06 - Corregir silueta'
    trabajo = mascara.copy()
    historial, trazos = [], []
    estado = dict(radio=8, valor=None, anterior=None)
    escala = min(0.8, 1200 / imagen.shape[1])

    def raton(evento, x, y, flags, parametro):
        if evento in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
            estado['valor'] = None
            return
        if y < 92:
            return
        punto = (int(np.clip(x / escala, 0, imagen.shape[1]-1)),
                 int(np.clip((y-92) / escala, 0, imagen.shape[0]-1)))
        if evento in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            historial.append(trabajo.copy())
            estado['valor'] = 255 if evento == cv2.EVENT_LBUTTONDOWN else 0
            estado['anterior'] = punto
            trazos.append(dict(valor=estado['valor'], radio=estado['radio'], puntos=[]))
        if estado['valor'] is not None:
            pintar(trabajo, estado['anterior'], punto, estado['radio'], estado['valor'])
            trazos[-1]['puntos'].append(list(punto))
            estado['anterior'] = punto

    cv2.namedWindow(nombre, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(nombre, raton)
    try:
        while True:
            cv2.imshow(nombre, vista_editor(imagen, trabajo, estado['radio'], escala))
            tecla = cv2.waitKey(30) & 0xff
            if tecla in (ord('s'), ord('S')):
                return trabajo, trazos
            if tecla == 27 or cv2.getWindowProperty(nombre, cv2.WND_PROP_VISIBLE) < 1:
                return mascara.copy(), []
            if tecla in (ord('z'), ord('Z')) and historial:
                trabajo[:] = historial.pop()
                trazos.pop()
                estado['valor'] = None
            if tecla in (ord('+'), ord('=')):
                estado['radio'] = min(60, estado['radio'] + 2)
            if tecla == ord('-'):
                estado['radio'] = max(1, estado['radio'] - 2)
    finally:
        cv2.destroyWindow(nombre)
