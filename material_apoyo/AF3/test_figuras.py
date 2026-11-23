"""Verificacion de las cinco actividades con geometria conocida."""
import sys
import unittest
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "2132154_Amarrillo_N1_AF3"))
from Circulos.circulos import detectar as circulos
from Elipses.elipses import ajustar, detectar as elipses
from Esquinas.esquinas import detectar as esquinas
from Poligonos.poligonos import poligono_cerrado, detectar as poligonos
from Agujeros.agujeros import detectar as agujeros
from crear_prueba_agujeros import crear


class FigurasTest(unittest.TestCase):
    def test_circulo_con_radio_conocido(self):
        gris = np.zeros((120, 120), dtype=np.uint8)
        cv2.circle(gris, (60, 60), 24, 255, -1)
        gris = cv2.GaussianBlur(gris, (5, 5), 1)
        borde = cv2.Canny(gris, 60, 120, L2gradient=True)
        encontrados, _ = circulos(gris, borde, 20, 28)
        self.assertTrue(any(np.hypot(q["x"]-60, q["y"]-60) <= 2 and abs(q["radio"]-24) <= 2 for q in encontrados))
        self.assertEqual(circulos(np.zeros_like(gris), np.zeros_like(gris), 5, 10)[0], [])
        with self.assertRaises(ValueError):
            circulos(gris, borde, 20, 10)

    def test_elipse_rotada(self):
        t = np.linspace(0, 2*np.pi, 200, endpoint=False)
        theta = np.deg2rad(35)
        rotacion = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        puntos = np.c_[60*np.cos(t), 25*np.sin(t)] @ rotacion.T + [120, 90]
        e = ajustar(puntos)
        self.assertIsNotNone(e)
        np.testing.assert_allclose([e["x"], e["y"], e["semieje_mayor"], e["semieje_menor"], e["angulo"]],
                                   [120, 90, 60, 25, 35], atol=1e-5)
        self.assertIsNone(ajustar(np.ones((20, 2))))
        self.assertEqual(elipses(np.zeros((100, 100), np.uint8)), [])

    def test_esquinas_cuadrado_y_superficie_uniforme(self):
        gris = np.zeros((100, 100), np.uint8)
        gris[20:80, 20:80] = 255
        puntos, _ = esquinas(gris)
        self.assertEqual(len(puntos), 4)
        for x, y in [(20, 20), (79, 20), (20, 79), (79, 79)]:
            self.assertTrue(any(np.hypot(p["x"]-x, p["y"]-y)<5 for p in puntos))
        self.assertEqual(esquinas(np.full((100, 100), 100, np.uint8))[0], [])
        gris[:, 50:] = 255
        gris[:, :50] = 0
        self.assertEqual(esquinas(gris)[0], [])

    def test_aproximacion_poligonal(self):
        rectangulo = np.r_[np.c_[np.arange(10, 90), np.full(80, 10)],
                            np.c_[np.full(80, 90), np.arange(10, 90)],
                            np.c_[np.arange(90, 10, -1), np.full(80, 90)],
                            np.c_[np.full(80, 10), np.arange(90, 10, -1)]]
        self.assertEqual(len(poligono_cerrado(rectangulo, 2)), 4)
        mascara = np.zeros((150, 150), np.uint8)
        cv2.fillPoly(mascara, [np.array([[20, 120], [75, 20], [130, 120]])], 255)
        self.assertEqual(len(poligonos(mascara)[0][1]), 3)
        self.assertEqual(poligonos(np.zeros_like(mascara)), [])

    def test_tres_huecos_y_figura_abierta(self):
        imagen = crear()
        original = imagen.copy()
        encontrados, etiquetas = agujeros(imagen)
        self.assertEqual(len(encontrados), 3)
        self.assertEqual(sum(q["area"] for q in encontrados), np.count_nonzero(etiquetas))
        self.assertFalse(etiquetas[:, 450:].any())
        np.testing.assert_array_equal(imagen, original)

    def test_conectividad_y_casos_limite(self):
        for valor in (0, 255):
            self.assertEqual(agujeros(np.full((5, 5), valor, np.uint8))[0], [])
        mascara = np.full((3, 3), 255, np.uint8)
        mascara[0, 0] = mascara[1, 1] = 0
        self.assertEqual(len(agujeros(mascara)[0]), 1)
        mascara[0, 1] = 0
        self.assertEqual(len(agujeros(mascara)[0]), 0)
        with self.assertRaises(ValueError):
            agujeros(np.full((3, 3), 100, np.uint8))


if __name__ == "__main__":
    unittest.main()
