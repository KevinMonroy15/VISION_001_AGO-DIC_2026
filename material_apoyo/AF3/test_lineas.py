"""Pruebas independientes de las fotografias para Hough y RANSAC."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "2132154_Amarrillo_N1_AF3" / "Lineas Rectas"))
from lineas_rectas import hough, ransac, segmento


class LineasTest(unittest.TestCase):
    def test_lineas_con_ruido(self):
        for tipo in ("horizontal", "vertical", "diagonal"):
            imagen = np.zeros((120, 120), dtype=np.uint8)
            if tipo == "horizontal":
                imagen[50, 10:110] = 255
            elif tipo == "vertical":
                imagen[10:110, 50] = 255
            else:
                imagen[np.arange(10, 110), np.arange(10, 110)] = 255
            rng = np.random.default_rng(7)
            imagen[rng.integers(0, 120, 50), rng.integers(0, 120, 50)] = 255
            original = imagen.copy()
            for lineas in (hough(imagen, votos=40, longitud=50, max_lineas=1)[0],
                           ransac(imagen, longitud=50, max_lineas=1, iteraciones=200)):
                self.assertEqual(len(lineas), 1, tipo)
                l = lineas[0]
                if tipo == "horizontal":
                    self.assertLess(max(abs(l["y1"] - 50), abs(l["y2"] - 50)), 2)
                elif tipo == "vertical":
                    self.assertLess(max(abs(l["x1"] - 50), abs(l["x2"] - 50)), 2)
                else:
                    self.assertLess(max(abs(l["x1"] - l["y1"]), abs(l["x2"] - l["y2"])), 2)
                self.assertGreater(l["longitud"], 90)
            np.testing.assert_array_equal(original, imagen)

    def test_vacia_y_un_pixel(self):
        imagen = np.zeros((30, 30), dtype=np.uint8)
        for _ in range(2):
            self.assertEqual(hough(imagen)[0], [])
            self.assertEqual(ransac(imagen), [])
            imagen[2, 2] = 255

    def test_no_une_segmentos_separados(self):
        x = np.r_[np.arange(20), np.arange(80, 100)]
        puntos = np.column_stack((x, np.zeros(len(x))))
        self.assertIsNone(segmento(puntos, np.array([0., 1.]), 0, longitud=30))

    def test_binaria_invalida(self):
        with self.assertRaises(ValueError):
            hough(np.full((5, 5), 100, dtype=np.uint8))
        with self.assertRaises(ValueError):
            ransac(np.zeros((5, 5, 3), dtype=np.uint8))

    def test_ransac_reproducible(self):
        imagen = np.zeros((100, 100), dtype=np.uint8)
        imagen[40, 5:95] = 255
        self.assertEqual(ransac(imagen, iteraciones=100), ransac(imagen, iteraciones=100))

    def test_orientacion_del_gradiente(self):
        imagen = np.zeros((100, 100), dtype=np.uint8)
        imagen[40, 5:95] = 255
        correctas = np.tile([0., 1.], (90, 1))
        incorrectas = np.tile([1., 0.], (90, 1))
        self.assertEqual(len(hough(imagen, normales=correctas)[0]), 1)
        self.assertEqual(len(ransac(imagen, normales=correctas, iteraciones=100)), 1)
        self.assertEqual(hough(imagen, normales=incorrectas)[0], [])
        self.assertEqual(ransac(imagen, normales=incorrectas, iteraciones=100), [])


if __name__ == "__main__":
    unittest.main()
