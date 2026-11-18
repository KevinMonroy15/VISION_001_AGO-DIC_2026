"""Pruebas del crecimiento con semilla fija y de las fronteras."""
import unittest
import sys
from pathlib import Path
from unittest.mock import patch
import heapq
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "2132154_Amarrillo_N1_AF2"))
from Vecindarios.vecindarios import segmentar, colorear
from Bordes.bordes import detectar


class ActividadesTest(unittest.TestCase):
    def test_rango_inclusivo_y_orden_de_candidatos(self):
        imagen = np.array([[185, 180, 175, 0], [190, 195, 185, 0]], dtype=np.uint8)
        original = imagen.copy()
        visitas = []
        extraer = heapq.heappop
        def registrar(pendientes):
            pixel = extraer(pendientes)
            visitas.append(pixel)
            return pixel
        with patch("Vecindarios.vecindarios.heapq.heappop", side_effect=registrar):
            etiquetas, regiones = segmentar(imagen)
        np.testing.assert_array_equal(etiquetas, [[1, 1, 1, 2], [1, 1, 1, 2]])
        self.assertEqual(visitas[:5], [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0)])
        self.assertEqual(regiones, [(1, 0, 0, 185, 6), (2, 0, 3, 0, 2)])
        np.testing.assert_array_equal(imagen, original)

    def test_semilla_no_cambia(self):
        etiquetas, _ = segmentar(np.array([[100, 108, 116]], dtype=np.uint8))
        np.testing.assert_array_equal(etiquetas, [[1, 1, 2]])

    def test_rechazado_no_propaga_y_puede_ser_nueva_semilla(self):
        etiquetas, regiones = segmentar(np.array([[185, 0, 185]], dtype=np.uint8))
        np.testing.assert_array_equal(etiquetas, [[1, 2, 3]])
        self.assertEqual([r[2] for r in regiones], [0, 1, 2])

    def test_diagonales(self):
        etiquetas, _ = segmentar(np.array([[185, 0], [0, 185]], dtype=np.uint8))
        np.testing.assert_array_equal(etiquetas, [[1, 2], [2, 1]])

    def test_extremos_del_umbral(self):
        imagen = np.array([[0, 255]], dtype=np.uint8)
        self.assertEqual(len(segmentar(imagen, 0)[1]), 2)
        self.assertEqual(len(segmentar(imagen, 255)[1]), 1)
        self.assertEqual(len(segmentar(np.array([[7]], dtype=np.uint8))[1]), 1)
        for umbral in (-1, 256, 1.5):
            with self.assertRaises(ValueError):
                segmentar(imagen, umbral)

    def test_contra_opencv_semilla_fija(self):
        imagen = np.random.default_rng(42).integers(0, 256, (12, 15), dtype=np.uint8)
        for umbral in (0, 10, 70, 255):
            esperado = np.zeros(imagen.shape, dtype=np.int32)
            mascara = np.zeros((14, 17), dtype=np.uint8)
            numero = 0
            for i in range(12):
                for j in range(15):
                    if esperado[i, j]:
                        continue
                    numero += 1
                    cv2.floodFill(imagen.copy(), mascara, (j, i), 0,
                                  loDiff=umbral, upDiff=umbral,
                                  flags=8 | cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY)
                    esperado[(mascara[1:-1, 1:-1] != 0) & (esperado == 0)] = numero
            resultado, regiones = segmentar(imagen, umbral)
            np.testing.assert_array_equal(resultado, esperado)
            self.assertEqual(sum(r[4] for r in regiones), imagen.size)

    def test_colores_distintos(self):
        colores = colorear(np.arange(1, 1001, dtype=np.int32).reshape(20, 50))
        self.assertEqual(len(np.unique(colores.reshape(-1, 3), axis=0)), 1000)

    def test_bordes_incluyen_diagonal_y_ambos_lados(self):
        etiquetas = np.ones((3, 3), dtype=np.int32)
        etiquetas[0, 0] = 2
        np.testing.assert_array_equal(detectar(etiquetas), [[255, 255, 0], [255, 255, 0], [0, 0, 0]])
        self.assertFalse(detectar(np.ones((1, 1), dtype=np.int32)).any())
        np.testing.assert_array_equal(detectar(np.array([[1, 1, 2, 2]])), [[0, 255, 255, 0]])
        with self.assertRaises(ValueError):
            detectar(np.array([[0, 1]]))


if __name__ == "__main__":
    unittest.main()
