"""Comprobaciones pequeñas del flujo RAW, sin afirmar exactitud animal."""
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '2132154_Amarrillo_N1_PIA/prototipo'))
import pia


class PrototipoTests(unittest.TestCase):
    def test_region_y_firma(self):
        frame = np.full((20, 20), 100, dtype=np.uint16)
        frame[7:12, 7:12] = 200
        candidatos, _, umbral, _, _ = pia.detectar(frame)
        self.assertEqual(len(candidatos), 1)
        self.assertEqual(candidatos[0]['area'], 25)
        self.assertGreater(umbral, 100)
        np.testing.assert_allclose(candidatos[0]['firma'], [100, 200, 200, 200])

    def test_marco_y_fondo(self):
        frame = np.zeros((20, 20), np.uint16)
        self.assertEqual(len(pia.detectar(frame)[0]), 0)
        frame[:5, :5] = 100
        candidatos, _, _, _, descartes = pia.detectar(frame)
        self.assertEqual(len(candidatos), 0)
        self.assertEqual(descartes['tocan_marco'], 1)

    def test_dct_y_offset_raw(self):
        base = pia.base_dct(32)
        np.testing.assert_allclose(base @ base.T, np.eye(32), atol=1e-13)
        curva = np.array([10., 20., 30., 40.])
        vector, reconstruida = pia.caracteristicas(curva, 30)
        np.testing.assert_allclose(vector, pia.caracteristicas(curva+28000, 30)[0])
        self.assertEqual(vector.shape, (7,))
        self.assertLess(np.max(np.abs(reconstruida-np.linspace(0, 1, 32))), .03)

    def test_knn(self):
        x = np.array([[0.]*7]*11 + [[10.]*7]*11)
        modelo = pia.entrenar(x, [0]*11+[1]*11)
        self.assertEqual(pia.predecir(modelo, np.zeros(7)), 0)
        self.assertEqual(pia.predecir(modelo, np.full(7, 10)), 1)
        with self.assertRaises(ValueError):
            pia.predecir(modelo, np.zeros(7), k=23)

    def test_seguimiento_ausencias_y_asignacion(self):
        tracker = pia.Seguimiento()
        def detectar(x):
            return dict(centro=np.array([float(x), 0.]), voto=.5)
        primera = [detectar(0)]
        tracker.actualizar(0, primera)
        segunda = [detectar(1), detectar(2)]
        tracker.actualizar(1, segunda)
        self.assertEqual([d['track'] for d in segunda], [1, 2])
        tercera = [detectar(5)]
        tracker.actualizar(5, tercera)
        self.assertEqual(tercera[0]['track'], 1)
        self.assertEqual(tercera[0]['creencia_demo'], .5)
        cuarta = [detectar(10)]
        tracker.actualizar(10, cuarta)
        self.assertNotEqual(cuarta[0]['track'], 1)


if __name__ == '__main__':
    unittest.main()
