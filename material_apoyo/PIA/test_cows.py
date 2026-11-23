import csv
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'2132154_Amarrillo_N1_PIA/prototipo'))
import cows
from pia import Seguimiento
from revision import leer_revisiones


class CowsTests(unittest.TestCase):
    def test_detecta_color_no_fondo_gris(self):
        imagen = np.full((100, 100, 3), 120, np.uint8)
        self.assertEqual(len(cows.detectar_color(imagen)[0]), 0)
        imagen[20:40, 20:45] = [0, 0, 255]
        imagen[60:80, 60:85] = [255, 0, 255]
        candidatos, _, _ = cows.detectar_color(imagen)
        self.assertEqual(len(candidatos), 2)
        self.assertTrue(all(np.isfinite(d['dct']).all() for d in candidatos))
        gt = np.zeros((100, 100), np.uint16)
        gt[20:40, 20:45] = 1001
        gt[60:80, 60:85] = 1002
        tabla, ids = cows.ious(candidatos, gt)
        self.assertEqual(ids, [1001, 1002])
        self.assertEqual(len(cows.emparejar(tabla)), 2)
        self.assertTrue(all(v == 1 for _,_,v in cows.emparejar(tabla)))

    def test_no_cuenta_duplicados_como_aciertos(self):
        matches = cows.emparejar(np.array([[.8], [.9], [.1]]))
        self.assertEqual(matches, [(1, 0, .9)])
        self.assertEqual(cows.emparejar(np.empty((0, 2))), [])
        self.assertEqual(cows.emparejar(np.empty((2, 0))), [])

    def test_fusion_de_dos_objetos_no_da_dos_aciertos(self):
        self.assertEqual(len(cows.emparejar(np.array([[.5, .5]]))), 1)

    def test_rechaza_frame_repetido(self):
        tracker = Seguimiento()
        tracker.actualizar(0, [])
        with self.assertRaises(ValueError):
            tracker.actualizar(0, [])

    def test_anotacion_preserva_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'mask.png'
            mask = np.zeros((20, 20), np.uint16)
            mask[5:15, 5:15] = 1080
            cows.escribir_png(path, mask)
            resized = cows.anotacion(path, (10, 10, 3))
            self.assertEqual(set(np.unique(resized)), {0, 1080})

    def test_revision_rechaza_fuga_y_duplicados(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'revisiones.csv'
            fila = dict(clip='1535920', particion='train', frame=0, candidato=0,
                        etiqueta_objeto_revisada='1', **{f'dct{k}':0 for k in range(7)})
            def guardar(filas):
                with path.open('w', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=fila.keys())
                    writer.writeheader()
                    writer.writerows(filas)
            guardar([fila])
            with self.assertRaises(ValueError):
                leer_revisiones([path])
            fila['particion'] = 'test'
            guardar([fila])
            self.assertEqual(leer_revisiones([path])[0]['particion'], 'test')
            guardar([fila, fila])
            with self.assertRaises(ValueError):
                leer_revisiones([path])


if __name__ == '__main__':
    unittest.main()
