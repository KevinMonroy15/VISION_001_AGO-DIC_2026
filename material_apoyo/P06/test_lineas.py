"""Pruebas geometricas de P06; fuera de la carpeta de entrega."""
import csv
import json
import sys
import unittest
from pathlib import Path
import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
PROGRAMA = RAIZ/'Lab Vision Act/2132154_Amarrillo_N1_P06/Programa'
sys.path.insert(0,str(PROGRAMA))
from algoritmos import ransac,hough,cobertura,medir
from p06 import leer

P = dict(distancia=1,longitud=25,salto=3,min_inliers=20,max_lineas=8,
         iteraciones=300,semilla=42,votos=20,max_picos=200)


class Geometria(unittest.TestCase):
    def detectar(self, puntos):
        r,_,_=ransac(puntos,P)
        h,ac,_,_=hough(puntos,(220,220),P)
        self.assertEqual(int(ac.sum()),len(puntos)*180)
        self.assertTrue(np.all(ac.sum(axis=0)==len(puntos)))
        return r,h

    def test_horizontal_vertical_diagonal(self):
        t=np.arange(20,151,dtype=float)
        for puntos in [np.column_stack([t,t*0+50]),np.column_stack([t*0+70,t]),np.column_stack([t,t])]:
            with self.subTest(inicio=puntos[0].tolist()):
                for lineas in self.detectar(puntos):
                    self.assertTrue(lineas)
                    self.assertGreaterEqual(cobertura(puntos,lineas,1)[2].mean(),0.95)
                    self.assertLess(lineas[0]['rmse'],1e-8)

    def test_cruz(self):
        t=np.arange(20,151,dtype=float)
        puntos=np.unique(np.vstack([np.column_stack([t,t*0+80]),np.column_stack([t*0+70,t])]),axis=0)
        for lineas in self.detectar(puntos):
            self.assertGreaterEqual(len(lineas),2)
            self.assertGreater(cobertura(puntos,lineas,1)[2].mean(),0.95)

    def test_discontinuidad(self):
        t=np.r_[np.arange(10,61),np.arange(120,181)].astype(float)
        puntos=np.column_stack([t,t*0+50])
        for lineas in self.detectar(puntos):
            self.assertEqual(len(lineas),2)
            self.assertTrue(all(l['longitud']<=61 for l in lineas))

    def test_ruido_y_reproducibilidad(self):
        rng=np.random.default_rng(8)
        t=np.arange(20,151,dtype=float)
        puntos=np.vstack([np.column_stack([t,50+rng.normal(0,0.2,len(t))]),rng.uniform(0,200,(70,2))])
        r,registro,_=ransac(puntos,P)
        r2,registro2,_=ransac(puntos,P)
        self.assertEqual(r,r2)
        self.assertEqual(registro,registro2)
        self.assertTrue(any(l['inliers']>=120 for l in r))
        indices=[i for l in r for i in l['indices']]
        self.assertEqual(len(indices),len(set(indices)))

    def test_rectangulo(self):
        borde=np.zeros((220,220),np.uint8)
        cv2.rectangle(borde,(30,40),(170,160),255,1)
        y,x=np.nonzero(borde)
        for lineas in self.detectar(np.column_stack([x,y]).astype(float)):
            self.assertGreaterEqual(len(lineas),4)

    def test_vacio(self):
        puntos=np.empty((0,2))
        for lineas in self.detectar(puntos):
            self.assertEqual(lineas,[])

    def test_segmento_finito(self):
        linea=dict(x1=0,y1=0,x2=10,y2=0)
        dist,_,cubierta=cobertura(np.array([[5,0],[100,0],[5,2]],float),[linea],1)
        np.testing.assert_allclose(dist,[0,90,2])
        self.assertEqual(cubierta.tolist(),[True,False,False])

    def test_ecuacion_normalizada(self):
        puntos=np.array([[5,0],[5,10]],float)
        l=medir(puntos,np.array([-1.,0.]),-5)
        self.assertAlmostEqual(l['A']**2+l['B']**2,1)
        theta=np.deg2rad(l['theta_grados'])
        np.testing.assert_allclose(puntos @ np.array([np.cos(theta),np.sin(theta)]),l['rho'],atol=1e-8)


class Exportaciones(unittest.TestCase):
    def test_lote_real(self):
        lotes=sorted((PROGRAMA/'resultados').glob('lote_*'))
        self.assertTrue(lotes)
        lote=lotes[-1]
        resumen=json.loads((lote/'resumen.json').read_text(encoding='utf-8'))
        self.assertEqual(resumen['imagenes_procesadas'],15)
        self.assertEqual(resumen['errores'],[])
        for carpeta in sorted(lote.iterdir()):
            if not carpeta.is_dir():
                continue
            with self.subTest(imagen=carpeta.name):
                reporte=json.loads((carpeta/'resultados.json').read_text(encoding='utf-8'))
                p=json.loads((carpeta/'parametros.json').read_text(encoding='utf-8'))
                with (carpeta/'puntos_borde.csv').open(encoding='utf-8-sig') as f:
                    puntos=np.array([[float(r['x']),float(r['y'])] for r in csv.DictReader(f)]).reshape(-1,2)
                bordes=cv2.cvtColor(leer(carpeta/'07_bordes_binarios.png'),cv2.COLOR_BGR2GRAY)
                self.assertTrue(set(np.unique(bordes)).issubset({0,255}))
                self.assertEqual(np.count_nonzero(bordes),len(puntos))
                self.assertTrue(np.all(bordes[puntos[:,1].astype(int),puntos[:,0].astype(int)]==255))
                ac=np.load(carpeta/'hough_acumulador.npz')['votos']
                self.assertTrue(np.all(ac.sum(axis=0)==len(puntos)))
                for metodo,r in reporte['resultados'].items():
                    cubiertos=cobertura(puntos,r['lineas'],p['distancia'])[2]
                    self.assertEqual(int(cubiertos.sum()),r['puntos_cubiertos'])
                    for l in r['lineas']:
                        q=puntos[l['indices']]
                        errores=np.abs(q @ np.array([l['A'],l['B']])+l['C'])
                        self.assertLessEqual(errores.max(),p['distancia']+1e-8)
                        self.assertAlmostEqual(float(errores.mean()),l['error_medio'])
                        self.assertAlmostEqual(float(np.sqrt((errores**2).mean())),l['rmse'])
                        self.assertAlmostEqual(np.hypot(l['x2']-l['x1'],l['y2']-l['y1']),l['longitud'])


if __name__=='__main__':
    unittest.main(verbosity=2)
