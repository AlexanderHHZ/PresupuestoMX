import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analisis import predecir, indicador, generar_groq, resumir, local_recommendation
from entrenar import MONTOS

class Proyecto(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d=pd.read_csv(ROOT/"data"/"presupuesto.csv.gz",dtype={"id_ur":str,"id_modalidad":str})
        cls.m=json.loads((ROOT/"modelos"/"metricas.json").read_text())
        cls.model=joblib.load(ROOT/"modelos"/"modelo_presupuesto.pkl")

    def test_datos_balance(self):
        self.assertEqual(len(self.d),167593)
        self.assertEqual(self.d.elegible.sum(),111990)
        self.assertEqual(self.d.rezago_observado.eq(1).sum(),self.m["filas_rezago_observado"])
        self.assertAlmostEqual(indicador(self.d)["pagado"],2892909521200.5,places=2)
        self.assertAlmostEqual(resumir(self.d,"entidad_federativa").pagado.sum(),indicador(self.d)["pagado"],places=2)

    def test_modelo_independiente(self):
        p=self.d[self.d.elegible & self.d.entidad_federativa.isin(self.m["entidades_test"])]
        from entrenar import preparar_x
        from sklearn.metrics import accuracy_score
        self.assertEqual(len(p),self.m["n_test"])
        self.assertEqual(set(self.m["entidades_train"])&set(self.m["entidades_test"]),set())
        self.assertAlmostEqual(accuracy_score(p.rezago_observado,self.model.predict(preparar_x(p))),self.m["accuracy"])
        self.assertGreaterEqual(self.m["accuracy"],.80)
        self.assertNotIn("monto_pagado",self.m["variables"])

    def test_sin_fuga_pago(self):
        r=self.d[self.d.elegible].iloc[0].to_dict()
        p=predecir(self.model,r)
        r["monto_pagado"]=0
        self.assertEqual(p,predecir(self.model,r))
        self.assertTrue(0<=p[1]<=1)
        r["monto_modificado_mensual"]=0
        with self.assertRaises(ValueError):predecir(self.model,r)

    def test_groq_mock(self):
        # Verify dynamic filtering and fallback without consuming a key or remote quota.
        calls=[]
        def create(**kw):
            calls.append(kw["model"])
            if kw["model"]=="llama-disabled":raise RuntimeError()
            return NS(choices=[NS(message=NS(content="Informe de prueba"))])
        mock=NS(models=NS(list=lambda:NS(data=[
            NS(id="whisper-audio",active=True),NS(id="llama-disabled",active=True),
            NS(id="qwen-chat",active=True),NS(id="gemma-off",active=False)
        ])),chat=NS(completions=NS(create=create)))
        report={"probabilidad_rezago":.8}
        self.assertEqual(generar_groq("test",report,"Ciudadanía",cliente=mock),("Informe de prueba","qwen-chat"))
        self.assertEqual(calls,["llama-disabled","qwen-chat"])
        self.assertIn("Seguimiento prioritario",local_recommendation(report,"Ciudadanía"))

    def test_ia_resumen_en_inicio(self):
        from unittest.mock import patch
        import os
        from analisis import local_recommendation
        report={"tipo":"resumen","cifras":indicador(self.d)}
        self.assertIn("De cada 100",local_recommendation(report,"Ciudadanía"))
        with patch.dict(os.environ,{"GROQ_API_KEY":"test-key"}), patch("analisis.generar_groq",return_value=("Informe generado de prueba","modelo-prueba")) as mocked:
            at=AppTest.from_file(str(ROOT/"app.py"),default_timeout=60).run()
            at.button(key="inicio_ai_generate").click().run()
            self.assertFalse(at.exception,at.exception)
            self.assertTrue(any("Explicación generada" in e.value for e in at.success))
            self.assertTrue(mocked.called)
            _, sent, aud=mocked.call_args.args
            self.assertEqual(sent["tipo"],"resumen")
            self.assertEqual(sent["cifras"]["registros"],len(self.d))
            self.assertEqual(aud,"Ciudadanía")
            at.radio(key="inicio_ai_aud").set_value("Funcionarios públicos").run()
            self.assertFalse(at.exception,at.exception)
            self.assertFalse(at.success)
            at.button(key="inicio_ai_generate").click().run()
            self.assertTrue(at.success)
            self.assertEqual(mocked.call_args.args[2],"Funcionarios públicos")
            at.selectbox(key="f_estado").select("Sinaloa").run()
            self.assertFalse(at.success)

    def test_accesos_ciudadanos(self):
        at=AppTest.from_file(str(ROOT/"app.py"),default_timeout=60).run()
        self.assertFalse(at.exception,at.exception)
        at.button(key="go_explorer").click().run()
        self.assertEqual(at.sidebar.radio(key="nav").value,"Consulta tu estado")
        self.assertFalse(at.exception,at.exception)
        at.sidebar.radio(key="nav").set_value("¿En qué se gasta el dinero?").run()
        at.button(key="go_radar").click().run()
        self.assertEqual(at.sidebar.radio(key="nav").value,"Revisar con IA")
        self.assertFalse(at.exception,at.exception)

    def test_interfaz(self):
        at=AppTest.from_file(str(ROOT/"app.py"),default_timeout=60).run()
        self.assertFalse(at.exception,at.exception)
        self.assertEqual(len(at.metric),4)
        at.selectbox[0].select("Sinaloa").run()
        self.assertFalse(at.exception,at.exception)
        at.sidebar.radio(key="nav").set_value("Consulta tu estado").run()
        self.assertFalse(at.exception,at.exception)
        at.text_input[0].set_value("salud").run()
        self.assertFalse(at.exception,at.exception)
        at.sidebar.radio(key="nav").set_value("Revisar con IA").run()
        self.assertFalse(at.exception,at.exception)
        self.assertEqual(len(at.number_input),0)
        self.assertEqual(at.selectbox(key="rad_partida").value,4797)
        self.assertIn("62.6%",[m.value for m in at.metric])
        at.button(key="radar_ai_generate").click().run()
        self.assertFalse(at.exception,at.exception)
        at.radio(key="radar_ai_aud").set_value("Ciudadanía").run()
        self.assertFalse(at.exception,at.exception)
        at.sidebar.radio(key="nav").set_value("Cómo funciona").run()
        self.assertFalse(at.exception,at.exception)
        self.assertEqual(len(at.metric),4)

if __name__=="__main__":unittest.main()
