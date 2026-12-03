import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from clasificador_tickets import crear_pipeline, limpiar_texto, normalizar_categoria, predecir_textos
from optimizar_clasificador import (
    agrupar_antes_de_limpiar, cargar_equivalencias, comprobar_separacion,
    configuraciones, limpiar_particion, muestrear, optimizar,
    seleccionar_catalogo, separar_reserva, validar_configuracion,
)


def fila(i, texto, categoria, ticket=None):
    return dict(fila_excel=i + 2, texto_q=texto, texto=limpiar_texto(texto),
                categoria_ab=categoria, categoria=normalizar_categoria(categoria),
                ticket=ticket or f"T{i}")


class OptimizacionTests(unittest.TestCase):
    def test_tokens_conservan_ejes_zonas_negacion_y_abreviaturas(self):
        vector = crear_pipeline().named_steps["tfidf"].transformer_list[0][1]
        tokens = vector.build_analyzer()(limpiar_texto("No cambia SSR de A axis, C axis, zone 1 y zone 3"))
        for token in ["a", "c", "1", "3", "no", "ssr", "a axis", "c axis", "zone 1", "zone 3"]:
            self.assertIn(token, tokens)
        anterior = crear_pipeline(tokens_tecnicos=False).named_steps["tfidf"].transformer_list[0][1]
        self.assertNotIn("a", anterior.build_analyzer()("a axis sensor"))

    def test_equivalencias_antes_de_conflictos_y_corte(self):
        datos = [fila(i, f"ajuste tecnico pieza {i}", "alaignment" if i < 10 else "alignment") for i in range(21)]
        datos += [fila(21, "ajuste tecnico pieza 0", "alignment")]
        datos += [fila(30+i, f"motor cambiado pieza {i}", "motor") for i in range(20)]
        agrupadas = agrupar_antes_de_limpiar(datos)
        limpias, conflictos, _, _ = limpiar_particion(agrupadas, {"alaignment": "alignment"})
        catalogo, conteos, _ = seleccionar_catalogo(limpias, 20, 3)
        self.assertEqual(conflictos, [])
        self.assertEqual(conteos["alignment"], 21)
        self.assertEqual(catalogo, {"alignment", "motor"})

    def test_grupos_se_conservan_incluso_con_puentes_contradictorios(self):
        datos = [fila(0, "texto uno", "motor", "T1"),
                 fila(1, "texto puente", "motor", "T1"),
                 fila(2, "texto puente", "pump", "T2"),
                 fila(3, "texto dos", "pump", "T2")]
        agrupadas = agrupar_antes_de_limpiar(datos)
        limpias, _, _, _ = limpiar_particion(agrupadas, {})
        self.assertEqual(len(limpias), 2)
        self.assertEqual(limpias[0]["grupo_original"], limpias[1]["grupo_original"])
        with self.assertRaises(ValueError):
            comprobar_separacion(limpias[:1], limpias[1:])

    def test_minimo_de_grupos_independientes(self):
        datos = [fila(i, f"texto pieza {i}", "operation", "ticket_unico") for i in range(21)]
        datos += [fila(30+i, f"motor {i}", "motor") for i in range(21)]
        datos += [fila(60+i, f"pump {i}", "pump") for i in range(21)]
        limpias, _, _, _ = limpiar_particion(agrupar_antes_de_limpiar(datos), {})
        catalogo, _, grupos = seleccionar_catalogo(limpias, 20, 3)
        self.assertEqual(len(grupos["operation"]), 1)
        self.assertNotIn("operation", catalogo)

    def test_muestreo_moderado_solo_operation_sin_reemplazo(self):
        datos = [fila(i, str(i), "operation") for i in range(100)]
        otras = [fila(100+i, str(i), "motor") for i in range(20)]
        resultado = muestrear(datos + otras, "moderado", 42)
        self.assertEqual(len(resultado), 50)
        self.assertEqual(resultado[-20:], otras)
        self.assertEqual(len({f["fila_excel"] for f in resultado}), 50)
        self.assertEqual(resultado, muestrear(datos + otras, "moderado", 42))

    def test_rejilla_cubre_valores_solicitados(self):
        configs = configuraciones()
        self.assertEqual({c["C"] for c in configs}, {.01, .1, 1., 10.})
        self.assertEqual({c["min_df"] for c in configs}, {1, 2, 3})
        self.assertEqual({c["class_weight"] for c in configs}, {None, "balanced"})
        self.assertEqual({c["representacion"] for c in configs}, {"palabras", "caracteres", "ambas"})
        self.assertEqual({tuple(c["palabras_ngram"]) for c in configs}, {(1, 1), (1, 2)})
        self.assertEqual({tuple(c["caracteres_ngram"]) for c in configs}, {(3, 5), (2, 5)})
        self.assertEqual(configs, configuraciones())

    def test_validacion_no_balancea_validacion_ni_aprende_su_vocabulario(self):
        datos = [fila(i, f"{c} caracterunico{i}", c) for i, c in enumerate(["operation"] * 36 + ["motor"] * 12)]
        limpias, _, _, _ = limpiar_particion(agrupar_antes_de_limpiar(datos), {})
        y = [f["categoria"] for f in limpias]
        grupos = [f["grupo_original"] for f in limpias]
        particiones = list(StratifiedGroupKFold(3).split(limpias, y, grupos))
        config = configuraciones(0)[1]
        _, pred, _, ids_fold, auditoria = validar_configuracion(limpias, particiones, config, 42)
        self.assertEqual(len(pred), len(limpias))
        self.assertTrue(all(ids_fold > 0))
        for (train, validacion), a in zip(particiones, auditoria):
            self.assertEqual(a["validacion"], len(validacion))
            self.assertLess(a["train_despues"], a["train_antes"])
            pipeline = crear_pipeline(representacion="palabras").fit(
                [limpias[i]["texto"] for i in train], [y[i] for i in train])
            vocab = pipeline.named_steps["tfidf"].transformer_list[0][1].vocabulary_
            for i in validacion:
                self.assertNotIn(f"caracterunico{i}", vocab)

    def test_representaciones_compatibles_con_prediccion_guardada(self):
        for representacion in ("palabras", "caracteres", "ambas"):
            p = crear_pipeline(representacion=representacion).fit(
                ["motor electrico roto", "motor electrico reemplazo", "aceite fuga", "relleno aceite"],
                ["motor", "motor", "aceite", "aceite"])
            modelo = {"pipeline": p, "nombres": {"motor": "motor", "aceite": "aceite"},
                      "conteos": {"motor": 2, "aceite": 2}}
            self.assertEqual(predecir_textos(["motor electrico roto"], modelo)[0]["categoria"], "motor")

    def test_optimizacion_guarda_seleccion_y_reserva_fuera_del_ajuste(self):
        datos = [fila(i, f"{c} componente repuesto {i}", c) for i, c in enumerate(
            ["operation"] * 60 + ["motor"] * 35 + ["pump"] * 35 + ["rara"] * 4)]
        with tempfile.TemporaryDirectory() as temporal:
            base = Path(temporal)
            fuente = base / "fuente.xlsm"
            fuente.write_bytes(b"original")
            eq = base / "equivalencias.json"
            eq.write_text(json.dumps({"equivalencias": [], "estado": "provisional"}), encoding="utf-8")
            # Dos candidatos bastan para comprobar el flujo completo sin duplicar la búsqueda real.
            configs = configuraciones(0)[:2]
            with patch("optimizar_clasificador.leer_tickets", return_value=datos), patch(
                    "optimizar_clasificador.configuraciones", return_value=configs):
                modelo = optimizar(fuente, modelo=base / "modelo.joblib", salida=base / "salida",
                                   minimo_registros=10, equivalencias=eq)
            informe = modelo["metricas"]
            self.assertFalse(informe["cobertura"]["prueba_incluida_en_ajuste_final"])
            self.assertNotIn("rara", modelo["pipeline"].classes_)
            self.assertEqual(sum(modelo["conteos"].values()), informe["cobertura"]["filas_usadas_modelo_guardado"])
            particion = json.loads((base / "salida" / "particion.json").read_text(encoding="utf-8"))
            self.assertFalse(set(particion["filas_desarrollo"]) & set(particion["filas_reserva"]))
            self.assertTrue((base / "salida" / "seleccion_antes_prueba.json").exists())
            self.assertTrue((base / "salida" / "muestra_errores_revision.csv").exists())
            self.assertEqual(fuente.read_bytes(), b"original")


if __name__ == "__main__":
    unittest.main()
