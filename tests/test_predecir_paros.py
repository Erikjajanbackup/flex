import unittest

import pandas as pd

from predecir_paros import (
    COLUMNAS, ESTRATEGIAS, VARIABLES_AMPLIADAS, VARIABLES_RECURRENCIA, construir_panel, elegir_umbral, medir,
    preparar_eventos, seleccionar_alertas,
)


class PrediccionParosTests(unittest.TestCase):
    def test_el_historial_no_incluye_aperturas_del_corte_ni_del_futuro(self):
        datos = pd.DataFrame([
            ("A", "2026-05-01 06:00", "2026-05-01 07:00", "MANTENIMIENTO - MANTTO. CORRECTIVO"),
            (" a ", "2026-05-01 06:00", "2026-05-01 07:00", "MANTENIMIENTO - MANTTO. CORRECTIVO"),
            ("A", "2026-05-01 12:00", "2026-05-01 13:00", "MANTENIMIENTO - LIMPIEZA DE HUSILLO"),
            ("A", "2026-05-02 07:00", "2026-05-02 08:00", "CAMBIO DE MODELO - FALLA MANTENIMIENTO"),
            ("A", "2026-05-02 07:01", "2026-05-02 08:00", "MANTENIMIENTO - MANTTO. CORRECTIVO"),
        ], columns=COLUMNAS)
        eventos, auditoria = preparar_eventos(datos)
        fechas = pd.DatetimeIndex(["2026-05-01 07:00", "2026-05-02 07:00"])
        panel = construir_panel(eventos, fechas, ["A"], evaluar=True)
        self.assertEqual(auditoria["filas_consolidadas"], 1)
        self.assertEqual(panel["paros_7d"].tolist(), [1, 2])
        self.assertEqual(panel["abierto"].tolist(), [False, True])
        self.assertEqual(panel["paros_siguientes"].tolist(), [1, 1])
        self.assertEqual(panel.loc[0, "horas_primer_paro"], 24)

        historico = eventos.loc[eventos["inicio"].le(fechas[0])]
        pronostico = construir_panel(historico, fechas[:1], ["A"], evaluar=False)
        variables = list(dict.fromkeys(VARIABLES_AMPLIADAS + VARIABLES_RECURRENCIA))
        pd.testing.assert_frame_equal(panel.loc[[0], variables], pronostico[variables])
        self.assertEqual(panel["dias_con_paro_7d"].tolist(), [1, 2])

    def test_cupo_y_desempate_se_aplican_por_dia(self):
        panel = pd.DataFrame({
            "fecha": [1, 1, 2, 2], "equipo": ["A", "B", "A", "B"],
            "frecuencia_7d": [4, 4, 5, 2], "frecuencia_historica": [0.2, 0.3, 0.2, 0.3],
        })
        self.assertEqual(seleccionar_alertas(panel, "frecuencia_7d", 1)["equipo"].tolist(), ["B", "A"])

    def test_umbral_puede_dejar_dias_sin_alerta_y_exige_precision_en_ambas_ventanas(self):
        panel = pd.DataFrame({
            "fecha": range(30), "equipo": "A", "paros_siguientes": [1] * 10 + [0] * 20,
            "horas_primer_paro": [2.0] * 10 + [float("nan")] * 20,
        })
        for estrategia in ESTRATEGIAS:
            panel[estrategia] = [0.5] * 20 + [0.2] * 10
        politica = elegir_umbral([panel, panel], 5)
        self.assertEqual(politica["umbral"], 0.21)
        self.assertEqual(politica["validaciones"][0]["alertas"], 20)
        self.assertIsNone(elegir_umbral([panel, panel.assign(paros_siguientes=0)], 5))
        vacias = seleccionar_alertas(panel, politica["estrategia"], 5, 0.6)
        self.assertEqual(medir(panel, vacias)["alertas"], 0)
        self.assertIsNone(medir(panel, vacias)["precision"])


if __name__ == "__main__":
    unittest.main()
