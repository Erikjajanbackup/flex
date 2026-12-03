import unittest

import pandas as pd

from mantenimiento_predictivo import COLUMNAS, particion_temporal, preparar_eventos


class MantenimientoPredictivoTests(unittest.TestCase):
    def test_particion_respeta_cierres_y_tickets_incluso_con_etiqueta_invalida(self):
        datos = pd.DataFrame([
            ("A", "2026-04-30 20:00", "2026-04-30 21:00", "", 1),
            ("A", "2026-04-30 23:00", "2026-05-01 00:00", "REQ-1", 1),
            ("A", "2026-04-30 21:00", "2026-04-30 22:00", "REQ-2", 1),
            ("A", "2026-05-01 00:00", "2026-05-01 01:00", " req-2 ", "error"),
            ("A", "2026-05-01 00:00", "2026-05-01 02:00", "", 2),
            ("A", "2026-05-01 23:00", "2026-05-02 01:00", "REQ-3", 2),
            ("A", "2026-05-02 00:00", "2026-05-02 01:00", "REQ-4", 1),
        ], columns=list(COLUMNAS))
        eventos, _ = preparar_eventos(datos)
        entrenamiento, evaluacion, auditoria = particion_temporal(
            eventos, pd.Timestamp("2026-05-01"), pd.Timestamp("2026-05-02")
        )
        self.assertEqual(entrenamiento["fila_excel"].tolist(), [2])
        self.assertEqual(evaluacion["fila_excel"].tolist(), [6])
        self.assertEqual(auditoria["tickets_que_cruzan_corte"], 1)
        self.assertEqual(auditoria["excluidos_sin_cierre_al_corte"], 1)
        self.assertEqual(auditoria["excluidos_sin_cierre_al_fin_de_evaluacion"], 1)

    def test_excluye_duraciones_discrepantes_y_ambas_filas_de_un_intervalo_repetido(self):
        datos = pd.DataFrame([
            ("A", "2026-04-01 00:00", "2026-04-01 01:00", "REQ-1", 1),
            (" a ", "2026-04-01 00:00", "2026-04-01 01:00", "REQ-2", 1),
            ("B", "2026-04-01 00:00", "2026-04-01 01:00", "REQ-3", 2),
            ("C", "2026-04-01 00:00", "2026-04-01 01:00", "REQ-4", 1),
        ], columns=list(COLUMNAS))
        eventos, auditoria = preparar_eventos(datos)
        self.assertEqual(eventos.loc[eventos["etiqueta_utilizable"], "fila_excel"].tolist(), [5])
        self.assertEqual(auditoria["intervalo_repetido"], 2)
        self.assertEqual(auditoria["duracion_discrepante"], 1)


if __name__ == "__main__":
    unittest.main()
