"""Estima las horas de un intervalo de paro al registrarlo."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder
from threadpoolctl import threadpool_limits


RAIZ = Path(__file__).resolve().parent
ARCHIVO = RAIZ / "data" / "Resumen Downtime Current.xlsx"
MODELO = RAIZ / "modelos" / "duracion_paro.joblib"
SALIDA = RAIZ / "salidas" / "mantenimiento_predictivo"
COLUMNAS = {"Equipo": "equipo", "Opened": "inicio", "Update": "fin",
            "Ticket": "ticket", "Downtime": "paro_h"}


def normalizar_texto(serie):
    return serie.astype("string").fillna("").str.split().str.join(" ").str.upper()


def preparar_eventos(datos):
    eventos = datos.rename(columns=COLUMNAS).loc[:, list(COLUMNAS.values())].copy()
    eventos.insert(0, "fila_excel", np.arange(2, len(eventos) + 2))
    eventos["equipo"] = normalizar_texto(eventos["equipo"])
    ticket = normalizar_texto(eventos["ticket"])
    eventos["ticket"] = ticket.where(ticket.str.fullmatch(r"REQ-[0-9]+"), "")
    for columna in ("inicio", "fin"):
        eventos[columna] = pd.to_datetime(eventos[columna], format="mixed", errors="coerce")
    eventos["paro_h"] = pd.to_numeric(eventos["paro_h"], errors="coerce")
    intervalo_h = (eventos["fin"] - eventos["inicio"]).dt.total_seconds() / 3600
    duracion = eventos["paro_h"]
    duplicados = eventos["equipo"].ne("") & eventos.duplicated(
        ["equipo", "inicio", "fin"], keep=False
    )
    motivos = {
        "fechas_invalidas": intervalo_h.isna() | intervalo_h.le(0),
        "duracion_invalida": duracion.isna() | ~np.isfinite(duracion) | duracion.le(0),
        "duracion_discrepante": (duracion - intervalo_h).abs().gt(1 / 3600),
        "intervalo_repetido": duplicados,
    }
    # Se asigna el primer motivo aplicable para poder sumar los descartes.
    validos = pd.Series(True, index=eventos.index)
    auditoria = {"filas_leidas": len(eventos)}
    for motivo, mascara in motivos.items():
        auditoria[motivo] = int((validos & mascara).sum())
        validos &= ~mascara
    eventos["etiqueta_utilizable"] = validos
    auditoria["intervalos_utilizables"] = int(validos.sum())
    auditoria["utilizables_sin_ticket_valido"] = int((validos & eventos["ticket"].eq("")).sum())
    return eventos.sort_values(["inicio", "fila_excel"]), auditoria


def particion_temporal(eventos, corte, fin_evaluacion=None):
    anteriores = eventos["inicio"].lt(corte)
    posteriores = eventos["inicio"].ge(corte)
    if fin_evaluacion is not None:
        posteriores &= eventos["inicio"].lt(fin_evaluacion)

    # Los tickets repetidos se identifican antes del filtro de etiquetas.
    tickets_anteriores = set(eventos.loc[anteriores, "ticket"])
    tickets_posteriores = set(eventos.loc[posteriores, "ticket"])
    cruzados = (tickets_anteriores & tickets_posteriores) - {""}
    ticket_cruzado = eventos["ticket"].isin(cruzados)
    elegibles = eventos["etiqueta_utilizable"] & ~ticket_cruzado
    entrenamiento = eventos.loc[elegibles & anteriores & eventos["fin"].lt(corte)]
    evaluables = elegibles & posteriores
    sin_cierre = 0
    if fin_evaluacion is not None:
        sin_cierre = int((evaluables & eventos["fin"].ge(fin_evaluacion)).sum())
        evaluables &= eventos["fin"].lt(fin_evaluacion)
    evaluacion = eventos.loc[evaluables]
    if entrenamiento.empty or evaluacion.empty:
        raise ValueError(f"No hay intervalos de entrenamiento o evaluación para el corte {corte}.")

    auditoria = {
        "corte": corte.isoformat(),
        "fin_evaluacion_exclusivo": fin_evaluacion.isoformat() if fin_evaluacion is not None else None,
        "entrenamiento": len(entrenamiento),
        "evaluacion": len(evaluacion),
        "tickets_que_cruzan_corte": len(cruzados),
        "intervalos_utilizables_excluidos_por_ticket": int(
            ((anteriores | posteriores) & ticket_cruzado & eventos["etiqueta_utilizable"]).sum()
        ),
        "excluidos_sin_cierre_al_corte": int((elegibles & anteriores & eventos["fin"].ge(corte)).sum()),
        "excluidos_sin_cierre_al_fin_de_evaluacion": sin_cierre,
    }
    return entrenamiento, evaluacion, auditoria


def variables_de_apertura(eventos):
    inicio = eventos["inicio"].dt
    hora = inicio.hour + inicio.minute / 60
    angulo_hora = 2 * np.pi * hora / 24
    angulo_dia = 2 * np.pi * inicio.dayofweek / 7
    return pd.DataFrame({"equipo": eventos["equipo"], "hora_sen": np.sin(angulo_hora),
                         "hora_cos": np.cos(angulo_hora), "dia_sen": np.sin(angulo_dia),
                         "dia_cos": np.cos(angulo_dia)})


def ajustar_modelos(eventos):
    mediana = float(eventos["paro_h"].median())
    por_equipo = eventos.groupby("equipo")["paro_h"].agg(["size", "median"])
    medianas = por_equipo.loc[por_equipo["size"].ge(20), "median"].to_dict()
    codificar = ColumnTransformer([
        ("equipo", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                                  min_frequency=20, max_categories=255), ["equipo"]),
    ], remainder="passthrough")
    estimador = HistGradientBoostingRegressor(
        loss="absolute_error", categorical_features=[0], early_stopping=False,
        max_iter=100, max_leaf_nodes=12, min_samples_leaf=45, l2_regularization=5,
        random_state=0,
    )
    with threadpool_limits(limits=2):
        modelo = make_pipeline(codificar, estimador).fit(variables_de_apertura(eventos), eventos["paro_h"])
    return {
        "mediana_global": {"mediana": mediana},
        "mediana_por_equipo": {"mediana": mediana, "por_equipo": medianas},
        "boosting": {"pipeline": modelo},
    }


def estimar(modelo, eventos):
    if "pipeline" in modelo:
        with threadpool_limits(limits=2):
            return modelo["pipeline"].predict(variables_de_apertura(eventos)).clip(min=0)
    if "por_equipo" in modelo:
        return eventos["equipo"].map(modelo["por_equipo"]).fillna(modelo["mediana"]).to_numpy()
    return np.full(len(eventos), modelo["mediana"])


def metricas(real, prediccion):
    return {"mae_h": float(mean_absolute_error(real, prediccion)),
            "rmse_h": float(root_mean_squared_error(real, prediccion)),
            "p90_error_absoluto_h": float(np.quantile(np.abs(prediccion - real), 0.9)),
            "sesgo_h": float(np.mean(prediccion - real))}


def leer_fuente(archivo, hoja):
    if Path(archivo).suffix.lower() == ".csv":
        return pd.read_csv(archivo, usecols=list(COLUMNAS), encoding="utf-8-sig",
                           float_precision="round_trip")
    return pd.read_excel(archivo, sheet_name=hoja, usecols=list(COLUMNAS), engine="openpyxl")


def guardar_particion(carpeta, entrenamiento, evaluacion, nombre):
    columnas = ["fila_excel", "ticket", "equipo", "inicio", "fin", "paro_h"]
    carpeta.mkdir(parents=True, exist_ok=True)
    entrenamiento[columnas].to_csv(carpeta / "entrenamiento.csv", index=False, encoding="utf-8-sig")
    evaluacion[columnas].to_csv(carpeta / f"{nombre}.csv", index=False, encoding="utf-8-sig")


def entrenar(archivo, hoja, corte, ruta_modelo, salida):
    datos = leer_fuente(archivo, hoja)
    eventos, auditoria = preparar_eventos(datos)
    if pd.isna(corte) or corte.tzinfo is not None:
        raise ValueError("El corte debe ser una fecha local válida sin zona horaria.")
    cortes = [corte - pd.DateOffset(months=6), corte - pd.DateOffset(months=3), corte]
    validaciones = []
    particiones = []
    for inicio, fin in zip(cortes, cortes[1:]):
        entrenamiento, validacion, detalle = particion_temporal(eventos, inicio, fin)
        modelos = ajustar_modelos(entrenamiento)
        detalle["metricas"] = {nombre: metricas(validacion["paro_h"], estimar(modelo, validacion))
                               for nombre, modelo in modelos.items()}
        validaciones.append(detalle)
        particiones.append((inicio, entrenamiento, validacion))

    mae_medio = {nombre: float(np.mean([v["metricas"][nombre]["mae_h"] for v in validaciones]))
                 for nombre in modelos}
    seleccionado = min(mae_medio, key=mae_medio.get)

    entrenamiento, reserva, detalle = particion_temporal(eventos, corte)
    modelos = ajustar_modelos(entrenamiento)
    predicciones = reserva[["fila_excel", "ticket", "equipo", "inicio", "paro_h"]].copy()
    detalle["metricas"] = {}
    for nombre, modelo in modelos.items():
        prediccion = estimar(modelo, reserva)
        predicciones[f"estimacion_{nombre}_h"] = prediccion
        detalle["metricas"][nombre] = metricas(reserva["paro_h"], prediccion)

    informe = {"archivo": str(archivo), "hoja": hoja, "calidad": auditoria,
               "criterio": "menor MAE medio en dos ventanas de validación de tres meses",
               "seleccionado": seleccionado, "mae_medio_validacion_h": mae_medio,
               "validaciones": validaciones, "reserva": detalle}
    utilizables = eventos.loc[eventos["etiqueta_utilizable"]]
    duraciones = utilizables["paro_h"]
    intervalos_h = [0, .25, .5, 1, 2, 4, np.inf]
    mensual = utilizables.groupby(utilizables["inicio"].dt.to_period("M"))["paro_h"].sum()
    informe["exploratorio"] = {
        "histograma_frecuencias": np.histogram(duraciones, bins=intervalos_h)[0].tolist(),
        "mediana_h": float(duraciones.median()), "media_h": float(duraciones.mean()),
        "maximo_h": float(duraciones.max()),
        "horas_por_mes": {str(mes): float(horas) for mes, horas in mensual.items()},
        "ultimo_inicio": utilizables["inicio"].max().date().isoformat(),
    }
    salida.mkdir(parents=True, exist_ok=True)
    for inicio, train, val in particiones:
        guardar_particion(salida / "particiones" / str(inicio.date()), train, val, "validacion")
    guardar_particion(salida / "particiones" / str(corte.date()), entrenamiento, reserva, "reserva")
    predicciones.to_csv(salida / "predicciones_reserva.csv", index=False)
    (salida / "informe.json").write_text(json.dumps(informe, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    ruta_modelo.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"nombre": seleccionado, "corte": corte, "estimador": modelos[seleccionado]}, ruta_modelo)
    return informe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    comandos = parser.add_subparsers(dest="comando", required=True)
    entrenamiento = comandos.add_parser("entrenar", help="Ejecutar la evaluación temporal y guardar el modelo")
    entrenamiento.add_argument("--archivo", type=Path, default=ARCHIVO, help="CSV de paros o libro original")
    entrenamiento.add_argument("--hoja", default="2024")
    entrenamiento.add_argument("--corte", type=pd.Timestamp, default=pd.Timestamp("2026-05-01"))
    entrenamiento.add_argument("--salida", type=Path, default=SALIDA)
    entrenamiento.add_argument("--modelo", type=Path, default=MODELO)
    exportacion = comandos.add_parser("exportar", help="Proyectar las columnas de origen a CSV")
    exportacion.add_argument("csv", type=Path)
    exportacion.add_argument("--archivo", type=Path, default=ARCHIVO)
    exportacion.add_argument("--hoja", default="2024")
    prediccion = comandos.add_parser("predecir", help="Estimar horas para un paro al registrarlo")
    prediccion.add_argument("--equipo", required=True)
    prediccion.add_argument("--inicio", type=pd.Timestamp, required=True)
    prediccion.add_argument("--modelo", type=Path, default=MODELO)
    args = parser.parse_args()
    if args.comando == "exportar":
        if args.csv.suffix.lower() != ".csv" or args.csv.resolve() == args.archivo.resolve():
            parser.error("Indica un CSV de destino distinto del archivo de origen.")
        datos = leer_fuente(args.archivo, args.hoja)
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        datos.to_csv(args.csv, index=False, encoding="utf-8-sig")
    elif args.comando == "entrenar":
        informe = entrenar(args.archivo, args.hoja, args.corte, args.modelo, args.salida)
        nombre = informe["seleccionado"]
        print(f"Modelo seleccionado: {nombre}")
        print(f"MAE en reserva: {informe['reserva']['metricas'][nombre]['mae_h']:.3f} h")
        print(f"Informe: {args.salida / 'informe.json'}")
    else:
        modelo = joblib.load(args.modelo)
        if pd.isna(args.inicio) or args.inicio.tzinfo is not None or args.inicio < modelo["corte"]:
            parser.error("Indica una fecha local válida desde el corte del modelo, sin zona horaria.")
        evento = pd.DataFrame({"equipo": normalizar_texto(pd.Series([args.equipo])), "inicio": [args.inicio]})
        horas = estimar(modelo["estimador"], evento)[0]
        print(f"Duración estimada: {horas:.3f} h ({horas * 60:.1f} min)")


if __name__ == "__main__":
    main()
