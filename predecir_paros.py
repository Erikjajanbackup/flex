"""Evalúa y genera alertas de paros registrados con un horizonte de 24 horas."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from mantenimiento_predictivo import ARCHIVO, RAIZ, normalizar_texto


SALIDA = RAIZ / "salidas" / "alertas_paros"
COLUMNAS = ["Equipo", "Opened", "Update", "Reason"]
MOTIVOS_OBJETIVO = {"MANTENIMIENTO - MANTTO. CORRECTIVO", "CAMBIO DE MODELO - FALLA MANTENIMIENTO"}
HORA_ALERTA = 7
HORIZONTE = pd.Timedelta(days=1)
VENTANAS = (7, 30, 90)
VARIABLES = [f"paros_{dias}d" for dias in VENTANAS] + ["horas_ultimo_paro", "dia_sen", "dia_cos"]
REFERENCIA = "frecuencia_historica"
VENTANAS_CORTAS = (8, 24, 48, 72)
VARIABLES_AMPLIADAS = VARIABLES + [f"paros_{h}h" for h in VENTANAS_CORTAS] + [
    "semanas_con_paro", "paros_mismo_dia_semana", "horas_paro_cerrado_7d", "aperturas_planta_24h",
]
VARIABLES_RECURRENCIA = [
    "dias_con_paro_7d", "dias_con_paro_28d", "dias_con_paro_84d", "tasa_reciente", "tasa_mismo_dia",
    "tasa_mismo_tipo_dia", "paros_24h", "paros_72h", "horas_ultimo_paro", "horas_paro_cerrado_7d",
    "aperturas_planta_24h",
]
ESTRATEGIAS = (REFERENCIA, "frecuencia_7d", "logistica", "arboles", "logistica_ampliada", "arboles_ampliados",
               "logistica_recurrencia", "logistica_reciente", "arboles_recurrencia", "promedio")
META_PRECISION = 0.35


def leer_eventos(archivo, hoja):
    if archivo.suffix.lower() == ".csv":
        datos = pd.read_csv(archivo, usecols=COLUMNAS, encoding="utf-8-sig")
    else:
        datos = pd.read_excel(archivo, sheet_name=hoja, usecols=COLUMNAS)
    return preparar_eventos(datos)


def preparar_eventos(datos):
    eventos = pd.DataFrame({
        "equipo": normalizar_texto(datos["Equipo"]),
        "inicio": pd.to_datetime(datos["Opened"], format="mixed", errors="coerce"),
        "fin": pd.to_datetime(datos["Update"], format="mixed", errors="coerce"),
        "objetivo": normalizar_texto(datos["Reason"]).isin(MOTIVOS_OBJETIVO),
    })
    eventos = eventos.loc[eventos["equipo"].ne("") & eventos["inicio"].notna()].copy()
    eventos["fin"] = eventos["fin"].where(eventos["fin"].gt(eventos["inicio"]))
    eventos["sin_fin"] = eventos["fin"].isna()
    # Las filas con el mismo Equipo e instante de apertura cuentan como un evento.
    aperturas = eventos.groupby(["equipo", "inicio"], as_index=False).agg(
        fin=("fin", "max"), sin_fin=("sin_fin", "any"), objetivo=("objetivo", "any"),
    )
    aperturas["fin"] = aperturas["fin"].mask(aperturas.pop("sin_fin"))
    auditoria = {
        "filas_fuente": len(datos), "filas_sin_equipo_o_inicio": len(datos) - len(eventos),
        "filas_consolidadas": len(eventos) - len(aperturas),
        "aperturas_sin_cierre_valido": int(aperturas["fin"].isna().sum()),
        "aperturas_objetivo": int(aperturas["objetivo"].sum()),
    }
    return aperturas, auditoria


def construir_panel(eventos, fechas, equipos, evaluar):
    limites = fechas.to_numpy(dtype="datetime64[ns]")
    hora = np.timedelta64(1, "h")
    grupos = eventos.groupby("equipo", sort=False)
    paneles = []
    angulo = 2 * np.pi * fechas.dayofweek / 7
    aperturas_planta = np.sort(eventos["inicio"].to_numpy(dtype="datetime64[ns]"))
    actividad_planta = (
        aperturas_planta.searchsorted(limites) - aperturas_planta.searchsorted(limites - np.timedelta64(1, "D"))
    )
    cortes_previos = limites[:, None] - np.arange(1, 9) * np.timedelta64(7, "D")
    dias_previos = limites[:, None] - np.arange(1, 85) * np.timedelta64(1, "D")
    dias_fin_semana = fechas.dayofweek.to_numpy() >= 5
    fines_semana_pasados = (fechas.dayofweek.to_numpy()[:, None] - np.arange(1, 85)) % 7 >= 5
    mismo_tipo_dia = fines_semana_pasados == dias_fin_semana[:, None]
    pesos_dias = 0.5 ** (np.arange(84) / 14)
    pesos_semanas = 0.5 ** (np.arange(8) / 4)
    for equipo in equipos:
        grupo = grupos.get_group(equipo) if equipo in grupos.groups else eventos.iloc[:0]
        inicios = np.sort(grupo["inicio"].to_numpy(dtype="datetime64[ns]"))
        cerrados = grupo.loc[grupo["fin"].notna()].sort_values("fin")
        fines = cerrados["fin"].to_numpy(dtype="datetime64[ns]")
        anteriores = inicios.searchsorted(limites, side="left")
        # Un paro que empieza justo en el corte ya está abierto. Un cierre en el corte ya terminó.
        abiertos = inicios.searchsorted(limites, side="right") - fines.searchsorted(limites, side="right")
        recencia = np.full(len(fechas), 90 * 24.0)
        con_historia = anteriores > 0
        recencia[con_historia] = np.minimum(
            (limites[con_historia] - inicios[anteriores[con_historia] - 1]) / hora, 90 * 24,
        )
        valores = {"fecha": fechas, "equipo": equipo, "abierto": abiertos > 0,
                   "horas_ultimo_paro": recencia, "dia_sen": np.sin(angulo), "dia_cos": np.cos(angulo)}
        for dias in VENTANAS:
            valores[f"paros_{dias}d"] = anteriores - inicios.searchsorted(limites - np.timedelta64(dias, "D"))
        for horas in VENTANAS_CORTAS:
            valores[f"paros_{horas}h"] = anteriores - inicios.searchsorted(limites - np.timedelta64(horas, "h"))
        mismo_dia = inicios.searchsorted(cortes_previos + np.timedelta64(1, "D")) - inicios.searchsorted(cortes_previos)
        horas_cerradas = (fines - cerrados["inicio"].to_numpy(dtype="datetime64[ns]")) / hora
        acumuladas = np.r_[0, np.cumsum(horas_cerradas)]
        dias_con_paro = inicios.searchsorted(dias_previos + np.timedelta64(1, "D")) > inicios.searchsorted(dias_previos)
        tasa_reciente = (dias_con_paro @ pesos_dias) / pesos_dias.sum()
        # Las tasas por calendario se suavizan con el promedio reciente del equipo.
        tasa_mismo_dia = ((mismo_dia > 0) @ pesos_semanas + 3 * tasa_reciente) / (pesos_semanas.sum() + 3)
        tasa_tipo_dia = ((dias_con_paro & mismo_tipo_dia) @ pesos_dias + 3 * tasa_reciente) / (mismo_tipo_dia @ pesos_dias + 3)
        valores.update(
            semanas_con_paro=(mismo_dia > 0).sum(axis=1), paros_mismo_dia_semana=mismo_dia.sum(axis=1),
            horas_paro_cerrado_7d=acumuladas[fines.searchsorted(limites, side="right")]
            - acumuladas[fines.searchsorted(limites - np.timedelta64(7, "D"), side="right")],
            aperturas_planta_24h=actividad_planta,
            dias_con_paro_7d=dias_con_paro[:, :7].sum(axis=1), dias_con_paro_28d=dias_con_paro[:, :28].sum(axis=1),
            dias_con_paro_84d=dias_con_paro.sum(axis=1), tasa_reciente=tasa_reciente,
            tasa_mismo_dia=tasa_mismo_dia, tasa_mismo_tipo_dia=tasa_tipo_dia,
            fin_de_semana=dias_fin_semana,
        )
        if evaluar:
            objetivos = np.sort(grupo.loc[grupo["objetivo"], "inicio"].to_numpy(dtype="datetime64[ns]"))
            primero = objetivos.searchsorted(limites, side="right")
            ultimo = objetivos.searchsorted(limites + np.timedelta64(1, "D"), side="right")
            anticipacion = np.full(len(fechas), np.nan)
            positivos = ultimo > primero
            anticipacion[positivos] = (objetivos[primero[positivos]] - limites[positivos]) / hora
            valores.update(paros_siguientes=ultimo - primero, horas_primer_paro=anticipacion)
        paneles.append(pd.DataFrame(valores))
    return pd.concat(paneles, ignore_index=True)


def ajustar(panel):
    objetivo = panel["paros_siguientes"].gt(0)
    if objetivo.nunique() < 2:
        raise ValueError("El entrenamiento necesita ventanas con y sin paros registrados.")
    codificacion = ColumnTransformer([
        ("equipo", OneHotEncoder(handle_unknown="ignore"), ["equipo"]),
        ("historial", StandardScaler(), VARIABLES),
    ])
    logistica = make_pipeline(codificacion, LogisticRegression(max_iter=500))
    arboles = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=12, min_samples_leaf=60,
                                            l2_regularization=5, early_stopping=False, random_state=0)
    logistica_ampliada = make_pipeline(ColumnTransformer([
        ("equipo", OneHotEncoder(handle_unknown="ignore"), ["equipo"]),
        ("historial", StandardScaler(), VARIABLES_AMPLIADAS),
    ]), LogisticRegression(max_iter=500))
    arboles_ampliados = make_pipeline(ColumnTransformer([
        ("equipo", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan), ["equipo"]),
        ("historial", "passthrough", VARIABLES_AMPLIADAS),
    ]), HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=12, min_samples_leaf=60,
                                      categorical_features=[0], l2_regularization=5,
                                      early_stopping=False, random_state=0))
    ampliados = {"logistica_ampliada": logistica_ampliada, "arboles_ampliados": arboles_ampliados}
    recurrencia = ColumnTransformer([
        ("equipo", OneHotEncoder(handle_unknown="ignore"), ["equipo", "fin_de_semana"]),
        ("historial", make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), VARIABLES_RECURRENCIA),
    ])
    ampliados["logistica_recurrencia"] = make_pipeline(recurrencia, LogisticRegression(C=0.3, max_iter=500))
    ampliados["logistica_reciente"] = clone(ampliados["logistica_recurrencia"])
    ampliados["arboles_recurrencia"] = make_pipeline(
        ColumnTransformer([("historial", "passthrough", VARIABLES_RECURRENCIA + ["fin_de_semana"])]),
        HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=8, min_samples_leaf=75,
                                       l2_regularization=8, early_stopping=False, random_state=0),
    )
    edad_dias = (panel["fecha"].max() - panel["fecha"]).dt.days
    with threadpool_limits(limits=2):
        logistica.fit(panel, objetivo)
        arboles.fit(panel[VARIABLES], objetivo)
        for nombre, modelo in ampliados.items():
            if nombre == "logistica_reciente":
                modelo.fit(panel, objetivo, logisticregression__sample_weight=0.5 ** (edad_dias / 90))
            else:
                modelo.fit(panel, objetivo)
    tasas = objetivo.groupby(panel["equipo"]).mean().to_dict()
    return {"tasas": tasas, "tasa_global": float(objetivo.mean()), "logistica": logistica, "arboles": arboles,
            "ampliados": ampliados}


def puntuar(panel, modelos):
    resultado = panel.copy()
    resultado[REFERENCIA] = resultado["equipo"].map(modelos["tasas"]).fillna(modelos["tasa_global"])
    resultado["frecuencia_7d"] = resultado["paros_7d"]
    with threadpool_limits(limits=2):
        resultado["logistica"] = modelos["logistica"].predict_proba(resultado)[:, 1]
        resultado["arboles"] = modelos["arboles"].predict_proba(resultado[VARIABLES])[:, 1]
        for nombre, modelo in modelos.get("ampliados", {}).items():
            resultado[nombre] = modelo.predict_proba(resultado)[:, 1]
    if "logistica_recurrencia" in resultado:
        resultado["promedio"] = resultado[["logistica_ampliada", "logistica_reciente", "arboles_recurrencia"]].mean(axis=1)
    return resultado


def seleccionar_alertas(panel, estrategia, cupo, umbral=None):
    orden = list(dict.fromkeys(["fecha", estrategia, REFERENCIA, "equipo"]))
    if umbral is not None:
        panel = panel.loc[panel[estrategia].ge(umbral)]
    return panel.sort_values(orden, ascending=[c in {"fecha", "equipo"} for c in orden]).groupby("fecha").head(cupo)


def medir(panel, alertas):
    aciertos = alertas.loc[alertas["paros_siguientes"].gt(0)]
    positivas = int(panel["paros_siguientes"].gt(0).sum())
    return {
        "dias": int(panel["fecha"].nunique()), "ventanas_elegibles": len(panel), "ventanas_positivas": positivas,
        "alertas": len(alertas), "aciertos": len(aciertos), "falsas_alertas": len(alertas) - len(aciertos),
        "precision": len(aciertos) / len(alertas) if len(alertas) else None,
        "cobertura_ventanas": len(aciertos) / positivas if positivas else None,
        "paros_elegibles": int(panel["paros_siguientes"].sum()),
        "paros_cubiertos": int(aciertos["paros_siguientes"].sum()),
        "mediana_hasta_primer_paro_h": float(aciertos["horas_primer_paro"].median()) if len(aciertos) else None,
    }


def elegir_umbral(paneles, cupo):
    candidatos = []
    for estrategia in ESTRATEGIAS[2:] + (REFERENCIA,):
        ordenados = [seleccionar_alertas(panel, estrategia, cupo) for panel in paneles]
        for umbral in np.arange(15, 76) / 100:
            metricas = [medir(panel, alertas.loc[alertas[estrategia].ge(umbral)])
                        for panel, alertas in zip(paneles, ordenados)]
            if all(m["alertas"] >= 20 and m["precision"] >= META_PRECISION for m in metricas):
                candidatos.append({"estrategia": estrategia, "umbral": float(umbral), "validaciones": metricas})
    # Entre políticas que alcanzan la meta en ambas ventanas, conservar más alertas.
    return max(candidatos, key=lambda c: sum(m["alertas"] for m in c["validaciones"]), default=None)


def evaluar(archivo, hoja, corte, salida, cupo):
    eventos, auditoria = leer_eventos(archivo, hoja)
    primer_dia = eventos["inicio"].min().normalize() + pd.Timedelta(days=90)
    fin_observacion = eventos["inicio"].max().normalize()
    corte = corte.normalize() + pd.Timedelta(hours=HORA_ALERTA)
    cortes = [corte - pd.DateOffset(months=6), corte - pd.DateOffset(months=3), corte]
    inicio = primer_dia + pd.Timedelta(hours=HORA_ALERTA)
    if not inicio + HORIZONTE < cortes[0] < corte <= fin_observacion - HORIZONTE:
        raise ValueError("El histórico no cubre el entrenamiento, las dos validaciones y la reserva solicitada.")
    conteos = eventos.loc[eventos["inicio"].lt(inicio)].groupby("equipo").size()
    equipos = sorted(conteos[conteos.ge(5)].index)
    if not equipos:
        raise ValueError("No hay equipos con cinco aperturas en los primeros 90 días.")
    fechas = pd.date_range(inicio, fin_observacion - HORIZONTE, freq="D")
    panel = construir_panel(eventos, fechas, equipos, evaluar=True)
    elegibles = panel.loc[~panel["abierto"]]
    validaciones = []
    paneles_validacion = []
    for desde, hasta in zip(cortes, cortes[1:]):
        # La etiqueta debe terminar antes del corte para mantener las ventanas separadas.
        entreno = elegibles.loc[elegibles["fecha"].add(HORIZONTE).lt(desde)]
        validacion = elegibles.loc[elegibles["fecha"].ge(desde) & elegibles["fecha"].add(HORIZONTE).lt(hasta)]
        if validacion.empty:
            raise ValueError(f"No hay ventanas elegibles para validar a partir de {desde}.")
        evaluado = puntuar(validacion, ajustar(entreno))
        paneles_validacion.append(evaluado)
        validaciones.append({
            "desde": str(desde), "hasta": str(hasta),
            "metricas": {nombre: medir(evaluado, seleccionar_alertas(evaluado, nombre, cupo)) for nombre in ESTRATEGIAS},
        })
    precision_cv = {nombre: float(np.mean([v["metricas"][nombre]["precision"] for v in validaciones]))
                    for nombre in ESTRATEGIAS}
    seleccion = max(precision_cv, key=precision_cv.get)
    politica = elegir_umbral(paneles_validacion, cupo)
    modelos = ajustar(elegibles.loc[elegibles["fecha"].add(HORIZONTE).lt(corte)])
    reserva = elegibles.loc[elegibles["fecha"].ge(corte)]
    if reserva.empty:
        raise ValueError("No hay ventanas elegibles en la reserva.")
    reserva = puntuar(reserva, modelos)
    alertas = {nombre: seleccionar_alertas(reserva, nombre, cupo) for nombre in ESTRATEGIAS}
    estrategia_anterior = "logistica_ampliada"
    umbral_anterior = 0.32
    alertas_anteriores = seleccionar_alertas(reserva, estrategia_anterior, cupo, umbral_anterior)
    alcance = eventos.loc[eventos["objetivo"] & eventos["inicio"].gt(corte)
                          & eventos["inicio"].le(reserva["fecha"].max() + HORIZONTE)]
    informe = {
        "fuente": str(archivo), "hoja": hoja, "auditoria": auditoria, "cupo_diario": cupo,
        "hora_local": HORA_ALERTA, "horizonte_h": 24, "equipos": equipos,
        "motivos_objetivo": sorted(MOTIVOS_OBJETIVO), "primer_origen": str(inicio),
        "ultima_apertura_fuente": str(eventos["inicio"].max()), "corte_reserva": str(corte),
        "ultimo_origen_evaluado": str(reserva["fecha"].max()),
        "paros_objetivo_totales_en_reserva": len(alcance),
        "paros_objetivo_en_equipos_del_piloto": int(alcance["equipo"].isin(equipos).sum()),
        "validaciones": validaciones, "precision_media_validacion": precision_cv,
        "seleccion": seleccion, "reserva": {n: medir(reserva, a) for n, a in alertas.items()},
        "meta_precision": META_PRECISION, "alta_confianza": politica,
        "alta_confianza_anterior": {"estrategia": estrategia_anterior, "umbral": umbral_anterior,
                                    "reserva": medir(reserva, alertas_anteriores)},
    }
    alertas["alta_confianza_anterior"] = alertas_anteriores.assign(alta_confianza_anterior=alertas_anteriores[estrategia_anterior])
    if politica:
        estrategia = politica["estrategia"]
        filtradas = seleccionar_alertas(reserva, estrategia, cupo, politica["umbral"])
        politica["reserva"] = medir(reserva, filtradas)
        alertas["alta_confianza"] = filtradas.assign(alta_confianza=filtradas[estrategia])
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "informe.json").write_text(json.dumps(informe, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    columnas = ["fecha", "equipo", "estrategia", "puntaje", "paros_siguientes", "horas_primer_paro"]
    pd.concat([a.assign(estrategia=n, puntaje=a[n])[columnas] for n, a in alertas.items()]).to_csv(
        salida / "alertas_reserva.csv", index=False, encoding="utf-8-sig",
    )
    joblib.dump({"modelos": modelos, "estrategia": seleccion, "equipos": equipos, "corte": corte, "cupo": cupo,
                 "alta_confianza": politica},
                salida / "modelo.joblib")
    return informe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    comandos = parser.add_subparsers(dest="comando", required=True)
    prueba = comandos.add_parser("evaluar", help="Comparar estrategias y simular las alertas históricas")
    prueba.add_argument("--corte", type=pd.Timestamp, default=pd.Timestamp("2026-05-01"))
    prueba.add_argument("--cupo", type=int, default=5)
    prueba.add_argument("--salida", type=Path, default=SALIDA)
    pronostico = comandos.add_parser("predecir", help="Priorizar equipos a las 07:00 de una fecha local")
    pronostico.add_argument("--fecha", type=pd.Timestamp, required=True)
    pronostico.add_argument("--modelo", type=Path, default=SALIDA / "modelo.joblib")
    pronostico.add_argument("--alta-confianza", action="store_true", help="Aplicar el umbral seleccionado en validación")
    for comando in (prueba, pronostico):
        comando.add_argument("--archivo", type=Path, default=ARCHIVO)
        comando.add_argument("--hoja", default="2024")
    args = parser.parse_args()
    fecha = args.corte if args.comando == "evaluar" else args.fecha
    if pd.isna(fecha) or fecha.tzinfo is not None or fecha != fecha.normalize():
        parser.error("Indica una fecha local YYYY-MM-DD.")
    if args.comando == "evaluar":
        if args.cupo < 1:
            parser.error("El cupo debe ser positivo.")
        informe = evaluar(args.archivo, args.hoja, args.corte, args.salida, args.cupo)
        print(json.dumps({k: informe[k] for k in ("seleccion", "reserva", "alta_confianza")}, indent=2))
    else:
        modelo = joblib.load(args.modelo)
        origen = fecha + pd.Timedelta(hours=HORA_ALERTA)
        if origen < modelo["corte"]:
            parser.error("La fecha solicitada precede al corte de entrenamiento del modelo.")
        eventos, _ = leer_eventos(args.archivo, args.hoja)
        historico = eventos.loc[eventos["inicio"].le(origen), "inicio"]
        if historico.empty:
            parser.error("La fuente no contiene aperturas anteriores al pronóstico.")
        print(f"Última apertura registrada al emitir el pronóstico: {historico.max()}")
        panel = construir_panel(eventos, pd.DatetimeIndex([origen]), modelo["equipos"], evaluar=False)
        elegibles = panel.loc[~panel["abierto"]]
        if elegibles.empty:
            print("Sin equipos elegibles en la fecha solicitada.")
            return
        estrategia = modelo["estrategia"]
        umbral = None
        if args.alta_confianza:
            politica = modelo.get("alta_confianza")
            if politica is None:
                parser.error("Este modelo no tiene una política de alta confianza validada.")
            estrategia, umbral = politica["estrategia"], politica["umbral"]
        alertas = seleccionar_alertas(puntuar(elegibles, modelo["modelos"]), estrategia, modelo["cupo"], umbral)
        if alertas.empty:
            print("Ningún equipo superó el umbral de alta confianza.")
            return
        print(alertas[["fecha", "equipo", estrategia]].to_string(index=False))


if __name__ == "__main__":
    main()
