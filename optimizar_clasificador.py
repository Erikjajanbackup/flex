"""Experimentos reproducibles con Q, equivalencias provisionales y grupos independientes."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import product
import hashlib
import json
from pathlib import Path
import shutil
import time
import warnings

import joblib
import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from clasificador_tickets import (
    ARCHIVO, MODELO, ROOT, SALIDAS, crear_pipeline, evaluar, guardar_csv,
    leer_tickets, normalizar_categoria, preparar_datos,
)


def escribir_json(ruta, contenido):
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(contenido, ensure_ascii=False, indent=2), encoding="utf-8")


def cargar_equivalencias(ruta):
    documento = json.loads(Path(ruta).read_text(encoding="utf-8"))
    mapa = {}
    for entrada in documento["equivalencias"]:
        origen = normalizar_categoria(entrada["origen"])
        destino = normalizar_categoria(entrada["destino"])
        if not origen or not destino or origen == destino or origen in mapa:
            raise ValueError("Equivalencia vacía, duplicada o circular.")
        mapa[origen] = destino
    if set(mapa) & set(mapa.values()):
        raise ValueError("Usar destinos canónicos directos, sin cadenas ni ciclos.")
    return mapa, documento


def agrupar_antes_de_limpiar(filas):
    """Incluye duplicados y contradicciones al construir conexiones transitivas."""
    filas = [dict(f) for f in filas if f["texto"] and f["categoria"]]
    padres = list(range(len(filas)))

    def raiz(i):
        while padres[i] != i:
            padres[i] = padres[padres[i]]
            i = padres[i]
        return i

    claves_vistas = {}
    for i, f in enumerate(filas):
        claves = [("texto", f["texto"])]
        if f["ticket"]:
            claves.append(("ticket", f["ticket"]))
        for clave in claves:
            if clave in claves_vistas:
                padres[raiz(i)] = raiz(claves_vistas[clave])
            else:
                claves_vistas[clave] = i
    for i, f in enumerate(filas):
        f["grupo_original"] = raiz(i)
    return filas


def limpiar_particion(filas, equivalencias):
    mapeadas = [{**f, "categoria": equivalencias.get(f["categoria"], f["categoria"])} for f in filas]
    limpias, conflictos, nombres, auditoria = preparar_datos(mapeadas)
    # preparar_datos deduplica; el grupo original no se recalcula al filtrar.
    for f in limpias:
        f["grupo"] = f["grupo_original"]
    for destino in equivalencias.values():
        if destino in nombres:
            nombres[destino] = destino
    return limpias, conflictos, nombres, auditoria


def separar_reserva(filas, semilla):
    grupos = [f["grupo_original"] for f in filas]
    if len(set(grupos)) < 5:
        raise ValueError("Se requieren al menos cinco grupos independientes.")
    desarrollo, reserva = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=semilla).split(filas, groups=grupos))
    dev, test = [filas[i] for i in desarrollo], [filas[i] for i in reserva]
    comprobar_separacion(dev, test)
    return dev, test


def comprobar_separacion(train, validacion):
    for campo in ("grupo_original", "texto", "ticket"):
        izquierda = {f[campo] for f in train if f[campo] != ""}
        derecha = {f[campo] for f in validacion if f[campo] != ""}
        if izquierda & derecha:
            raise ValueError(f"Fuga de información: {campo} compartido entre particiones.")


def seleccionar_catalogo(desarrollo, minimo, folds):
    if minimo < 1 or folds < 2:
        raise ValueError("Mínimo y número de folds inválidos.")
    conteos = Counter(f["categoria"] for f in desarrollo)
    grupos = defaultdict(set)
    for f in desarrollo:
        grupos[f["categoria"]].add(f["grupo_original"])
    catalogo = {c for c, n in conteos.items() if n >= minimo and len(grupos[c]) >= folds}
    if len(catalogo) < 2:
        raise ValueError("Quedan menos de dos categorías con suficientes ejemplos y grupos en desarrollo.")
    return catalogo, conteos, grupos


def muestrear(filas, modo, semilla):
    if modo not in {"ninguno", "operation", "moderado"}:
        raise ValueError("Muestreo desconocido.")
    if modo == "ninguno":
        return list(filas)
    conteos = Counter(f["categoria"] for f in filas)
    otras = [n for c, n in conteos.items() if c != "operation"]
    if not otras:
        return list(filas)
    limite = int(np.ceil(max(otras) * (1.5 if modo == "moderado" else 1.0)))
    indices = [i for i, f in enumerate(filas) if f["categoria"] == "operation"]
    if len(indices) <= limite:
        return list(filas)
    elegidos = set(np.random.default_rng(semilla).choice(indices, limite, replace=False))
    return [f for i, f in enumerate(filas) if f["categoria"] != "operation" or i in elegidos]


def configuraciones(candidatos_aleatorios=24, semilla=20261013):
    if candidatos_aleatorios < 0:
        raise ValueError("El número de candidatos no puede ser negativo.")
    base = dict(representacion="ambas", C=1.0, class_weight=None, min_df=1,
                palabras_ngram=(1, 2), caracteres_ngram=(3, 5), tokens_tecnicos=True,
                muestreo="ninguno")
    candidatos = []
    vistas = set()

    def agregar(nombre, cambios):
        conf = {**base, **cambios}
        clave = json.dumps(conf, sort_keys=True)
        if clave not in vistas:
            vistas.add(clave)
            candidatos.append({"id": nombre, **conf})

    agregar("base_anterior", {"tokens_tecnicos": False, "muestreo": "operation"})
    agregar("corregir_tokens", {"muestreo": "operation"})
    for representacion, pesos in product(["ambas", "palabras", "caracteres"], [None, "balanced"]):
        agregar(f"{representacion}_{pesos or 'sin_pesos'}", dict(representacion=representacion, class_weight=pesos))
    for C in (1.0, 10.0):
        agregar(f"undersampling_moderado_C{C}", dict(C=C, muestreo="moderado"))

    rejilla = []
    for representacion in ("palabras", "caracteres", "ambas"):
        minimos = [1] if representacion == "caracteres" else [1, 2, 3]
        palabras = [(1, 2)] if representacion == "caracteres" else [(1, 1), (1, 2)]
        caracteres = [(3, 5)] if representacion == "palabras" else [(3, 5), (2, 5)]
        for C, pesos, minimo, wp, cp in product([.01, .1, 1., 10.], [None, "balanced"], minimos, palabras, caracteres):
            rejilla.append(dict(representacion=representacion, C=C, class_weight=pesos,
                                min_df=minimo, palabras_ngram=wp, caracteres_ngram=cp))
    rng = np.random.default_rng(semilla)
    for numero, indice in enumerate(rng.permutation(len(rejilla))):
        if len(candidatos) >= 10 + min(candidatos_aleatorios, len(rejilla)):
            break
        agregar(f"busqueda_{numero:03d}", rejilla[indice])
    return candidatos


def ajustar(filas, config, semilla):
    seleccion = muestrear(filas, config["muestreo"], semilla)
    parametros = {k: v for k, v in config.items() if k not in {"id", "muestreo"}}
    pipeline = crear_pipeline(**parametros)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        pipeline.fit([f["texto"] for f in seleccion], [f["categoria"] for f in seleccion])
    return pipeline, seleccion


def validar_configuracion(filas, particiones, config, semilla):
    catalogo = sorted({f["categoria"] for f in filas})
    resultados, auditoria = [], []
    pred_oof = np.empty(len(filas), dtype=object)
    top_oof = [None] * len(filas)
    fold_oof = np.zeros(len(filas), dtype=int)
    for numero, (train, validacion) in enumerate(particiones, 1):
        aprendizaje = [filas[i] for i in train]
        validas = [filas[i] for i in validacion]
        comprobar_separacion(aprendizaje, validas)
        pipeline, muestreadas = ajustar(aprendizaje, config, semilla + numero)
        y = [f["categoria"] for f in validas]
        metricas, pred, top = evaluar(pipeline, [f["texto"] for f in validas], y)
        metricas["f1_macro_categorias_prueba"] = float(f1_score(y, pred, labels=catalogo, average="macro", zero_division=0))
        resultados.append(metricas)
        pred_oof[validacion] = pred
        for i, opciones in zip(validacion, top):
            top_oof[i] = list(opciones)
            fold_oof[i] = numero
        auditoria.append({"fold": numero, "train_antes": len(aprendizaje), "train_despues": len(muestreadas),
                          "validacion": len(validas), "grupos_train": len({f["grupo_original"] for f in aprendizaje}),
                          "grupos_validacion": len({f["grupo_original"] for f in validas}),
                          "categorias_ausentes_train": sorted(set(catalogo) - set(pipeline.classes_)),
                          "categorias_ausentes_validacion": sorted(set(catalogo) - set(y)),
                          "operation_train_antes": sum(f["categoria"] == "operation" for f in aprendizaje),
                          "operation_train_despues": sum(f["categoria"] == "operation" for f in muestreadas),
                          "vocabulario": sum(len(v.vocabulary_) for _, v in pipeline.named_steps["tfidf"].transformer_list)})
    campos = ("f1_macro_categorias_prueba", "exactitud", "exactitud_top3", "f1_ponderado")
    resumen = {k: float(np.mean([m[k] for m in resultados])) for k in campos}
    resumen.update({k + "_std": float(np.std([m[k] for m in resultados])) for k in campos})
    return resumen, pred_oof, top_oof, fold_oof, auditoria


def exportar_errores(filas, pred, top, folds, salida, semilla):
    errores, confusiones = [], Counter()
    for f, p, opciones, fold in zip(filas, pred, top, folds):
        if f["categoria"] == p:
            continue
        confusiones[(f["categoria"], p)] += 1
        texto = f["texto"]
        if len(texto.split()) <= 6:
            hipotesis = "Descripción breve: comprobar si falta información"
        elif any(t in texto.split() for t in ("eje", "axis", "zona", "zone")):
            hipotesis = "Revisar correspondencia de eje/zona y componente"
        else:
            hipotesis = "Revisar etiqueta, actividad frente a componente y contexto faltante"
        errores.append({"fila_excel": f["fila_excel"], "ticket": f["ticket"], "texto_q": f["texto_q"],
                        "categoria_original_ab": f["categoria_ab"], "categoria_canonica": f["categoria"],
                        "prediccion": p, "alternativas": " / ".join(opciones), "fold": int(fold),
                        "hipotesis_automatica_no_validada": hipotesis,
                        "causa_revisada": "", "accion_propuesta": ""})
    campos = ["fila_excel", "ticket", "texto_q", "categoria_original_ab", "categoria_canonica", "prediccion",
              "alternativas", "fold", "hipotesis_automatica_no_validada", "causa_revisada", "accion_propuesta"]
    guardar_csv(salida / "errores_validacion.csv", errores, campos)
    # Muestra reproducible por categoría, hasta dos errores por clase.
    muestra, conteos = [], Counter()
    for i in np.random.default_rng(semilla).permutation(len(errores)):
        f = errores[i]
        if conteos[f["categoria_canonica"]] < 2:
            muestra.append(f)
            conteos[f["categoria_canonica"]] += 1
        if len(muestra) == 60:
            break
    guardar_csv(salida / "muestra_errores_revision.csv", muestra, campos)
    guardar_csv(salida / "confusiones_validacion.csv", [
        {"real": real, "predicha": predicha, "errores": n} for (real, predicha), n in confusiones.most_common()
    ], ["real", "predicha", "errores"])
    reporte = classification_report([f["categoria"] for f in filas], pred, output_dict=True, zero_division=0)
    guardar_csv(salida / "recall_por_categoria.csv", [
        {"categoria": c, **reporte[c]} for c in sorted({f["categoria"] for f in filas})
    ], ["categoria", "precision", "recall", "f1-score", "support"])
    return len(errores)


def generar_resumen(salida):
    """Informe legible generado a partir de los resultados guardados, sin reentrenar."""
    salida = Path(salida)
    informe = json.loads((salida / "informe.json").read_text(encoding="utf-8"))
    resultados = json.loads((salida / "resultados_cv.json").read_text(encoding="utf-8"))
    c = informe["cobertura"]
    elegida = informe["seleccionada"]
    base_cv, mejor_cv = informe["cv_base_anterior_mismo_catalogo"], informe["cv_seleccionada"]
    base_test, mejor_test = informe["prueba_base_mismo_catalogo"], informe["prueba_seleccionada"]
    texto = ["# Optimización del clasificador de tickets", "",
             "Entrada: únicamente Q. Objetivo: AB tras cuatro equivalencias provisionales, aún sin validar por mantenimiento.", "",
             f"Se compararon {informe['configuraciones_evaluadas']} configuraciones con {informe['folds']} folds de StratifiedGroupKFold. "
             "La configuración se eligió por F1 macro medio de validación y quedó guardada antes de evaluar la reserva. "
             "La referencia reproduce los parámetros anteriores (tokens de dos caracteres y undersampling de Operation) sobre los mismos datos y catálogo.", "",
             "## Rendimiento comparable", "",
             "| Medición | Referencia | Seleccionada |", "| --- | ---: | ---: |",
             f"| F1 macro CV (media ± desviación entre folds) | {base_cv['f1_macro_categorias_prueba']:.4f} ± {base_cv['f1_macro_categorias_prueba_std']:.4f} | {mejor_cv['f1_macro_categorias_prueba']:.4f} ± {mejor_cv['f1_macro_categorias_prueba_std']:.4f} |",
             f"| Exactitud CV | {base_cv['exactitud']:.2%} | {mejor_cv['exactitud']:.2%} |",
             f"| Top-3 CV | {base_cv['exactitud_top3']:.2%} | {mejor_cv['exactitud_top3']:.2%} |",
             f"| F1 macro reserva | {base_test['f1_macro_categorias_prueba']:.4f} | {mejor_test['f1_macro_categorias_prueba']:.4f} |",
             f"| Exactitud reserva | {base_test['exactitud']:.2%} | {mejor_test['exactitud']:.2%} |",
             f"| Top-3 reserva | {base_test['exactitud_top3']:.2%} | {mejor_test['exactitud_top3']:.2%} |", "",
             "La desviación entre folds no es un intervalo de confianza. Una diferencia pequeña no demuestra una mejora estable. "
             "La reserva no se utilizó para elegir en esta corrida, pero los datos ya participaron en modelos anteriores. "
             "Se necesitan tickets nuevos para una validación independiente. No comparar estas métricas directamente con el 44.26% o el 54.35% históricos: cambiaron catálogo, entrenamiento y prueba.", "",
             "## Configuración seleccionada", "", "```json", json.dumps(elegida, ensure_ascii=False, indent=2), "```", "",
             "## Cobertura", "",
             f"- Desarrollo limpio: {c['desarrollo_limpio']} textos; {c['desarrollo_en_catalogo']} pertenecen al catálogo.",
             f"- Categorías elegibles sin / con fusiones: {c['categorias_elegibles_sin_fusion']} / {c['categorias_elegibles_con_fusion']}.",
             f"- Categorías incorporadas por fusiones: {', '.join(c['categorias_incorporadas_por_fusion']) or 'ninguna'}.",
             f"- Reserva: {c['reserva_en_catalogo']} de {c['reserva_limpia']} textos limpios en catálogo ({c['cobertura_filas_reserva']:.2%}).",
             f"- Categorías representadas en reserva y cubiertas: {c['categorias_reserva_en_catalogo']} de {c['categorias_reserva']}.",
             f"- Exactitud sobre toda la reserva, contando las categorías excluidas como errores: {c['exactitud_sobre_toda_reserva_incluyendo_fuera_catalogo']:.2%}.",
             f"- Modelo guardado: {c['filas_usadas_modelo_guardado']} textos de desarrollo; no se reajustó con la reserva.", "",
             "El mínimo de 20 se decide con textos únicos de desarrollo, después de fusionar y limpiar. "
             "También se exigen tantos grupos independientes por categoría como folds. Los ejes y zonas distintos nunca se fusionan. "
             "El modelo no detecta por sí solo si un texto nuevo pertenece a una categoría excluida.", "",
             "## Comparaciones controladas en validación", "",
             "| Configuración | F1 macro | Exactitud | Top-3 |", "| --- | ---: | ---: | ---: |"]
    for r in resultados[:10]:
        texto.append(f"| {r['id']} | {r['f1_macro_categorias_prueba']:.4f} | {r['exactitud']:.2%} | {r['exactitud_top3']:.2%} |")
    texto.extend(["", "## Etiquetas y revisión de errores", "",
        "AB mezcla componentes (Motor, Signal wire), actividades (Validation, Installation, Screw cleaning), "
        "ajustes (Alignment, Process parameters) y condiciones (Low oil level). Un trabajo puede describir varias de estas cosas. "
        "Es una observación del catálogo, no una taxonomía validada. Conviene acordar qué tiene prioridad y cuándo permitir más de una etiqueta.", "",
        "`errores_validacion.csv` contiene predicciones fuera de fold. `muestra_errores_revision.csv` ofrece hasta 60 casos "
        "con hipótesis automáticas separadas de la causa revisada y la acción propuesta. "
        "Las hipótesis no son errores de captura confirmados. `confusiones_validacion.csv` y `recall_por_categoria.csv` complementan la revisión.", "",
        "## Reproducibilidad y fuentes", "",
        "La partición, el plan de búsqueda, la selección anterior a la prueba y los resultados de todos los candidatos se guardan en esta carpeta. "
        "TF-IDF se ajusta después del muestreo solo con el entrenamiento de cada fold; validación y reserva no se submuestrean. "
        "La búsqueda aleatoria pequeña no cubre todas las combinaciones de la rejilla ni garantiza un óptimo global.", "",
        "La tokenización conserva letras y cifras individuales mediante `(?u)\\b\\w+\\b`; no elimina negaciones ni siglas. "
        "La puntuación se usa como separador; códigos con guiones o puntos pueden quedar divididos. "
        "Referencia: [TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html).", "",
        "Se compara el peso inverso a la frecuencia con ausencia de pesos y undersampling. "
        "Referencia: [LinearSVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html). "
        "La separación por grupos intenta conservar proporciones de clases sin compartir grupos: "
        "[StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html).", ""])
    (salida / "resumen.md").write_text("\n".join(texto), encoding="utf-8")


def optimizar(archivo=ARCHIVO, hoja="Data", modelo=MODELO, salida=SALIDAS / "optimizacion",
              minimo_registros=20, folds=3, candidatos_aleatorios=24, semilla=20261013,
              equivalencias=ROOT / "equivalencias_dispositivos.json"):
    archivo, modelo, salida = Path(archivo), Path(modelo), Path(salida)
    if modelo.suffix != ".joblib" or modelo.resolve() == archivo.resolve():
        raise ValueError("El modelo debe ser un .joblib diferente del archivo fuente.")
    mapa, documento = cargar_equivalencias(equivalencias)
    fuente_hash = hashlib.sha256(archivo.read_bytes()).hexdigest()
    originales = leer_tickets(archivo, hoja)
    agrupadas = agrupar_antes_de_limpiar(originales)
    dev_raw, reserva_raw = separar_reserva(agrupadas, semilla)
    salida.mkdir(parents=True, exist_ok=True)
    escribir_json(salida / "particion.json", {
        "fuente_sha256": fuente_hash, "semilla": semilla,
        "regla": "GroupShuffleSplit 80/20 antes de fusionar etiquetas o limpiar contradicciones",
        "filas_desarrollo": [f["fila_excel"] for f in dev_raw],
        "filas_reserva": [f["fila_excel"] for f in reserva_raw],
        "advertencia": "Reserva no utilizada para seleccionar en esta corrida. Los datos ya participaron en modelos anteriores; no es validación externa nueva."})
    desarrollo, conflictos, nombres, auditoria = limpiar_particion(dev_raw, mapa)
    sin_fusion, _, _, _ = limpiar_particion(dev_raw, {})
    catalogo, conteos_dev, grupos_dev = seleccionar_catalogo(desarrollo, minimo_registros, folds)
    catalogo_sin_fusion, _, _ = seleccionar_catalogo(sin_fusion, minimo_registros, folds)
    dev = [f for f in desarrollo if f["categoria"] in catalogo]
    x, y, grupos = [f["texto"] for f in dev], [f["categoria"] for f in dev], [f["grupo_original"] for f in dev]
    particiones = list(StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=semilla).split(x, y, grupos))
    configs = configuraciones(candidatos_aleatorios, semilla)
    escribir_json(salida / "plan_busqueda.json", {"configuraciones": configs, "equivalencias": documento,
                  "seleccion": "Mayor F1 macro medio; desempate por exactitud media y orden del candidato",
                  "folds": folds, "minimo_registros_solo_desarrollo": minimo_registros})
    guardar_csv(salida / "catalogo_desarrollo.csv", [
        {"categoria": c, "textos_unicos": n, "grupos_independientes": len(grupos_dev[c]),
         "incluida": c in catalogo,
         "motivo_exclusion": "" if c in catalogo else ("menos_de_20_o_minimo_configurado" if n < minimo_registros else "pocos_grupos")}
        for c, n in sorted(conteos_dev.items(), key=lambda kv: (-kv[1], kv[0]))
    ], ["categoria", "textos_unicos", "grupos_independientes", "incluida", "motivo_exclusion"])
    guardar_csv(salida / "equivalencias_aplicadas.csv", [
        {"origen": origen, "destino": destino,
         "filas_desarrollo_origen": sum(f["categoria"] == origen for f in dev_raw),
         "filas_desarrollo_destino": sum(f["categoria"] == destino for f in dev_raw),
         "textos_unicos_fusionados": conteos_dev.get(destino, 0),
         "supera_minimo": destino in catalogo, "validado_mantenimiento": documento.get("validado_por_mantenimiento", False)}
        for origen, destino in mapa.items()
    ], ["origen", "destino", "filas_desarrollo_origen", "filas_desarrollo_destino", "textos_unicos_fusionados", "supera_minimo", "validado_mantenimiento"])
    guardar_csv(salida / "conflictos_desarrollo.csv", conflictos, ["fila_excel", "ticket", "texto_q", "categoria_ab"])
    resultados, mejor = [], None
    print(f"Desarrollo: {len(dev)} textos, {len(catalogo)} categorías, {len(configs)} configuraciones x {folds} folds. Reserva cerrada.", flush=True)
    for indice, config in enumerate(configs, 1):
        inicio = time.monotonic()
        resumen, pred, top, ids_fold, aud_folds = validar_configuracion(dev, particiones, config, semilla)
        resultados.append({**config, **resumen, "segundos": time.monotonic() - inicio})
        escribir_json(salida / "resultados_cv.json", resultados)
        print(f"[{indice}/{len(configs)}] {config['id']}: F1 macro={resumen['f1_macro_categorias_prueba']:.4f}, accuracy={resumen['exactitud']:.4f}", flush=True)
        puntuacion = (resumen["f1_macro_categorias_prueba"], resumen["exactitud"])
        if config["tokens_tecnicos"] and (mejor is None or puntuacion > mejor["puntuacion"]):
            mejor = dict(config=config, resumen=resumen, puntuacion=puntuacion,
                         pred=pred, top=top, ids_fold=ids_fold, auditoria=aud_folds)
    guardar_csv(salida / "resultados_cv.csv", resultados, list(resultados[0]))
    # Esta decisión se persiste ANTES de leer/limpiar/evaluar las etiquetas reservadas.
    escribir_json(salida / "seleccion_antes_prueba.json", {"seleccionada": mejor["config"], "cv": mejor["resumen"],
                  "fecha_utc": datetime.now(timezone.utc).isoformat(), "auditoria_folds": mejor["auditoria"]})
    cantidad_errores = exportar_errores(dev, mejor["pred"], mejor["top"], mejor["ids_fold"], salida, semilla)
    pipeline, usadas = ajustar(dev, mejor["config"], semilla)
    base, _ = ajustar(dev, configs[0], semilla)
    reserva, _, _, auditoria_reserva = limpiar_particion(reserva_raw, mapa)
    test = [f for f in reserva if f["categoria"] in catalogo]
    if not test:
        raise ValueError("La reserva no contiene categorías del catálogo de desarrollo.")
    comprobar_separacion(dev, test)
    metricas_finales, pred_final, top_final = evaluar(pipeline, [f["texto"] for f in test], [f["categoria"] for f in test])
    metricas_base, _, _ = evaluar(base, [f["texto"] for f in test], [f["categoria"] for f in test])
    # No se reelige la configuración después de ver la prueba.
    cobertura = {
        "filas_originales": len(originales), "pares_validos_q_ab": len(agrupadas),
        "desarrollo_limpio": len(desarrollo), "desarrollo_en_catalogo": len(dev),
        "categorias_desarrollo_antes_fusion": len({f["categoria"] for f in sin_fusion}),
        "categorias_desarrollo_despues_fusion": len(conteos_dev),
        "categorias_elegibles_sin_fusion": len(catalogo_sin_fusion), "categorias_elegibles_con_fusion": len(catalogo),
        "categorias_incorporadas_por_fusion": sorted(catalogo - catalogo_sin_fusion),
        "reserva_limpia": len(reserva), "reserva_en_catalogo": len(test),
        "cobertura_filas_reserva": len(test) / len(reserva),
        "categorias_reserva": len({f["categoria"] for f in reserva}),
        "categorias_reserva_en_catalogo": len({f["categoria"] for f in test}),
        "exactitud_sobre_toda_reserva_incluyendo_fuera_catalogo": metricas_finales["exactitud"] * len(test) / len(reserva),
        "filas_usadas_modelo_guardado": len(usadas), "prueba_incluida_en_ajuste_final": False,
    }
    informe = {"fuente_sha256": fuente_hash, "sklearn": sklearn.__version__, "equivalencias": documento,
               "advertencia_prueba": "Reservada solo para esta corrida; datos históricos ya utilizados antes. Requiere futuros tickets para validación independiente.",
               "entrada": "Solo Q", "seleccionada": mejor["config"], "cv_seleccionada": mejor["resumen"],
               "cv_base_anterior_mismo_catalogo": resultados[0], "prueba_seleccionada": metricas_finales,
               "prueba_base_mismo_catalogo": metricas_base, "cobertura": cobertura,
               "auditoria_desarrollo": auditoria, "auditoria_reserva": auditoria_reserva,
               "errores_validacion": cantidad_errores, "configuraciones_evaluadas": len(configs), "folds": folds}
    escribir_json(salida / "informe.json", informe)
    guardar_csv(salida / "evaluacion_reserva.csv", [
        {"fila_excel": f["fila_excel"], "ticket": f["ticket"], "texto_q": f["texto_q"],
         "categoria_original_ab": f["categoria_ab"], "categoria_canonica": f["categoria"],
         "categoria_predicha": p, "acierto": f["categoria"] == p, "alternativas": " / ".join(opciones)}
        for f, p, opciones in zip(test, pred_final, top_final)
    ], ["fila_excel", "ticket", "texto_q", "categoria_original_ab", "categoria_canonica", "categoria_predicha", "acierto", "alternativas"])
    guardar_csv(salida / "reserva_fuera_catalogo.csv", [f for f in reserva if f["categoria"] not in catalogo],
                ["fila_excel", "ticket", "texto_q", "categoria_ab", "categoria"])
    conteos = dict(Counter(f["categoria"] for f in usadas))
    paquete = {"version": 1, "pipeline": pipeline, "nombres": {c: nombres[c] for c in conteos},
               "conteos": conteos, "equivalencias": mapa, "equivalencias_estado": documento.get("estado"),
               "hoja": hoja, "columna_texto": "Q", "columna_categoria": "AB", "origen": archivo.name,
               "sha256_origen": fuente_hash, "sklearn": sklearn.__version__, "metricas": informe,
               "configuracion": mejor["config"], "entrenado_solo_desarrollo": True}
    modelo.parent.mkdir(parents=True, exist_ok=True)
    respaldo = modelo.with_name(modelo.stem + "_antes_optimizacion.joblib")
    if modelo.exists() and not respaldo.exists():
        shutil.copy2(modelo, respaldo)
    joblib.dump(paquete, modelo, compress=3)
    guardar_csv(salida / "categorias_modelo.csv", [
        {"categoria": nombres[c], "clave_normalizada": c, "registros_desarrollo": conteos_dev[c],
         "grupos_desarrollo": len(grupos_dev[c]), "registros_ajuste": n}
        for c, n in sorted(conteos.items(), key=lambda kv: (-kv[1], kv[0]))
    ], ["categoria", "clave_normalizada", "registros_desarrollo", "grupos_desarrollo", "registros_ajuste"])
    generar_resumen(salida)
    print(json.dumps({"seleccionada": mejor["config"], "cv": mejor["resumen"],
                      "prueba": {k: v for k, v in metricas_finales.items() if k != "por_categoria"},
                      "base_misma_prueba": {k: v for k, v in metricas_base.items() if k != "por_categoria"},
                      "cobertura": cobertura}, ensure_ascii=False, indent=2), flush=True)
    return paquete
