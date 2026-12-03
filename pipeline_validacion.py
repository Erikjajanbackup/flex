"""Exporta la fuente, prepara las particiones y evalúa la línea base Q → AB."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
    roc_auc_score,
)

from clasificador_tickets import (
    ARCHIVO, ROOT, SALIDAS, crear_pipeline, leer_tickets, limpiar_texto,
    normalizar_categoria, puntuaciones,
)
from optimizar_clasificador import (
    agrupar_antes_de_limpiar, cargar_equivalencias, comprobar_separacion,
    escribir_json, limpiar_particion, seleccionar_catalogo, separar_reserva,
)


COLUMNAS_ORIGINALES = ("Number", "Work Description (Close Details)", "Dispositivo")
CAMPOS_PREPARADOS = ("fila_origen", "ticket", "grupo_original", "texto", "categoria")
SEMILLA = 20261013


def escribir_csv(ruta, columnas, filas):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("w", newline="", encoding="utf-8-sig") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(columnas)
        escritor.writerows(filas)


def exportar_excel(archivo, hoja, destino):
    if destino.suffix.lower() != ".csv":
        raise ValueError("La exportación de la fuente debe tener extensión .csv.")
    filas = leer_tickets(archivo, hoja)
    escribir_csv(destino, ("fila_excel", *COLUMNAS_ORIGINALES), (
        (f["fila_excel"], f["ticket"], f["texto_q"], f["categoria_ab"]) for f in filas
    ))


def leer_fuente(ruta):
    with ruta.open(newline="", encoding="utf-8-sig") as archivo:
        lector = csv.DictReader(archivo)
        campos = set(lector.fieldnames or ())
        if faltantes := set(COLUMNAS_ORIGINALES) - campos:
            raise ValueError(f"Faltan columnas en {ruta.name}: {', '.join(sorted(faltantes))}.")
        filas = []
        for registro, fila in enumerate(lector, 2):
            if None in fila or any(fila[c] is None for c in COLUMNAS_ORIGINALES):
                raise ValueError(f"Cantidad de campos incorrecta en el registro {registro}.")
            ticket, texto, categoria = (fila[c] for c in COLUMNAS_ORIGINALES)
            filas.append({
                "fila_origen": (fila.get("fila_excel") or "").strip() or str(registro),
                "ticket": ticket.strip().upper(),
                "texto": limpiar_texto(texto),
                "categoria": normalizar_categoria(categoria),
                "categoria_ab": categoria,
            })
    return filas


def recall_a_precision(real, scores, minimo=0.80):
    precision, recall, umbrales = precision_recall_curve(real, scores)
    # El extremo sin predicciones de la curva no corresponde a ningún umbral.
    factibles = np.flatnonzero(precision[:-1] >= minimo)
    if not factibles.size:
        return {"recall": 0.0, "precision": None, "umbral": None}
    i = max(factibles, key=lambda j: (recall[j], precision[j], umbrales[j]))
    return {"recall": float(recall[i]), "precision": float(precision[i]),
            "umbral": float(umbrales[i])}


def medir(real, pred, scores, clases):
    detalle = []
    for j, clase in enumerate(clases):
        binaria = real == clase
        soporte = int(binaria.sum())
        ap = roc = None
        punto = {"recall": None, "precision": None, "umbral": None}
        if 0 < soporte < len(real):
            ap = float(average_precision_score(binaria, scores[:, j]))
            roc = float(roc_auc_score(binaria, scores[:, j]))
            punto = recall_a_precision(binaria, scores[:, j])
        detalle.append({"categoria": clase, "soporte": soporte, "pr_auc_ap": ap,
                        "roc_auc": roc, **punto})
    elegibles = [d for d in detalle if d["roc_auc"] is not None]
    resumen = {
        "exactitud": float(np.mean(real == pred)),
        "f1_macro": float(f1_score(real, pred, labels=clases, average="macro", zero_division=0)),
        "clases_evaluables_ovr": len(elegibles),
        "clases_con_precision_080": sum(d["umbral"] is not None for d in elegibles),
    }
    for campo in ("pr_auc_ap", "roc_auc", "recall"):
        resumen[campo + "_macro"] = float(np.mean([d[campo] for d in elegibles])) if elegibles else None
    return resumen, detalle


def ejecutar(fuente, salida, equivalencias, semilla, minimo):
    nombres_salida = (
        "entrenamiento.csv", "validacion.csv", "desbalance.csv", "metricas_por_clase.csv",
        "matriz_confusion.csv", "resultados.json",
    )
    entradas = {fuente.resolve(), equivalencias.resolve()}
    if entradas.intersection((salida / nombre).resolve() for nombre in nombres_salida):
        raise ValueError("Una ruta de salida coincide con un archivo de entrada.")
    filas = leer_fuente(fuente)
    mapa, _ = cargar_equivalencias(equivalencias)
    pares = agrupar_antes_de_limpiar(filas)
    desarrollo, reserva = separar_reserva(pares, semilla)
    desarrollo_limpio, _, _, aud_dev = limpiar_particion(desarrollo, mapa)
    validacion, _, _, aud_val = limpiar_particion(reserva, mapa)
    catalogo, conteo_dev, grupos = seleccionar_catalogo(desarrollo_limpio, minimo, 3)
    clases = sorted(catalogo)
    entrenamiento = [f for f in desarrollo_limpio if f["categoria"] in catalogo]
    evaluables = [f for f in validacion if f["categoria"] in catalogo]
    comprobar_separacion(entrenamiento, validacion)
    if not evaluables:
        raise ValueError("Ninguna etiqueta de validación pertenece al catálogo de entrenamiento.")

    modelo = crear_pipeline()
    modelo.fit([f["texto"] for f in entrenamiento], [f["categoria"] for f in entrenamiento])
    textos = [f["texto"] for f in evaluables]
    real = np.array([f["categoria"] for f in evaluables])
    pred = modelo.predict(textos)
    svm, detalle = medir(real, pred, puntuaciones(modelo, textos), list(modelo.classes_))
    mayoritaria = min(clases, key=lambda c: (-conteo_dev[c], c))
    priors = np.array([conteo_dev[c] / len(entrenamiento) for c in clases])
    referencia, _ = medir(real, np.repeat(mayoritaria, len(real)),
                          np.broadcast_to(priors, (len(real), len(clases))), clases)
    matriz = confusion_matrix(real, pred, labels=clases)

    conteo_val = Counter(f["categoria"] for f in validacion)
    balance = [
        {"categoria": c, "en_catalogo": int(c in catalogo), "desarrollo_limpio": conteo_dev[c],
         "grupos_desarrollo": len(grupos.get(c, ())),
         "entrenamiento": conteo_dev[c] if c in catalogo else 0, "validacion": conteo_val[c]}
        for c in sorted(conteo_dev.keys() | conteo_val.keys())
    ]
    longitud = Counter(len(f["texto"].split()) for f in entrenamiento)
    disponibilidad = Counter((bool(f["texto"]), bool(f["categoria"])) for f in filas)
    informe = {
        "fuente": fuente.name, "sha256": hashlib.sha256(fuente.read_bytes()).hexdigest(),
        "equivalencias_sha256": hashlib.sha256(equivalencias.read_bytes()).hexdigest(),
        "scikit_learn": sklearn.__version__, "semilla": semilla,
        "minimo_textos_catalogo": minimo, "minimo_grupos_catalogo": 3,
        "disponibilidad": {
            "q_y_ab": disponibilidad[True, True], "solo_q": disponibilidad[True, False],
            "solo_ab": disponibilidad[False, True], "ninguno": disponibilidad[False, False],
        },
        "filas_fuente": len(filas), "auditoria_desarrollo": aud_dev, "auditoria_validacion": aud_val,
        "grupos_antes_de_limpiar": {
            "desarrollo": len({f["grupo_original"] for f in desarrollo}),
            "validacion": len({f["grupo_original"] for f in reserva}),
        },
        "cruces": dict.fromkeys(("grupo", "ticket_no_vacio", "texto_normalizado"), 0),
        "n_entrenamiento": len(entrenamiento), "n_validacion": len(validacion),
        "n_validacion_catalogo": len(evaluables), "n_clases_catalogo": len(clases),
        "longitud_q_entrenamiento": dict(sorted(longitud.items())),
        "clase_mayoritaria": mayoritaria, "mayoritaria": referencia, "tfidf_svm": svm,
        "exactitud_svm_contando_fuera_catalogo_como_error": float(np.sum(real == pred) / len(validacion)),
    }

    escribir_csv(salida / "entrenamiento.csv", CAMPOS_PREPARADOS, (
        (f[c] for c in CAMPOS_PREPARADOS) for f in entrenamiento
    ))
    escribir_csv(salida / "validacion.csv", (*CAMPOS_PREPARADOS, "en_catalogo"), (
        (*[f[c] for c in CAMPOS_PREPARADOS], int(f["categoria"] in catalogo)) for f in validacion
    ))
    escribir_csv(salida / "desbalance.csv", tuple(balance[0]), (d.values() for d in balance))
    escribir_csv(salida / "metricas_por_clase.csv", tuple(detalle[0]), (d.values() for d in detalle))
    escribir_csv(salida / "matriz_confusion.csv", ("real / predicha", *clases), (
        (clase, *conteos) for clase, conteos in zip(clases, matriz)
    ))
    escribir_json(salida / "resultados.json", informe)
    return informe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    comandos = parser.add_subparsers(dest="comando", required=True)
    exportar = comandos.add_parser("exportar", help="Proyecta Number, Q y AB del libro a CSV.")
    exportar.add_argument("csv", type=Path)
    exportar.add_argument("--archivo", type=Path, default=ARCHIVO)
    exportar.add_argument("--hoja", default="Data")
    validar = comandos.add_parser("validar", help="Genera particiones y métricas desde CSV.")
    validar.add_argument("csv", type=Path)
    validar.add_argument("--salida", type=Path, default=SALIDAS / "validacion_tickets")
    validar.add_argument("--equivalencias", type=Path, default=ROOT / "equivalencias_dispositivos.json")
    validar.add_argument("--semilla", type=int, default=SEMILLA)
    validar.add_argument("--minimo-registros", type=int, default=20)
    args = parser.parse_args()
    if args.comando == "exportar":
        exportar_excel(args.archivo, args.hoja, args.csv)
    else:
        informe = ejecutar(args.csv, args.salida, args.equivalencias, args.semilla, args.minimo_registros)
        print(f"{informe['n_entrenamiento']} filas de entrenamiento; "
              f"{informe['n_validacion']} de validación, {informe['n_validacion_catalogo']} en catálogo.")


if __name__ == "__main__":
    main()
