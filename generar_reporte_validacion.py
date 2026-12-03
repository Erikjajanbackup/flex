"""Construye el PDF a partir de los resultados de los dos pipelines."""
import csv
import json
from pathlib import Path

from reportlab.lib.colors import HexColor, white
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle


ROOT = Path(__file__).resolve().parent
SALIDAS = ROOT / "salidas"
DESTINO = ROOT / "output" / "pdf" / "reporte_validacion_mantenimiento.pdf"
W, H = A4
M = 48
ANCHO = W - 2 * M
TINTA = HexColor("#142639")
SUAVE = HexColor("#4B5F71")
LINEA = HexColor("#D8E3E8")
PANEL = HexColor("#EEF5F6")
ACENTO = HexColor("#007C77")


def numero(n):
    return f"{n:,}".replace(",", ".")


def decimal(n, decimales=1):
    return f"{n:.{decimales}f}".replace(".", ",")


def porcentaje(r):
    return f"{decimal(100 * r)} %"


def leer_json(ruta):
    return json.loads(ruta.read_text(encoding="utf-8"))


def leer_csv(ruta):
    with ruta.open(newline="", encoding="utf-8-sig") as archivo:
        return list(csv.DictReader(archivo))


def texto(pdf, cadena, x, y, tam=10, color=TINTA, negrita=False, alineacion="izquierda"):
    pdf.setFont("Helvetica-Bold" if negrita else "Helvetica", tam)
    pdf.setFillColor(color)
    dibujar = {
        "izquierda": pdf.drawString, "centro": pdf.drawCentredString, "derecha": pdf.drawRightString,
    }[alineacion]
    dibujar(x, H - y, str(cadena))


def rect(pdf, x, y, ancho, alto, color):
    pdf.setFillColor(color)
    pdf.rect(x, H - y - alto, ancho, alto, stroke=0, fill=1)


def linea(pdf, x1, y1, x2, y2, color=LINEA, grosor=0.6):
    pdf.setStrokeColor(color)
    pdf.setLineWidth(grosor)
    pdf.line(x1, H - y1, x2, H - y2)


def parrafo(pdf, contenido, y, tam=11, color=TINTA, x=M, ancho=ANCHO):
    estilo = ParagraphStyle("cuerpo", fontName="Helvetica", fontSize=tam,
                            leading=tam * 1.37, textColor=color)
    bloque = Paragraph(contenido, estilo)
    _, alto = bloque.wrap(ancho, H)
    bloque.drawOn(pdf, x, H - y - alto)
    return y + alto


def pagina(pdf, n, seccion, titulo, bajada):
    linea(pdf, M, 50, W - M, 50, ACENTO, 1.8)
    texto(pdf, "FLEXCHALLENGE", M, 39, 9, ACENTO, True)
    texto(pdf, seccion, W - M, 39, 9, SUAVE, alineacion="derecha")
    texto(pdf, titulo, M, 91, 29, negrita=True)
    parrafo(pdf, bajada, 106, 11, SUAVE)
    linea(pdf, M, H - 48, W - M, H - 48)
    texto(pdf, "Mantenimiento industrial  /  Informe de validación", M, H - 31, 8, SUAVE)
    texto(pdf, f"{n} / 5", W - M, H - 31, 8, SUAVE, alineacion="derecha")


def titulo_seccion(pdf, titulo, y):
    texto(pdf, titulo, M, y, 13, negrita=True)


def tabla(pdf, filas, anchos, y, altura=19):
    t = Table(filas, colWidths=anchos, rowHeights=[altura] * len(filas))
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TINTA),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [PANEL, white]),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("TEXTCOLOR", (0, 1), (-1, -1), TINTA),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
    ]))
    t.wrapOn(pdf, ANCHO, H)
    t.drawOn(pdf, M, H - y - altura * len(filas))


def barras(pdf, etiquetas, valores, y, maximo, marcas, unidad):
    x, ancho = M + 46, ANCHO - 52
    alto = 112
    base = y + alto
    texto(pdf, unidad, M, y - 10, 8, SUAVE)
    for marca in marcas:
        nivel = base - alto * marca / maximo
        linea(pdf, x, nivel, x + ancho, nivel)
        texto(pdf, numero(marca), x - 8, nivel + 3, 8, SUAVE, alineacion="derecha")
    paso = ancho / len(valores)
    for i, (etiqueta, valor) in enumerate(zip(etiquetas, valores)):
        centro = x + paso * (i + .5)
        barra = alto * valor / maximo
        color = ACENTO if etiqueta else HexColor("#407F87")
        rect(pdf, centro - paso * .31, base - barra, paso * .62, barra, color)
        if etiqueta:
            texto(pdf, etiqueta, centro, base + 15, 8, SUAVE, alineacion="centro")
        if len(valores) <= 8:
            texto(pdf, numero(valor), centro, base - barra - 5, 8, negrita=True, alineacion="centro")


def pagina_tickets(pdf, tickets):
    pagina(pdf, 1, "Clasificación de tickets", "Tickets de mantenimiento",
           "Clasificación del dispositivo o actividad a partir de la descripción de cierre.")
    titulo_seccion(pdf, "Etiqueta y momento de predicción", 160)
    parrafo(pdf, "Cada ejemplo tiene una etiqueta de la columna <b>AB (Dispositivo)</b>. "
            "El campo incluye componentes, actividades y ajustes, como Motor, Installation y Alignment. "
            "El único predictor es el texto de <b>Q (Work Description / Close Details)</b>, disponible "
            "al documentar el trabajo. Se normalizan espacios y mayúsculas en AB y se aplican cuatro "
            "equivalencias provisionales, por ejemplo de <i>alaignment</i> a <i>alignment</i>.", 173)
    titulo_seccion(pdf, "Figura 1. Disponibilidad de descripción y etiqueta", 295)
    disponibilidad = tickets["disponibilidad"]
    barras(pdf, ["Q y AB", "Solo Q", "Solo AB", "Ninguno"], list(disponibilidad.values()),
           323, 6000, [0, 2000, 4000, 6000], "Filas")
    total = tickets["filas_fuente"]
    parrafo(pdf, f"De {numero(total)} filas, {numero(disponibilidad['q_y_ab'])} "
            f"({porcentaje(disponibilidad['q_y_ab'] / total)}) tienen texto utilizable y etiqueta. "
            "La cobertura del modelo también depende de qué tickets se documentaron y clasificaron.", 462)
    titulo_seccion(pdf, "Figura 2. Longitud de la descripción en entrenamiento", 552)
    limites = [0, 5, 10, 15, 20, 30, 50, float("inf")]
    longitudes = tickets["longitud_q_entrenamiento"]
    valores = [sum(n for k, n in longitudes.items() if a < int(k) <= b)
               for a, b in zip(limites, limites[1:])]
    barras(pdf, ["1-5", "6-10", "11-15", "16-20", "21-30", "31-50", "51+"],
           valores, 580, 800, [0, 200, 400, 600, 800], "Textos por intervalo de tokens")
    cortos = sum(valores[:3])
    parrafo(pdf, f"El {porcentaje(cortos / sum(valores))} tiene hasta 15 tokens. "
            "Una descripción breve puede omitir el eje, la zona o el componente que distingue clases.", 720)
    pdf.showPage()


def pagina_metricas(pdf, tickets, balance):
    pagina(pdf, 2, "Clasificación de tickets", "Desbalance y línea base",
           "Partición agrupada 80/20 por ticket y texto normalizado, con semilla 20261013.")
    titulo_seccion(pdf, "Soporte por clase", 155)
    catalogo = [d for d in balance if d["en_catalogo"] == "1"]
    principales = sorted(catalogo, key=lambda d: -int(d["entrenamiento"]))[:6]
    ne = tickets["n_entrenamiento"]
    nv = tickets["n_validacion_catalogo"]
    n_total = tickets["n_validacion"]
    filas = [["Clase", "Entrenamiento", "% entrenamiento", "Validación"]]
    for d in principales:
        n = int(d["entrenamiento"])
        filas.append([d["categoria"], numero(n), porcentaje(n / ne), numero(int(d["validacion"]))])
    otras = ne - sum(int(d["entrenamiento"]) for d in principales)
    filas += [
        [f"Otras {len(catalogo) - len(principales)} del catálogo",
         numero(otras), porcentaje(otras / ne),
         numero(nv - sum(int(d["validacion"]) for d in principales))],
        ["Total en catálogo", numero(ne), "100,0 %", numero(nv)],
        ["Fuera del catálogo", "0", "0,0 %", numero(n_total - nv)],
    ]
    tabla(pdf, filas, [ANCHO - 278, 88, 100, 90], 166, 16)
    parrafo(pdf, f"El catálogo se definió solo con desarrollo (mínimo 20 textos y tres grupos por clase). "
            f"Cubre {porcentaje(nv / n_total)} de validación. Las clases excluidas se conservan en el CSV.",
            333, 10)
    titulo_seccion(pdf, "Resultados en validación dentro del catálogo", 390)
    ref, svm = tickets["mayoritaria"], tickets["tfidf_svm"]
    filas = [["Métrica", "Clase mayoritaria", "TF-IDF + SVM lineal"]]
    for clave, etiqueta in [
        ("pr_auc_ap_macro", "PR-AUC macro (AP)"), ("roc_auc_macro", "ROC-AUC macro"),
        ("recall_macro", "Recall macro a precisión mínima de 0,80"), ("exactitud", "Exactitud"),
        ("f1_macro", "F1 macro"),
    ]:
        filas.append([etiqueta, decimal(ref[clave], 3), decimal(svm[clave], 3)])
    filas.append(["Clases con un umbral factible", str(ref["clases_con_precision_080"]),
                  str(svm["clases_con_precision_080"])])
    tabla(pdf, filas, [ANCHO - 223, 108, 115], 401, 17)
    fuera = tickets["exactitud_svm_contando_fuera_catalogo_como_error"]
    parrafo(pdf, f"Se evaluaron {nv} textos y {len(catalogo)} clases. Cada clase se evalúa contra el resto "
            "y recibe el mismo peso en el promedio macro. PR-AUC se reporta como precisión promedio "
            "(AP). Se buscó el máximo recall por clase con precisión de al menos 0,80 en esta validación. "
            "Las clases sin umbral factible aportan cero. El resultado describe un barrido de umbrales "
            f"en esta muestra. La exactitud baja a {porcentaje(fuera)} al contar como errores las "
            "etiquetas fuera del catálogo.", 530, 10)
    titulo_seccion(pdf, "Fuga de información", 636)
    parrafo(pdf, "Se agruparon los pares Q/AB por ticket o texto exacto normalizado antes de "
            "deduplicar. Se verificaron cero cruces de grupos, tickets no vacíos y textos. TF-IDF y "
            "SVM se ajustaron solo con entrenamiento. Q puede contener nombres del dispositivo "
            "documentados al cierre. La disponibilidad de Q limita su uso en la apertura. Los textos "
            "casi duplicados y los cambios de captura siguen siendo riesgos. La muestra histórica "
            "ya se utilizó en experimentos previos y requiere confirmación con datos nuevos.",
            648, 10)
    pdf.showPage()


def pagina_matriz(pdf, tickets, ruta):
    filas = leer_csv(ruta)
    clases = [f["real / predicha"] for f in filas]
    matriz = [[int(f[c]) for c in clases] for f in filas]
    correctas = sum(f[i] for i, f in enumerate(matriz))
    pagina(pdf, 3, "Clasificación de tickets", "Matriz de confusión",
           f"TF-IDF + SVM lineal en {tickets['n_validacion_catalogo']} textos dentro del catálogo. "
           f"La diagonal suma {correctas} aciertos.")
    x, y, celda = M + 45, 171, 12
    texto(pdf, "Clase predicha", x + len(clases) * celda / 2, 142, 9, SUAVE, True, "centro")
    pdf.saveState()
    pdf.translate(M + 5, H - y - len(clases) * celda / 2)
    pdf.rotate(90)
    pdf.setFont("Helvetica-Bold", 9)
    pdf.setFillColor(SUAVE)
    pdf.drawCentredString(0, 0, "Clase real")
    pdf.restoreState()
    maximo = max(map(max, matriz))
    for i, fila in enumerate(matriz):
        texto(pdf, i + 1, x - 5, y + i * celda + 8, 7, SUAVE, alineacion="derecha")
        texto(pdf, i + 1, x + (i + .5) * celda, y - 5, 7, SUAVE, alineacion="centro")
        for j, valor in enumerate(fila):
            intensidad = (valor / maximo) ** .30
            color = ACENTO if i == j and valor else PANEL
            if i != j and valor:
                color = PANEL.clone(red=.91 - .36 * intensidad, green=.95 - .20 * intensidad,
                                    blue=.96 - .16 * intensidad)
            rect(pdf, x + j * celda, y + i * celda, celda - .4, celda - .4, color)
            if valor:
                texto(pdf, valor, x + (j + .5) * celda, y + i * celda + 8, 6.6,
                      white if i == j else TINTA, alineacion="centro")
    texto(pdf, "Cada celda muestra el número de casos. Las celdas vacías equivalen a cero.", M, 598, 9, SUAVE)
    titulo_seccion(pdf, "Clave de clases", 620)
    for i, nombre in enumerate(clases):
        columna, fila = divmod(i, 12)
        izquierda = M + columna * ANCHO / 3
        texto(pdf, f"{i + 1:02d}", izquierda, 635 + fila * 12, 8, ACENTO, True)
        texto(pdf, nombre, izquierda + 20, 635 + fila * 12, 8)
    pdf.showPage()


def pagina_paros(pdf, paros):
    exp = paros["exploratorio"]
    calidad = paros["calidad"]
    n = calidad["intervalos_utilizables"]
    pagina(pdf, 4, "Mantenimiento predictivo", "Duración de los paros",
           "Estimación de horas de paro al inicio del intervalo registrado.")
    titulo_seccion(pdf, "Etiqueta continua y depuración", 159)
    parrafo(pdf, f"La etiqueta <b>Downtime</b> está en horas. Se exige duración positiva y "
            f"coincidencia con la diferencia entre inicio y fin dentro de un segundo. Se descartaron "
            f"{numero(calidad['filas_leidas'] - n)} de {numero(calidad['filas_leidas'])} filas: "
            f"una duración inválida, una discrepante y 12 filas de seis intervalos repetidos. "
            f"Se analizaron {numero(n)} intervalos.", 173)
    titulo_seccion(pdf, "Figura 3. Distribución de la duración", 278)
    valores = exp["histograma_frecuencias"]
    barras(pdf, ["0-<15", "15-<30", "30-<60", "60-<120", "120-<240", "240+"],
           valores, 307, 5000, [0, 1000, 2000, 3000, 4000, 5000], "Intervalos por duración en minutos")
    parrafo(pdf, f"La mediana fue {decimal(exp['mediana_h'] * 60)} min y la media "
            f"{decimal(exp['media_h'] * 60)} min. El {porcentaje(valores[0] / n)} duró menos "
            f"de 15 min y el máximo llegó a {decimal(exp['maximo_h'])} h.", 447)
    titulo_seccion(pdf, "Figura 4. Horas de paro por mes de inicio", 527)
    meses = exp["horas_por_mes"]
    etiquetas = [mes[2:] if i % 4 == 0 or i == len(meses) - 1 else "" for i, mes in enumerate(meses)]
    barras(pdf, etiquetas, [round(v) for v in meses.values()], 556, 1000,
           [0, 250, 500, 750, 1000], "Horas")
    alto, bajo = max(meses, key=meses.get), min(meses, key=meses.get)
    parrafo(pdf, f"El total mensual varió de {decimal(meses[bajo])} h ({bajo}) a "
            f"{decimal(meses[alto])} h ({alto}). Agosto de 2026 es parcial (último inicio "
            f"el día {int(exp['ultimo_inicio'][-2:])}). Las horas agregadas pueden incluir "
            "paros simultáneos en diferentes equipos.", 696)
    pdf.showPage()


def pagina_regresion(pdf, paros):
    pagina(pdf, 5, "Mantenimiento predictivo", "Validación temporal",
           "Comparación de tres modelos con ventanas cronológicas y una reserva posterior.")
    titulo_seccion(pdf, "Líneas base de duración", 157)
    ventanas = paros["validaciones"]
    reserva = paros["reserva"]
    filas = [["Modelo", "MAE V1", "MAE V2", "MAE medio", "MAE reserva"]]
    for modelo, nombre in [("mediana_global", "Mediana global"),
                           ("mediana_por_equipo", "Mediana por equipo"), ("boosting", "Árboles")]:
        valores = [v["metricas"][modelo]["mae_h"] for v in ventanas]
        valores += [paros["mae_medio_validacion_h"][modelo], reserva["metricas"][modelo]["mae_h"]]
        filas.append([nombre, *[decimal(60 * v) for v in valores]])
    tabla(pdf, filas, [ANCHO - 308, 71, 71, 80, 86], 170, 21)
    n1, n2 = (numero(v["evaluacion"]) for v in ventanas)
    nr = numero(reserva["evaluacion"])
    parrafo(pdf, f"Todos los errores están en minutos. V1 abarca nov. 2025 a ene. 2026 (n={n1}); "
            f"V2, feb. a abr. 2026 (n={n2}). La reserva va del 1 de mayo al 23 de agosto de 2026 "
            f"(n={nr}). La selección se hizo por menor MAE medio en V1 y V2.", 264, 10)
    ganador = reserva["metricas"][paros["seleccionado"]]
    mejora = reserva["metricas"]["mediana_global"]["mae_h"] - ganador["mae_h"]
    parrafo(pdf, f"La mediana por equipo usa la mediana global cuando hay menos de 20 ejemplos "
            f"históricos de un equipo. En reserva redujo el MAE en {decimal(mejora * 60)} min "
            f"frente a la mediana global. El percentil 90 del error absoluto fue de "
            f"{decimal(ganador['p90_error_absoluto_h'] * 60)} min y la estimación quedó "
            f"{decimal(-ganador['sesgo_h'] * 60)} min por debajo de la duración real en promedio.",
            322, 11)
    titulo_seccion(pdf, "Fuga de información", 428)
    sin_ticket = paros["calidad"]["utilizables_sin_ticket_valido"]
    descartados = sum(v["intervalos_utilizables_excluidos_por_ticket"] for v in [*ventanas, reserva])
    parrafo(pdf, f"Los modelos usan equipo y, en el caso de árboles, hora y día de inicio. "
            f"Fin y duración se reservan para verificar y calcular la etiqueta. En cada corte se "
            f"entrena con intervalos ya cerrados y se retiran los tickets válidos que cruzan "
            f"la frontera temporal. La regla excluyó {descartados} intervalos entre los cortes. "
            f"En {numero(sin_ticket)} intervalos utilizables no se pudo verificar el cruce por "
            "falta de un ticket válido. Se estima la duración de un paro ya iniciado.", 442)
    titulo_seccion(pdf, "Reproducción desde las fuentes", 568)
    parrafo(pdf, "El repositorio exporta a CSV las columnas originales de <b>Clasificacion de Tickets "
            "2021.xlsm</b> (hoja Data) y <b>Resumen Downtime Current.xlsx</b> (hoja 2024). "
            "Luego genera los CSV de entrenamiento y validación desde esos extractos. Para tickets "
            "también exporta frecuencias, métricas por clase y la matriz completa. Para paros guarda "
            "un par de archivos por corte, además de predicciones y métricas en reserva. "
            "Los comandos están en el README.", 582)
    pdf.showPage()


def main():
    directorio = SALIDAS / "validacion_tickets"
    tickets = leer_json(directorio / "resultados.json")
    paros = leer_json(SALIDAS / "validacion_paros" / "informe.json")
    DESTINO.parent.mkdir(parents=True, exist_ok=True)
    pdf = canvas.Canvas(str(DESTINO), pagesize=A4)
    pdf.setTitle("Validación de tickets y duración de paros")
    pdf.setAuthor("FLEXCHALLENGE")
    pagina_tickets(pdf, tickets)
    pagina_metricas(pdf, tickets, leer_csv(directorio / "desbalance.csv"))
    pagina_matriz(pdf, tickets, directorio / "matriz_confusion.csv")
    pagina_paros(pdf, paros)
    pagina_regresion(pdf, paros)
    pdf.save()


if __name__ == "__main__":
    main()
