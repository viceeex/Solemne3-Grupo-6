"""Funciones compartidas por los cuadernos (C2, C3) y el dashboard (app/app.py).

Usar el mismo código en ambos lugares garantiza que un registro nuevo reciba
exactamente el mismo tratamiento que los datos de entrenamiento (requisito 9.3).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ----------------------------------------------------------------------------
# Definición de columnas
# ----------------------------------------------------------------------------
TARGET = "Revenue"

NUM_ORIGINALES = [
    "Administrative", "Administrative_Duration",
    "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "PageValues", "SpecialDay",
]
CAT_ORIGINALES = ["Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType"]
BIN_ORIGINALES = ["Weekend"]

# Variables creadas con ayuda de IA (requisito 3.4)
NUEVAS = ["total_paginas", "prop_paginas_producto", "duracion_media_por_pagina"]

MESES_VALIDOS = ["Jan", "Feb", "Mar", "Apr", "May", "June",
                 "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
VISITANTES_VALIDOS = ["Returning_Visitor", "New_Visitor", "Other"]

COLUMNAS_ENTRADA = NUM_ORIGINALES + CAT_ORIGINALES + BIN_ORIGINALES


def columnas_modelo(con_pagevalues: bool, con_nuevas: bool = True):
    """Devuelve (numéricas, categóricas) que usa cada variante del modelo."""
    num = [c for c in NUM_ORIGINALES if con_pagevalues or c != "PageValues"]
    num += BIN_ORIGINALES
    if con_nuevas:
        num += NUEVAS
    return num, list(CAT_ORIGINALES)


# ----------------------------------------------------------------------------
# Tipos y variables nuevas
# ----------------------------------------------------------------------------
def _a_booleano(serie: pd.Series) -> pd.Series:
    if serie.dtype == bool:
        return serie
    mapa = {"TRUE": True, "FALSE": False, "1": True, "0": False,
            "SI": True, "SÍ": True, "NO": False}
    return serie.astype(str).str.strip().str.upper().map(mapa)


def preparar_tipos(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte tipos: binarias a 0/1 y códigos numéricos a texto (categóricas nominales)."""
    out = df.copy()
    for col in BIN_ORIGINALES + ([TARGET] if TARGET in out.columns else []):
        out[col] = _a_booleano(out[col]).astype(int)
    for col in ["OperatingSystems", "Browser", "Region", "TrafficType"]:
        out[col] = out[col].astype(int).astype(str)
    out["Month"] = out["Month"].astype(str)
    out["VisitorType"] = out["VisitorType"].astype(str)
    return out


def agregar_variables(df: pd.DataFrame) -> pd.DataFrame:
    """Crea las 3 variables propuestas con IA (requisito 3.4).

    * total_paginas: páginas visitadas en la sesión (administrativas + informativas + producto).
    * prop_paginas_producto: fracción de las páginas que son de producto (0 si no hay páginas).
    * duracion_media_por_pagina: tiempo total dividido por el total de páginas (0 si no hay páginas).
    """
    out = df.copy()
    total = out["Administrative"] + out["Informational"] + out["ProductRelated"]
    duracion = (out["Administrative_Duration"] + out["Informational_Duration"]
                + out["ProductRelated_Duration"])
    out["total_paginas"] = total
    out["prop_paginas_producto"] = np.where(total > 0, out["ProductRelated"] / total.where(total > 0, 1), 0.0)
    out["duracion_media_por_pagina"] = np.where(total > 0, duracion / total.where(total > 0, 1), 0.0)
    return out


def construir_preprocesador(num_cols, cat_cols) -> ColumnTransformer:
    """Escalado de numéricas y one-hot de categóricas. Se ajusta SOLO con entrenamiento
    porque va dentro de un Pipeline de scikit-learn (requisito 4.6)."""
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # scikit-learn < 1.2
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)
    return ColumnTransformer(
        transformers=[("num", StandardScaler(), list(num_cols)),
                      ("cat", ohe, list(cat_cols))],
        remainder="drop",
    )


# ----------------------------------------------------------------------------
# Validación de registros nuevos (requisitos 9.3 y 9.4)
# ----------------------------------------------------------------------------
_RANGOS = {
    "BounceRates": (0.0, 1.0), "ExitRates": (0.0, 1.0), "SpecialDay": (0.0, 1.0),
}
_ENTEROS = ["Administrative", "Informational", "ProductRelated",
            "OperatingSystems", "Browser", "Region", "TrafficType"]


def validar_registros(df: pd.DataFrame, requiere_pagevalues: bool):
    """Revisa un DataFrame de entrada.

    Devuelve (df_limpio, errores). Si `errores` no está vacío, df_limpio es None.
    Cada error es un texto que explica qué está mal y cómo corregirlo.
    """
    errores: list[str] = []
    if df is None or len(df) == 0:
        return None, ["El archivo no contiene filas. Agregue al menos una sesión."]

    requeridas = [c for c in COLUMNAS_ENTRADA if requiere_pagevalues or c != "PageValues"]
    faltan = [c for c in requeridas if c not in df.columns]
    if faltan:
        return None, [f"Faltan columnas obligatorias: {', '.join(faltan)}. "
                      "Use la plantilla CSV que ofrece la aplicación."]

    datos = df[requeridas].copy()
    if not requiere_pagevalues:
        datos["PageValues"] = 0.0  # no se usa en el modelo sin PageValues

    for col in NUM_ORIGINALES + ["OperatingSystems", "Browser", "Region", "TrafficType"]:
        if col not in datos.columns:
            continue
        convertida = pd.to_numeric(datos[col], errors="coerce")
        malas = convertida.isna() & datos[col].notna()
        vacias = datos[col].isna()
        if vacias.any():
            errores.append(f"'{col}' tiene valores vacíos en las filas {_filas(vacias)}. Complete un número.")
        if malas.any():
            errores.append(f"'{col}' tiene valores no numéricos en las filas {_filas(malas)}. Use solo números (punto decimal).")
        datos[col] = convertida
        negativas = convertida < 0
        if negativas.any():
            errores.append(f"'{col}' no puede ser negativa (filas {_filas(negativas)}).")
        if col in _RANGOS:
            lo, hi = _RANGOS[col]
            fuera = (convertida < lo) | (convertida > hi)
            if fuera.any():
                errores.append(f"'{col}' debe estar entre {lo} y {hi} (filas {_filas(fuera)}).")
        if col in _ENTEROS:
            no_entero = convertida.notna() & (convertida % 1 != 0)
            if no_entero.any():
                errores.append(f"'{col}' debe ser un número entero (filas {_filas(no_entero)}).")

    mes_malo = ~datos["Month"].astype(str).isin(MESES_VALIDOS)
    if mes_malo.any():
        errores.append(f"'Month' no válido en filas {_filas(mes_malo)}. Valores permitidos: {', '.join(MESES_VALIDOS)}.")
    vis_malo = ~datos["VisitorType"].astype(str).isin(VISITANTES_VALIDOS)
    if vis_malo.any():
        errores.append(f"'VisitorType' no válido en filas {_filas(vis_malo)}. Valores permitidos: {', '.join(VISITANTES_VALIDOS)}.")
    wk = _a_booleano(datos["Weekend"])
    if wk.isna().any():
        errores.append(f"'Weekend' debe ser TRUE/FALSE o 1/0 (filas {_filas(wk.isna())}).")

    if errores:
        return None, errores
    return datos, []


def avisos_coherencia(datos: pd.DataFrame) -> list[str]:
    """Advertencias (no bloquean la predicción): tiempo registrado sin páginas visitadas.
    Se deja como aviso porque no se ha verificado si esto ocurre en los datos originales."""
    avisos = []
    for n_col, d_col in [("Administrative", "Administrative_Duration"),
                         ("Informational", "Informational_Duration"),
                         ("ProductRelated", "ProductRelated_Duration")]:
        incoh = (datos[n_col] == 0) & (datos[d_col] > 0)
        if incoh.any():
            avisos.append(f"'{d_col}' es mayor que 0 pero '{n_col}' es 0 (filas {_filas(incoh)}). "
                          "Revise si el dato es correcto.")
    return avisos


EJEMPLO_CSV = pd.DataFrame([
    {"Administrative": 2, "Administrative_Duration": 60.0, "Informational": 0, "Informational_Duration": 0.0,
     "ProductRelated": 20, "ProductRelated_Duration": 800.0, "BounceRates": 0.01, "ExitRates": 0.03,
     "PageValues": 0.0, "SpecialDay": 0.0, "Month": "Nov", "OperatingSystems": 2, "Browser": 2,
     "Region": 1, "TrafficType": 2, "VisitorType": "Returning_Visitor", "Weekend": False},
    {"Administrative": 0, "Administrative_Duration": 0.0, "Informational": 0, "Informational_Duration": 0.0,
     "ProductRelated": 1, "ProductRelated_Duration": 0.0, "BounceRates": 0.2, "ExitRates": 0.2,
     "PageValues": 0.0, "SpecialDay": 0.0, "Month": "May", "OperatingSystems": 1, "Browser": 1,
     "Region": 3, "TrafficType": 1, "VisitorType": "New_Visitor", "Weekend": True},
])[COLUMNAS_ENTRADA]


def _filas(mascara: pd.Series) -> str:
    idx = [str(i + 1) for i, v in enumerate(mascara.to_numpy()) if v]
    return ", ".join(idx[:10]) + (" …" if len(idx) > 10 else "")


def preparar_para_modelo(df: pd.DataFrame) -> pd.DataFrame:
    """Tipos + variables nuevas: lo mismo que reciben los modelos en C3."""
    return agregar_variables(preparar_tipos(df))
