"""Dashboard – Intención de compra en sesiones online (Solemne III, Grupo 6).

Ejecutar desde la raíz del repositorio:
    streamlit run app/app.py
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sklearn
import streamlit as st

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from src.features import (EJEMPLO_CSV, MESES_VALIDOS, VISITANTES_VALIDOS,  # noqa: E402
                          avisos_coherencia, preparar_para_modelo, validar_registros)

AZUL, GRIS = "#2E6FBA", "#8A94A0"
st.set_page_config(page_title="Intención de compra online · Grupo 6", page_icon="🛒", layout="wide")


# -----------------------------------------------------------------------------
# Carga de artefactos generados por el Cuaderno 3 (C3-12)
# -----------------------------------------------------------------------------
@st.cache_resource
def cargar_modelos():
    import joblib
    return {"sin_pv": joblib.load(RAIZ / "models" / "modelo_sin_pv.joblib"),
            "con_pv": joblib.load(RAIZ / "models" / "modelo_con_pv.joblib")}


@st.cache_data
def cargar_resultados():
    with open(RAIZ / "models" / "resultados_test.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def cargar_muestra():
    return pd.read_csv(RAIZ / "data" / "muestra_g6.csv")


try:
    MODELOS = cargar_modelos()
    RES = cargar_resultados()
    MUESTRA = cargar_muestra()
except FileNotFoundError as e:
    st.error(f"No se encontró un archivo necesario: {e.filename}. "
             "Ejecuten los cuadernos C1, C2 y C3 para generar data/ y models/.")
    st.stop()
except Exception as e:  # p. ej., versión de scikit-learn incompatible
    st.error(f"No se pudieron cargar los modelos ({type(e).__name__}: {e}). "
             "Verifiquen que requirements.txt tenga las mismas versiones con que se entrenó (C3-12).")
    st.stop()

if RES["versiones"].get("scikit-learn") != sklearn.__version__:
    st.warning(f"El modelo se entrenó con scikit-learn {RES['versiones'].get('scikit-learn')} y aquí se usa "
               f"{sklearn.__version__}. Las predicciones podrían diferir.")

Y_TEST = np.array(RES["y_test"])
SEG_TEST = pd.DataFrame(RES["segmentos_test"])
NOMBRE_MODELO = {"sin_pv": "Sin PageValues (modelo elegido)", "con_pv": "Con PageValues (solo referencia)"}


def calcular_metricas(y, proba, umbral):
    pred = (proba >= umbral).astype(int)
    vp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); vn = int(((pred == 0) & (y == 0)).sum())
    recall = vp / (vp + fn) if vp + fn else np.nan
    precision = vp / (vp + fp) if vp + fp else np.nan
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else np.nan
    return {"recall": recall, "precision": precision, "f1": f1, "vp": vp, "fp": fp, "fn": fn, "vn": vn,
            "n": len(y), "marcadas": vp + fp}


def fmt(x, pct=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:.1%}" if pct else f"{x:.3f}"


# -----------------------------------------------------------------------------
# Controles (barra lateral)
# -----------------------------------------------------------------------------
st.sidebar.header("Controles")
clave = st.sidebar.radio("Modelo", ["sin_pv", "con_pv"], format_func=NOMBRE_MODELO.get,
                         help="El modelo con PageValues se muestra solo como referencia: "
                              "esa variable podría contener información de la propia compra (fuga).")
umbral_cuaderno = float(RES["modelos"][clave]["umbral"])
umbral = st.sidebar.slider("Umbral de decisión (probabilidad mínima para marcar 'compra')",
                           0.05, 0.95, umbral_cuaderno, 0.01, key=f"umbral_{clave}",
                           help="Más bajo: detecta más compradores (más recall) pero con más falsas alarmas.")
tipos = st.sidebar.multiselect("Tipo de visitante (segmento evaluado)", VISITANTES_VALIDOS,
                               default=VISITANTES_VALIDOS)
meses_presentes = [m for m in MESES_VALIDOS if m in set(MUESTRA["Month"])]
meses = st.sidebar.multiselect("Meses (pestaña Exploración)", meses_presentes, default=meses_presentes)
st.sidebar.caption(f"Umbral elegido en el cuaderno (C3-05): **{umbral_cuaderno:.2f}**")

# -----------------------------------------------------------------------------
# Encabezado
# -----------------------------------------------------------------------------
st.title("¿Terminará esta sesión en compra?")
st.markdown("Dashboard para **jefatura de marketing digital** de una tienda online: apoya la decisión de "
            "**a qué sesiones dirigir una intervención de conversión** (cupón, chat o recordatorio). "
            "Proyecto Solemne III · Introducción a la Ciencia de Datos · **Grupo 6**.")

tab_ctx, tab_res, tab_exp, tab_pred = st.tabs(
    ["📌 Contexto", "📊 Resultados del modelo", "🔎 Exploración y hallazgo", "🧮 Predecir nueva sesión"])

# -----------------------------------------------------------------------------
# Pestaña 1: contexto
# -----------------------------------------------------------------------------
with tab_ctx:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Problema y pregunta")
        st.markdown("""
- **Usuario:** jefe/a de marketing digital.
- **Decisión:** a qué sesiones activas mostrar una intervención con costo.
- **Pregunta analítica:** ¿se puede clasificar, con las variables de navegación de la sesión, si terminará en compra?
- **Técnica:** clasificación (Random Forest con clases balanceadas), comparada con una línea base (árbol de profundidad 3).
- **Criterio de éxito** (fijado el 30/11/2026, antes de modelar): recall de la clase *compra* ≥ 0,70 y precisión ≥ 0,40 en el conjunto de prueba.
""")
        cumple = RES["criterio"]["cumple"]
        st.info(f"Resultado frente al criterio (modelo sin PageValues, umbral del cuaderno): **{cumple}**.")
    with c2:
        st.subheader("Datos")
        st.markdown(f"""
- **Fuente:** *Online Shoppers Purchasing Intention Dataset*, UCI Machine Learning Repository
  (Sakar y Kastro, 2018). DOI: [10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q). Licencia CC BY 4.0.
- **Unidad de análisis:** una sesión de navegación. Variable objetivo: `Revenue`.
- **Muestra de trabajo:** 80 % estratificado por `Revenue`, semilla 6 ({len(MUESTRA):,} sesiones).
- **Conjunto de prueba:** {RES['n_test']:,} sesiones reservadas (30 % tras eliminar duplicados).
""".replace(",", "."))
        st.subheader("Limitaciones")
        st.markdown("""
- El modelo se entrenó con **sesiones completas**; en uso real se aplicaría a mitad de sesión.
- Datos de **una sola tienda y un solo año** (donados en 2018): validar con datos recientes antes de usarlo.
- `PageValues` podría contener información de la compra: por eso el modelo elegido **no la usa**.
- Una probabilidad alta **no implica** que la intervención cause la compra; eso requiere un piloto A/B.
""")

# -----------------------------------------------------------------------------
# Pestaña 2: resultados en prueba
# -----------------------------------------------------------------------------
with tab_res:
    mascara = SEG_TEST["VisitorType"].isin(tipos).to_numpy()
    proba = np.array(RES["modelos"][clave]["proba"])
    st.subheader(f"Desempeño en el conjunto de prueba · {NOMBRE_MODELO[clave]}")
    if mascara.sum() == 0:
        st.warning("No hay sesiones para el segmento elegido. Seleccione al menos un tipo de visitante.")
    else:
        y_seg, p_seg = Y_TEST[mascara], proba[mascara]
        m = calcular_metricas(y_seg, p_seg, umbral)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Recall (compra)", fmt(m["recall"]), help="De las sesiones que compraron, fracción detectada.")
        k2.metric("Precisión (compra)", fmt(m["precision"]), help="De las sesiones marcadas, fracción que compró.")
        k3.metric("F1 (compra)", fmt(m["f1"]))
        k4.metric("Sesiones marcadas", f"{m['marcadas']} de {m['n']}",
                  help="Sesiones a las que se mostraría la intervención con este umbral.")

        coincide = abs(umbral - umbral_cuaderno) < 1e-9 and len(tipos) == len(VISITANTES_VALIDOS)
        if coincide:
            st.caption("Con el umbral del cuaderno y todos los segmentos, estas cifras coinciden con C3-07.")
        else:
            st.caption("⚠️ Cifras recalculadas con el umbral o segmento elegido: difieren de las del informe (C3-07).")
        if (y_seg == 1).sum() < 30:
            st.caption("⚠️ El segmento tiene menos de 30 compras: las métricas son inestables.")

        g1, g2 = st.columns([1, 1.2])
        with g1:
            z = [[m["vn"], m["fp"]], [m["fn"], m["vp"]]]
            fig = go.Figure(go.Heatmap(
                z=z, x=["Predice: no compra", "Predice: compra"], y=["Real: no compra", "Real: compra"],
                colorscale="Blues", showscale=False, text=z, texttemplate="%{text}",
                hovertemplate="%{y} · %{x}<br>%{z} sesiones<extra></extra>"))
            fig.update_layout(title=f"Matriz de confusión (umbral {umbral:.2f})", height=360,
                              yaxis=dict(autorange="reversed"), margin=dict(l=10, r=10, t=50, b=10))
            st.plotly_chart(fig, width="stretch")
        with g2:
            ts = np.round(np.arange(0.05, 0.951, 0.01), 2)
            curva = pd.DataFrame([calcular_metricas(y_seg, p_seg, t) | {"umbral": t} for t in ts])
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=curva["umbral"], y=curva["recall"], name="Recall (compra)",
                                     line=dict(color=AZUL, width=2)))
            fig.add_trace(go.Scatter(x=curva["umbral"], y=curva["precision"], name="Precisión (compra)",
                                     line=dict(color="#C8553D", width=2)))
            fig.add_vline(x=umbral, line_dash="dot", annotation_text="umbral actual")
            fig.add_hline(y=0.70, line_dash="dash", line_color=AZUL, opacity=0.4)
            fig.add_hline(y=0.40, line_dash="dash", line_color="#C8553D", opacity=0.4)
            fig.update_layout(title="Recall y precisión según el umbral (líneas punteadas: criterio)",
                              xaxis_title="Umbral de probabilidad", yaxis_title="Valor (0 a 1)",
                              hovermode="x unified", height=360, margin=dict(l=10, r=10, t=50, b=10),
                              legend=dict(orientation="h", y=-0.25))
            st.plotly_chart(fig, width="stretch")

    st.subheader("Comparación de modelos (umbral del cuaderno, todo el conjunto de prueba)")
    filas = []
    for nombre, met in [(RES["linea_base"]["nombre"], RES["linea_base"]["metricas"]),
                        (RES["modelos"]["sin_pv"]["nombre"] + " ← elegido", RES["modelos"]["sin_pv"]["metricas"]),
                        (RES["modelos"]["con_pv"]["nombre"] + " (referencia)", RES["modelos"]["con_pv"]["metricas"])]:
        filas.append({"Modelo": nombre, **{k: round(v, 3) for k, v in met.items()}})
    st.dataframe(pd.DataFrame(filas).set_index("Modelo"), width="stretch")
    st.caption("Fuente: Cuaderno 3, celda C3-07.")

    imp = pd.DataFrame(RES["importancia_permutacion"]).iloc[::-1]
    fig = px.bar(imp, x="Importancia media", y="Variable", orientation="h", error_x="Desv. estándar",
                 color_discrete_sequence=[AZUL],
                 title="Variables que más influyen en el modelo elegido (importancia por permutación)")
    fig.update_layout(height=380, xaxis_title="Caída de la average precision al permutar la variable",
                      yaxis_title=None, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("Fuente: Cuaderno 3, celda C3-10.")

# -----------------------------------------------------------------------------
# Pestaña 3: exploración y hallazgo
# -----------------------------------------------------------------------------
with tab_exp:
    st.subheader("Tasa de compra por mes (muestra de trabajo)")
    datos = MUESTRA[MUESTRA["VisitorType"].isin(tipos) & MUESTRA["Month"].isin(meses)]
    if datos.empty:
        st.warning("No hay sesiones con los filtros elegidos. Amplíe los meses o tipos de visitante.")
    else:
        rev = datos["Revenue"].astype(str).str.upper().eq("TRUE")
        tasa = (datos.assign(compra=rev).groupby("Month")["compra"].agg(["mean", "size"])
                .reindex([m for m in MESES_VALIDOS if m in meses]).dropna().reset_index())
        tasa["Tasa de compra (%)"] = 100 * tasa["mean"]
        fig = px.bar(tasa, x="Month", y="Tasa de compra (%)", color_discrete_sequence=[AZUL],
                     hover_data={"size": True, "mean": False},
                     labels={"Month": "Mes", "size": "N.º de sesiones"},
                     title=f"Porcentaje de sesiones que terminan en compra ({len(datos):,} sesiones filtradas)".replace(",", "."))
        fig.add_hline(y=100 * rev.mean(), line_dash="dash", line_color=GRIS,
                      annotation_text=f"Promedio filtrado {100 * rev.mean():.1f} %")
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")

    st.subheader("Hallazgo: priorizar sesiones según la probabilidad del modelo")
    proba_eleg = np.array(RES["modelos"]["sin_pv"]["proba"])
    orden = np.argsort(-proba_eleg)
    y_ord = Y_TEST[orden]
    x = 100 * np.arange(1, len(y_ord) + 1) / len(y_ord)
    ycum = 100 * np.cumsum(y_ord) / max(y_ord.sum(), 1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=ycum, name="Modelo sin PageValues", line=dict(color=AZUL, width=2),
                             hovertemplate="Top %{x:.0f} % de sesiones → %{y:.1f} % de compras<extra></extra>"))
    fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], name="Selección al azar",
                             line=dict(color=GRIS, width=2, dash="dash")))
    fig.update_layout(title="Compras capturadas al priorizar sesiones (conjunto de prueba)",
                      xaxis_title="% de sesiones priorizadas (de mayor a menor probabilidad)",
                      yaxis_title="% de compras capturadas", height=380,
                      margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig, width="stretch")
    h = RES["hallazgo"]["top_20"]
    st.success(f"**Hallazgo:** el 20 % de las sesiones con mayor probabilidad concentra el "
               f"**{h['pct_compras_capturadas']:.1%}** de las compras del conjunto de prueba "
               f"(tasa de compra en ese grupo: {h['tasa_compra_en_grupo']:.1%}, frente a "
               f"{RES['hallazgo']['tasa_base']:.1%} en total). Fuente: Cuaderno 3, celda C3-11.")
    st.markdown("**Implicación para la decisión:** concentrar la intervención en las sesiones con mayor "
                "probabilidad, en lugar de mostrarla a todas, reduce su costo. **Antes de aplicarlo:** un piloto "
                "A/B con datos recientes de la tienda para medir si la intervención aumenta realmente la conversión.")

# -----------------------------------------------------------------------------
# Pestaña 4: predicción de registros nuevos
# -----------------------------------------------------------------------------
def predecir(df_entrada: pd.DataFrame, clave_modelo: str, umbral_uso: float):
    requiere_pv = clave_modelo == "con_pv"
    limpio, errores = validar_registros(df_entrada, requiere_pagevalues=requiere_pv)
    if errores:
        return None, errores, []
    paquete = MODELOS[clave_modelo]
    X = preparar_para_modelo(limpio)
    avisos = avisos_coherencia(limpio)
    encoder = paquete["modelo"].named_steps["pre"].named_transformers_["cat"]
    cat_cols = paquete["modelo"].named_steps["pre"].transformers_[1][2]
    for col, conocidas in zip(cat_cols, encoder.categories_):
        nuevas = sorted(set(X[col].astype(str)) - set(map(str, conocidas)))
        if nuevas:
            avisos.append(f"'{col}' tiene valores no vistos en entrenamiento ({', '.join(nuevas)}); "
                          "el modelo los ignora y la predicción es menos confiable.")
    proba = paquete["modelo"].predict_proba(X[paquete["columnas"]])[:, 1]
    salida = df_entrada.copy()
    salida["probabilidad_compra"] = proba.round(3)
    salida["clase_predicha"] = np.where(proba >= umbral_uso, "Compra", "No compra")
    return salida, [], avisos


with tab_pred:
    st.subheader("Clasificar una sesión nueva")
    st.markdown(f"Se usa el modelo **{NOMBRE_MODELO[clave]}** con el umbral **{umbral:.2f}** (barra lateral). "
                "Los datos pasan por el mismo preprocesamiento que en el entrenamiento (`src/features.py`).")
    modo = st.radio("Forma de ingreso", ["Formulario (una sesión)", "Archivo CSV (una o más sesiones)"],
                    horizontal=True)

    if modo.startswith("Formulario"):
        with st.form("form_sesion"):
            a, b, c = st.columns(3)
            with a:
                adm = st.number_input("Páginas administrativas", min_value=0, value=2, step=1)
                adm_d = st.number_input("Tiempo en administrativas", min_value=0.0, value=60.0)
                inf = st.number_input("Páginas informativas", min_value=0, value=0, step=1)
                inf_d = st.number_input("Tiempo en informativas", min_value=0.0, value=0.0)
                prod = st.number_input("Páginas de producto", min_value=0, value=20, step=1)
                prod_d = st.number_input("Tiempo en páginas de producto", min_value=0.0, value=800.0)
            with b:
                bounce = st.number_input("BounceRates (0 a 1)", min_value=0.0, max_value=1.0, value=0.01, format="%.4f")
                exitr = st.number_input("ExitRates (0 a 1)", min_value=0.0, max_value=1.0, value=0.03, format="%.4f")
                pv = st.number_input("PageValues (solo modelo de referencia)", min_value=0.0, value=0.0,
                                     disabled=(clave == "sin_pv"))
                special = st.selectbox("SpecialDay (cercanía a fecha especial)", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
                mes = st.selectbox("Mes", meses_presentes or MESES_VALIDOS)
            with c:
                visit = st.selectbox("Tipo de visitante", VISITANTES_VALIDOS)
                weekend = st.checkbox("Fin de semana")
                os_ = st.number_input("OperatingSystems (código)", min_value=1, value=2, step=1)
                browser = st.number_input("Browser (código)", min_value=1, value=2, step=1)
                region = st.number_input("Region (código)", min_value=1, value=1, step=1)
                traffic = st.number_input("TrafficType (código)", min_value=1, value=2, step=1)
            st.caption("Los tiempos usan la misma unidad que el dataset (la ficha UCI no la informa).")
            enviado = st.form_submit_button("Clasificar sesión")
        if enviado:
            registro = pd.DataFrame([{
                "Administrative": adm, "Administrative_Duration": adm_d, "Informational": inf,
                "Informational_Duration": inf_d, "ProductRelated": prod, "ProductRelated_Duration": prod_d,
                "BounceRates": bounce, "ExitRates": exitr, "PageValues": pv, "SpecialDay": special,
                "Month": mes, "OperatingSystems": os_, "Browser": browser, "Region": region,
                "TrafficType": traffic, "VisitorType": visit, "Weekend": weekend}])
            try:
                salida, errores, avisos = predecir(registro, clave, umbral)
            except Exception as e:
                salida, errores, avisos = None, [f"Error inesperado al predecir ({type(e).__name__}). "
                                                 "Revise los valores ingresados."], []
            for e in errores:
                st.error(e)
            for a_ in avisos:
                st.warning(a_)
            if salida is not None:
                p = float(salida["probabilidad_compra"].iloc[0])
                clase = salida["clase_predicha"].iloc[0]
                (st.success if clase == "Compra" else st.info)(
                    f"Clase predicha: **{clase}** · probabilidad estimada de compra: **{p:.1%}** (umbral {umbral:.2f}).")
    else:
        plantilla = EJEMPLO_CSV
        st.caption("La plantilla trae 2 sesiones de ejemplo inventadas para mostrar el formato; reemplácelas por las suyas.")
        st.download_button("Descargar plantilla CSV", plantilla.to_csv(index=False).encode("utf-8"),
                           "plantilla_sesiones.csv", "text/csv")
        archivo = st.file_uploader("Suba un CSV con las columnas de la plantilla (máx. 5.000 filas)", type=["csv"])
        if archivo is not None:
            try:
                df_in = pd.read_csv(io.BytesIO(archivo.getvalue()))
            except Exception:
                st.error("No se pudo leer el archivo. Verifique que sea un CSV separado por comas, "
                         "con encabezados en la primera fila.")
                df_in = None
            if df_in is not None:
                if len(df_in) > 5000:
                    st.error(f"El archivo tiene {len(df_in)} filas; el máximo es 5.000. Divídalo en partes.")
                else:
                    try:
                        salida, errores, avisos = predecir(df_in, clave, umbral)
                    except Exception as e:
                        salida, errores, avisos = None, [f"Error inesperado al predecir ({type(e).__name__}). "
                                                         "Compare su archivo con la plantilla."], []
                    for e in errores:
                        st.error(e)
                    for a_ in avisos:
                        st.warning(a_)
                    if salida is not None:
                        st.success(f"{len(salida)} sesiones clasificadas: "
                                   f"{(salida['clase_predicha'] == 'Compra').sum()} marcadas como 'Compra'.")
                        st.dataframe(salida, width="stretch")
                        st.download_button("Descargar resultados", salida.to_csv(index=False).encode("utf-8"),
                                           "predicciones.csv", "text/csv")

st.divider()
st.caption("Grupo 6 · Vicente Diaz, Joaquin Escobar, Vicente Gonzalez, Sergio Sanhueza y Martin Vasquez · "
           "Datos: UCI Machine Learning Repository (CC BY 4.0).")
