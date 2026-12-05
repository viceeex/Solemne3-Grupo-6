# ¿Terminará esta sesión en compra? — Solemne III · Grupo 6

Dashboard interactivo y cuadernos de análisis para la asignatura **Introducción a la Ciencia de Datos**.
Proyecto desarrollado según la metodología CRISP-DM.

- **Integrantes:** Vicente Diaz, Joaquin Escobar, Vicente Gonzalez, Sergio Sanhueza y Martin Vasquez.
- **Datos:** *Online Shoppers Purchasing Intention Dataset* — Sakar, C. y Kastro, Y. (2018). UCI Machine
  Learning Repository. DOI: [10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q). Licencia CC BY 4.0.
- **Técnica:** clasificación (variable objetivo `Revenue`). Semilla aleatoria: **6**.
- **App publicada:** [https://solemne3-grupo-6-azthvz7ob2pftwancsivsc.streamlit.app](https://solemne3-grupo-6-azthvz7ob2pftwancsivsc.streamlit.app)

> La app usa planes gratuitos: si nadie la visitó recientemente, **la primera carga puede tardar alrededor de un minuto**.

---

## Estructura

```
├── data/                  # CSV original de UCI, muestra del 80 % y particiones
├── notebooks/
│   ├── C1_problema_y_datos.ipynb        # Fases 1 y 2: problema, calidad de datos, muestra
│   ├── C2_preparacion.ipynb             # Fase 3: duplicados, partición, variables nuevas, PCA
│   └── C3_modelado_y_evaluacion.ipynb   # Fases 4 a 7: modelos, fuga, evaluación, hallazgo, exportación
├── src/features.py        # Preprocesamiento y validación compartidos por cuadernos y app
├── models/                # Modelos entrenados y resultados de prueba (generados por C3)
├── app/app.py             # Dashboard en Streamlit + Plotly
├── requirements.txt       # Dependencias (C3 lo reescribe con las versiones exactas usadas)
└── gestion/PENDIENTES.md  # Lista de tareas del grupo
```

## 1. Reproducir el análisis (Jupyter en Anaconda)

1. Descargar el dataset desde UCI (DOI 10.24432/C5F88Q), descomprimir y copiar
   `online_shoppers_intention.csv` en la carpeta `data/`.
2. Abrir Jupyter desde Anaconda Navigator y entrar a `notebooks/`.
3. Ejecutar **en orden** C1, C2 y C3 con *Kernel → Restart & Run All*.
   - C3 tarda varios minutos (búsqueda de hiperparámetros con validación cruzada).
   - C3 genera `models/` y reescribe `requirements.txt` con las versiones exactas de pandas, numpy,
     scikit-learn y joblib usadas para entrenar. **No editen esas versiones a mano:** el modelo debe
     cargarse con la misma versión de scikit-learn con que se entrenó.

Los cuadernos solo usan librerías incluidas en Anaconda (pandas, numpy, scikit-learn, matplotlib, joblib).

## 2. Ejecutar el dashboard localmente

Desde **Anaconda Prompt**, en la carpeta raíz del proyecto:

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

Se abre en el navegador (por defecto `http://localhost:8501`). Requiere haber ejecutado C1 a C3.

## 3. Publicar

### Render (principal)
1. Subir el repositorio a GitHub (público), **incluyendo `data/` y `models/`**.
2. En Render: *New → Web Service* → conectar el repositorio.
3. Configuración:
   - **Runtime:** Python
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `streamlit run app/app.py --server.port $PORT --server.address 0.0.0.0`
   - **Instance Type:** Free
   - **Variable de entorno:** `PYTHON_VERSION` = `3.13.18` (la versión con que se entrenó el modelo, impresa en C3-12).
4. Para evitar que se duerma (Render apaga el plan gratuito tras 15 minutos sin tráfico), programar un
   ping a la URL cada 10 minutos, por ejemplo con cron-job.org.

### Streamlit Community Cloud (respaldo)
1. *Create app* → elegir el repositorio y la rama.
2. **Main file path:** `app/app.py`.
3. En *Advanced settings*, elegir Python 3.13 (la versión con que se entrenó el modelo, C3-12).

## 4. Uso del dashboard

- **Controles (barra lateral):** modelo (sin PageValues = elegido; con PageValues = referencia),
  umbral de decisión, tipo de visitante y meses. Actualizan indicadores, matriz de confusión y gráficos.
- **Predecir nueva sesión:** formulario o carga de CSV (descargar la plantilla desde la app).
  Si un dato es inválido o falta una columna, la app muestra qué corregir y sigue funcionando.

## Uso de inteligencia artificial

El código de este repositorio se desarrolló con apoyo de Claude (Anthropic), según lo permitido por el
enunciado (programación y requisitos 3.4 y 8). El registro de las consultas está en C2 (requisito 3.4)
y en los anexos del informe (requisito 8).
