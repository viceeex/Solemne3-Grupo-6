# Pendientes – Solemne III · Grupo 6

**Entrega:** 5 de diciembre de 2026.
Última actualización: 04/12/2026, noche.

---

## ✅ Hecho

- Dataset descargado de UCI (`data/online_shoppers_intention.csv`, 12.330 sesiones).
- Cuadernos C1, C2 y C3 **ejecutados con los datos reales, sin errores**, con todas las interpretaciones escritas.
- Modelos y resultados exportados en `models/`; `requirements.txt` con las versiones exactas.
- Dashboard probado con los modelos reales (coincide con C3-07).
- Revisión crítica con IA (requisito 8) incluida en el informe (Anexo B y sección 8).
- **Informe** en `informe/Informe_Solemne3_Grupo6.docx`: cuerpo de 5 páginas, portada y anexos A–E.

**Resultado principal:** Random Forest sin PageValues, en prueba: recall 0,718 (cumple ≥ 0,70) y precisión 0,298 (no cumple ≥ 0,40). El criterio se cumple **parcialmente**.

---

## ⏳ Falta para publicar (depende de la cuenta de GitHub de Sergio)

- [ ] Sergio inicia sesión en GitHub en el navegador integrado de la app de Claude y confirma la publicación.
- [ ] Crear el repositorio público `solemne3-grupo6` y subir los archivos (conectar GitHub en claude.ai o arrastrar la carpeta en la web de GitHub).
- [ ] Publicar la app en Streamlit Community Cloud (y Render como respaldo), con Python 3.13.
- [ ] Pegar las URLs en el README y en el informe (portada y sección 9.1; hoy están marcadas en amarillo).
- [ ] Probar la URL en modo incógnito.

## ⏳ Falta del grupo antes de entregar

- [ ] **Anexo E del informe:** completar la declaración de contribuciones con lo que hizo realmente cada integrante.
- [ ] **Leer y revisar el informe completo.** Se redactó con IA (declarado en el Anexo D), y el enunciado permite la IA solo para programar y en los requisitos 3.4 y 8.
- [ ] Exportar el informe a PDF si la plataforma lo pide.

## 🎬 Video (pendiente del grupo)

Máximo 10 minutos y al menos 1 minuto por integrante. Guion sugerido:

| Parte | Contenido | Quién |
|---|---|---|
| 1 | Problema, usuario, decisión y criterio de éxito (fase 1) | Vicente Diaz |
| 2 | Datos: calidad, desbalance, gráfico de PageValues, muestra (fase 2) | Vicente Diaz o Joaquin Escobar |
| 3 | Preparación: duplicados, variables con IA, PCA (fase 3) | Joaquin Escobar |
| 4 | Modelos, fuga de información y resultados en prueba (fases 4 y 5) | Vicente Gonzalez |
| 5 | Criterio cumplido parcialmente, hallazgo, aplicación y revisión con IA (fases 6 a 8) | Martin Vasquez |
| 6 | Demostración del dashboard: controles, formulario, CSV con error (fase 9) | Sergio Sanhueza |

---

## Decisiones tomadas (trazabilidad, requisito 3.6)

| Fecha | Decisión |
|---|---|
| 30/11/2026 | Criterio de éxito: recall de compra ≥ 0,70 y precisión ≥ 0,40 en prueba, con el modelo sin PageValues. |
| 30/11/2026 | El modelo elegido no usa PageValues (posible fuga); el que la usa queda como referencia. |
| 30/11/2026 | Orden: muestra 80 % → eliminación de duplicados → partición 70/30 estratificada (semilla 6). |
| 30/11/2026 | Desbalance con `class_weight="balanced"` y ajuste de umbral; sin SMOTE. |
| 30/11/2026 | Línea base: árbol de profundidad 3; alternativa: Random Forest; hiperparámetros por *average precision* con validación cruzada de 5 pliegues. |
| 30/11/2026 | 3 variables con IA: `total_paginas`, `prop_paginas_producto`, `duracion_media_por_pagina`. |
| 04/12/2026 | PCA no se usa (6 de 13 componentes para el 82,3 % de la varianza). |
| 04/12/2026 | Tras la revisión con IA: se agrega C3-09b (sensibilidad del umbral), la limitación del mes, y el efecto de las variables con IA se describe como no concluyente. |
| 04/12/2026 | El grupo pidió que la IA redactara el borrador del informe; se declara en el Anexo D. |
