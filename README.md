# Más allá del notebook (Beyond the Notebook)

Caso de estudio para un taller de 4 horas (Universidad Javeriana): cómo un modelo de scoring de crédito pasa de un notebook a producción y por qué falla en silencio.

## Requisitos para el devcontainer
Para trabajar dentro del contenedor (la opción recomendada en el taller) necesitas:

| Requisito | Detalle |
|---|---|
| [Docker Desktop](https://www.docker.com/products/docker-desktop/) | (o Docker Engine en Linux) instalado y **en ejecución** antes de abrir el proyecto |
| [VS Code](https://code.visualstudio.com/) | |
| Extensión [Dev Containers](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-containers) (`ms-vscode-remote.remote-containers`) | se instala a mano una sola vez; permite "Reopen in Container" |
| [Git](https://git-scm.com/) | para clonar el repositorio |
| Conexión a internet en la primera apertura | descarga la imagen `mcr.microsoft.com/devcontainers/python:3.12` y el dataset (~167 MB) |
| ~4 GB de disco libres y ≥ 4 GB de RAM asignados a Docker | orientativo; no está medido |

Las extensiones de Python y Jupyter (`ms-python.python`, `ms-toolsai.jupyter`) **no** hay que instalarlas: el devcontainer las instala dentro del contenedor. Tampoco necesitas Python ni uv en tu máquina.

Pasos:
1. `git clone <url-del-repositorio>` y abre la carpeta en VS Code.
2. Paleta de comandos (`Cmd/Ctrl+Shift+P`) → **Dev Containers: Reopen in Container**.
3. Espera a que termine `postCreateCommand` (instala uv, ejecuta `make setup`: dependencias y descarga del dataset). La primera vez tarda varios minutos.
4. Abre un cuaderno de `notebooks/` y elige el kernel de `.venv`, o ejecuta `make baseline` en la terminal.

Los puertos de `make serve` (8000) y `make slides` (8123) los reenvía VS Code automáticamente a tu navegador.

Sin Docker: usa Colab (cada cuaderno tiene su botón "Open in Colab") o `make setup` local con [uv](https://docs.astral.sh/uv/).

---

El repositorio cubre el taller completo, en siete bloques:

| Bloque | Cuaderno | Tema |
|---|---|---|
| (previo, opcional) | `00_EDA` | Exploración de los datos |
| 1 | `01_temporal_baseline` | Evaluar con un split temporal, métricas por periodo |
| 2 | `02_label_censoring` | ¿Drift o etiquetas que aún no maduran? |
| 3 | `03_drift_monitoring` | Lo que el monitoreo de entradas (PSI) ve y lo que no (drift **sintético**) |
| 4 | `04_calibration` | Calibrar las probabilidades con isotónica suavizada |
| 5 | `05_compliance_audit` | Auditoría de proxies y SHAP (atributos protegidos **sintéticos**) |
| 6 | `06_serving_api` | Del notebook a un servicio (FastAPI) |
| 7 | `07_production_monitoring` | Monitorear el servicio (escenarios **sintéticos**) |

Horario y objetivos de aprendizaje: [docs/AGENDA.md](docs/AGENDA.md). Hallazgos: [REPORT.md](REPORT.md).

> **Material educativo.** El contenido de compliance no es asesoría legal.

## Datos
[Lending Club "granting model" dataset](https://zenodo.org/records/11295916) (Zenodo, CC-BY-4.0, 1,35 M de préstamos resueltos, 2007–2018, 167 MB):
un subconjunto limpio, a nivel de solicitud, de los datos públicos de Lending Club. No se usa ningún dato de clientes ni de empresas.

Los atributos protegidos (`synth_group`, `synth_age`) y el drift de los bloques 3 y 7 son **sintéticos**: están fabricados y etiquetados como tales en el código, los CSV y las figuras.

## Ejecutar
Un solo comando (requiere [uv](https://docs.astral.sh/uv/)):

```bash
make setup baseline
```

- **Devcontainer:** abre la carpeta en VS Code y elige "Reopen in Container" (ejecuta `make setup`); luego `make baseline`.
- **Colab:** cada cuaderno de `notebooks/` clona el repositorio e instala lo necesario en su primera celda. Ábrelo y ejecútalo completo.
- **¿Sin red?** `scripts/download_data.py` falla de forma explícita e indica qué archivo debes dejar en `data/raw/LC_loans_granting_model_dataset.csv` (se verifica el md5).

Salidas de `make baseline`: `reports/auc_by_quarter.csv`, `reports/psi.csv`, `reports/summary.json`, `reports/figures/*.png`.

## Archivo original (solo para `make censoring` y `make synthetic`)
Kaggle exige iniciar sesión, así que este paso es manual: descarga `archive.zip` de
<https://www.kaggle.com/datasets/wordsforthewise/lending-club> y extrae `accepted_2007_to_2018Q4.csv.gz` en
`data/raw/lc_original/`. Después ejecuta `make censoring synthetic`.

Los asistentes **no necesitan** cuenta de Kaggle: el bloque 2 usa una tabla agregada (`notebooks/assets/censoring_36m.csv`).

## Comandos
| Comando | Qué hace |
|---|---|
| `make setup` | instala dependencias y descarga los datos |
| `make baseline` | entrena los modelos base con split temporal y escribe `reports/` |
| `make censoring` | datos reales: muestra que el salto de impago de 2016 es censura de etiquetas y evalúa solo cohortes maduras |
| `make synthetic` | inyecta drift **sintético** para demostrar las herramientas de monitoreo (no es un hallazgo real) |
| `make compliance` | auditoría con atributos protegidos **sintéticos**: prueba de proxy, razón de impacto adverso, precisión por grupo y costo de quitar proxies. Usa el archivo de Kaggle si existe y, si no, el de Zenodo. Los parámetros se pueden mover desde la línea de comandos; laboratorio en [docs/EXERCISE_compliance.md](docs/EXERCISE_compliance.md) |
| `make model` | entrena y guarda el modelo que se sirve |
| `make serve` | sirve el modelo en <http://localhost:8000/docs> |
| `make slides` | sirve las diapositivas en <http://localhost:8123> |
| `make test` | ejecuta las pruebas |

## Servir el modelo
```bash
make model serve    # luego abre http://localhost:8000/docs
```
| Endpoint | Para qué sirve |
|---|---|
| `GET /health` | disponibilidad y versión del modelo |
| `GET /model` | ventana de entrenamiento, variables, tasa base, AUC de referencia |
| `POST /predict` | califica una solicitud y devuelve un `request_id` |
| `POST /predict/batch` | califica hasta 1000 solicitudes |
| `POST /explain` | contribución de cada variable (describe el modelo; no es un aviso legal de acción adversa) |
| `POST /outcomes` | reporta lo que pasó después: `{"outcomes": [{"request_id": "...", "default": 0}]}` |
| `GET /monitoring` | PSI sobre las entradas registradas; calibración y AUC cuando llegan 200 o más resultados |

Las predicciones y los resultados se registran en `artifacts/` (ignorado por git). Vuelve a ejecutar `make model` después de actualizar el repositorio. Solo para el taller: sin autenticación ni límite de uso.

## Diapositivas
```bash
make slides    # luego abre http://localhost:8123 (tecla S para las notas del orador)
```
También puedes abrir `slides/index.html` directamente. Edición y exportación a PDF: [slides/README.md](slides/README.md).

## Estructura
```
scripts/download_data.py   descarga y verificación de checksum
src/beyond_the_notebook/   data, baseline, drift (PSI), censoring, synthetic*, compliance, serving, monitoring, explain
notebooks/                 un cuaderno resuelto por bloque (explicaciones en español, código en inglés)
slides/                    presentación reveal.js (en español), funciona sin conexión
docs/                      agenda, laboratorio de compliance, preguntas abiertas
tests/                     pruebas unitarias (PSI, inyección sintética, atributos sintéticos, API, SHAP)
```

## Nota sobre el idioma
Los cuadernos (texto), las diapositivas y este README están en español. El código, los comentarios y los nombres están en inglés.
