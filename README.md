# GCM-SCS-GRADEX-CALIB

**Calibración del Curve Number SCS/HEC-HMS mediante el criterio de igualdad de pendientes GRADEX**

*Bootstrap, análisis de sensibilidad, diagnósticos de influencia y flujo de refinamiento automatizado para cuencas con escasez de datos*

---

## Descripción

`gcm_scs_gradex_calib` v1.0.0 es un módulo R de código abierto que calibra el parámetro Curve Number (CN) del modelo SCS/HEC-HMS utilizando el criterio de igualdad de pendientes del método GRADEX (Guillot & Duband, 1967), formalizado por Naghettini (1995). El módulo se integra directamente con [GRADEX-DUAL v1.0](https://github.com/MauricioVictoriaN/GRADEX-DUAL) ([DOI: 10.31224/6945](https://doi.org/10.31224/6945)), del cual obtiene el GRADEX de precipitación α_P y su rango de incertidumbre.

El criterio de igualdad de pendientes establece que, en el límite de saturación del suelo (CN → 100), la distribución de caudales máximos anuales hereda la asíntota de Gumbel de la distribución de precipitación:

```
α_Q(CN*) = α_P
```

El módulo determina el CN* que minimiza el error relativo entre el GRADEX de escorrentía simulado por HEC-HMS y el GRADEX de precipitación estimado por GRADEX-DUAL.

---

## Manuscrito científico

> **GRADEX-based Curve Number calibration for HEC-HMS: an open-source R framework with bootstrap uncertainty and influence diagnostics**
>
> *Statistical validation, uncertainty quantification, and automated HEC-HMS refinement for data-scarce and ungauged catchments*
>
> Victoria Niño, M.J. (2026). Preprint disponible en [engrXiv](https://engrxiv.org/).

---

## Características principales

| Componente | Descripción |
|---|---|
| **Optimización CN*** | Búsqueda en grilla discreta + refinamiento continuo mediante spline cúbico natural y minimización de Brent |
| **Validación estadística** | Regresión OLS de linealidad Gumbel (R² ≥ 0.95), test de Shapiro-Wilk (normalidad), test de Durbin-Watson (autocorrelación) |
| **LOO-CV** | Validación cruzada Leave-One-Out para estabilidad de CN* (criterio: SD < 2.0) |
| **Bootstrap** | Incertidumbre de CN* mediante bootstrap no paramétrico (n = 2 000 réplicas), con IC 95% empírico |
| **Análisis de sensibilidad** | Barrido de perturbaciones de α_P (±30%, paso 5%) con cálculo de elasticidad local |
| **Diagnósticos de influencia** | Índice de influencia LOO por simulación HEC-HMS; identifica simulaciones altamente influyentes (I > 0.5) |
| **Refinamiento HEC-HMS** | Cuando E > 5%, genera automáticamente un archivo CSV con el rango de CN recomendado y las simulaciones nuevas requeridas |
| **Guards de robustez** | G1: CN* ∈ [1, 100]; G2: alerta si CN* continuo se desvía > 2×ΔCN del discreto; G3: detección de curva de error plana |

---

## Requisitos

| Componente | Versión mínima |
|---|---|
| R | ≥ 4.1.0 (operador pipe nativo `\|>`) |
| readxl | ≥ 1.4.0 |
| writexl | ≥ 1.4.0 |
| ggplot2 | ≥ 3.4.0 |
| lmtest | ≥ 0.9.40 |
| patchwork | ≥ 1.1.0 |
| scales | ≥ 1.2.0 |
| boot | ≥ 1.3.28 |

> **Nota:** `writexl` no requiere runtime de Java, a diferencia de otros paquetes de escritura Excel en R.

---

## Instalación

```r
# Instalar dependencias (solo la primera vez)
install.packages(c("readxl", "writexl", "ggplot2", "lmtest",
                   "patchwork", "scales", "boot"))

# Clonar el repositorio
# git clone https://github.com/MauricioVictoriaN/GCM-SCS-GRADEX-CALIB.git
```

---

## Uso rápido

### 1. Configurar parámetros (Sección 1 del script)

Editar las siguientes variables en `gcm_scs_gradex_calib.R`:

```r
BASE_PATH         <- "D:/R/Regionalizacion_Gradex"
INPUT_GRADEX_FILE <- file.path(BASE_PATH, "resultados_gradex_completos.xlsx")
INPUT_HEC_FILE    <- file.path(BASE_PATH, "results_hec_hms.csv")
CATCHMENT_NAME    <- "Mi Cuenca"
CN_MIN            <- 50
CN_MAX            <- 95
CN_STEP           <- 5.0
```

### 2. Preparar el archivo de simulaciones HEC-HMS

El archivo `results_hec_hms.csv` debe tener tres columnas:

| CN | Q10_mm | Q100_mm |
|---|---|---|
| 50 | 3.0 | 16.0 |
| 55 | 8.0 | 28.0 |
| ... | ... | ... |

Si el archivo no existe, el script genera una plantilla vacía automáticamente.

### 3. Ejecutar

```r
source("gcm_scs_gradex_calib.R")
```

### 4. Modo de prueba (sin datos externos)

Para verificar la instalación y explorar todas las salidas diagnósticas sin necesidad de archivos HEC-HMS:

```r
# En la Sección 12 del script, cambiar:
use_example = TRUE    # genera datos sintéticos internamente
```

La función `example_hec_data()` genera un dataset HEC-HMS completamente sintético que ejercita todas las capacidades del pipeline, incluyendo alertas de error, el workflow de refinamiento y los diagnósticos de influencia.

---

## Archivos de salida

Todos los archivos se generan en el subdirectorio `calibration_results/`:

| Archivo | Descripción |
|---|---|
| `diagnostic_gumbel_linearity.png` | Diagnóstico OLS de linealidad Gumbel con envolvente de confianza al 95% |
| `cn_calibration_gradex.png` | Figura de 5 paneles: α_Q vs α_P, error relativo, escenarios GRADEX, LOO-CV, bootstrap |
| `cn_sensitivity_gradex.png` | Figura de 2 paneles: sensibilidad CN* vs α_P y elasticidad local |
| `cn_calibration_gradex.xlsx` | Libro Excel de 6 hojas: Summary, Results, LOO_CV, Bootstrap, Influence_Analysis, Refinement |
| `calibration_results.csv` | Tabla completa de calibración (CN, α_Q, E) |
| `influential_simulations.csv` | Índice de influencia LOO por simulación |
| `hec_refinement_template.csv` | Plantilla de trabajo HEC-HMS (condicional: solo si E > 5%) |
| `calibration_report.txt` | Informe técnico estructurado en texto plano |

---

## Estructura del módulo

El script está organizado en 13 secciones lógicas:

| Sección | Contenido |
|---|---|
| 1 | Configuración de usuario |
| 2 | Carga de paquetes |
| 3 | Constantes matemáticas y funciones núcleo |
| 4 | Lectura de resultados GRADEX-DUAL |
| 5 | Gestión de datos HEC-HMS |
| 6 | Calibración del Curve Number |
| 7 | Validación de supuestos estadísticos |
| 8 | LOO-CV de estabilidad |
| 8b | Incertidumbre bootstrap |
| 8c | Sensibilidad de CN* al GRADEX de precipitación |
| 8d | Detección de simulaciones influyentes |
| 8e | Recomendación de refinamiento HEC-HMS |
| 9a | Figura de sensibilidad |
| 10 | Exportación a Excel |
| 11 | Informe técnico |
| 12 | Pipeline de ejecución |
| 13 | Resumen final en consola |

---

## Funciones públicas

| Función | Propósito |
|---|---|
| `gumbel_variate(T)` | Variante reducida de Gumbel y(T) |
| `runoff_gradex(q10, q100, dy)` | GRADEX de escorrentía α_Q (pendiente de la cuerda) |
| `calib_relative_error(aq, ap)` | Error relativo de calibración E |
| `read_gradex_dual(path)` | Lectura de α_P desde el libro GRADEX-DUAL v1.0 |
| `generate_hec_template(...)` | Genera plantilla CSV vacía para simulaciones HEC-HMS |
| `example_hec_data(...)` | Genera dataset HEC-HMS sintético; se invoca via `load_hec_simulations(use_example = TRUE)` |
| `load_hec_simulations(path, ...)` | Carga, valida y verifica consistencia de paso en el archivo HEC-HMS |
| `calibrate_cn(sim_df, alpha_p)` | Búsqueda en grilla + spline/Brent para CN* con guards G1–G3 |
| `validate_gumbel_assumptions()` | R² OLS, Shapiro-Wilk, Durbin-Watson, Pearson r informativo |
| `loo_cn_stability()` | Estabilidad LOO-CV de CN* |
| `bootstrap_cn_uncertainty()` | IC bootstrap (n = 2 000) |
| `cn_sensitivity_to_gradex()` | Barrido de sensibilidad CN* y elasticidad local |
| `identify_influential_simulations()` | Índice de influencia LOO por simulación |
| `recommend_hec_refinement()` | Rango de refinamiento y lista de trabajo HEC-HMS |
| `plot_gumbel_linearity()` | Figura diagnóstica OLS |
| `plot_cn_calibration()` | Figura de calibración de 5 paneles |
| `plot_cn_sensitivity()` | Figura de sensibilidad y elasticidad |
| `export_results_xlsx()` | Libro Excel de 6 hojas |
| `generate_technical_report()` | Informe técnico en texto plano |

---

## Integración con GRADEX-DUAL

```
GRADEX-DUAL v1.0                          gcm_scs_gradex_calib v1.0.0
┌──────────────────────┐                   ┌──────────────────────────────┐
│  Datos pluviométricos│                   │  Simulaciones HEC-HMS       │
│  regionales          │                   │  (Q10, Q100 para cada CN)   │
│         ↓            │                   │           ↓                 │
│  Análisis regional   │                   │  Búsqueda en grilla + Brent │
│  L-moments           │    α_P ± 30%     │           ↓                 │
│         ↓            │ ───────────────→  │  CN* = argmin |α_Q - α_P|   │
│  α_P (GRADEX precip.)│                   │           ↓                 │
│  Rango sensibilidad  │                   │  Validación estadística     │
│         ↓            │                   │  Bootstrap + LOO-CV         │
│  resultados_gradex_  │                   │  Sensibilidad + Influencia  │
│  completos.xlsx      │                   │           ↓                 │
└──────────────────────┘                   │  CN* recomendado para       │
                                           │  HEC-HMS ± rango            │
  DOI: 10.31224/6945                       └──────────────────────────────┘
```

---

## Referencias principales

- Guillot, P. & Duband, D. (1967). La méthode du Gradex pour le calcul de la probabilité des crues à partir des pluies. *Dixièmes Journées de l'Hydraulique*, Rapport I.7. [Persée](https://www.persee.fr/doc/jhydr_0000-0001_1969_act_10_1_3763).
- Naghettini, M. (1995). O gradiente de chuvas intensas como parâmetro de projeto de obras hidráulicas. *XI Simpósio Brasileiro de Recursos Hídricos*, Recife.
- Victoria Niño, M.J. (2025). GRADEX-DUAL v1.0. *engrXiv*. [DOI: 10.31224/6945](https://doi.org/10.31224/6945). Código: [GitHub](https://github.com/MauricioVictoriaN/GRADEX-DUAL).
- Efron, B. & Tibshirani, R.J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall. [DOI: 10.1201/9780429246593](https://doi.org/10.1201/9780429246593).
- Stedinger, J.R., Vogel, R.M. & Foufoula-Georgiou, E. (1993). Frequency analysis of extreme events. In: Maidment (ed.), *Handbook of Hydrology*, Ch. 18. McGraw-Hill.
- SCS (1972). *National Engineering Handbook, Section 4: Hydrology*. USDA.

---

## Autor

**Mauricio Javier Victoria Niño**
Investigador Independiente · Cali, Colombia
[hidratecsa@gmail.com](mailto:hidratecsa@gmail.com) · ORCID: [0009-0003-4328-5691](https://orcid.org/0009-0003-4328-5691)

---

## Licencia

Este proyecto está licenciado bajo [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Usted es libre de compartir y adaptar el material con la condición de dar crédito adecuado al autor, proporcionar un enlace a la licencia e indicar si se realizaron cambios.

---

## Citar este trabajo

```bibtex
@article{victorianino2026gcm,
  author    = {Victoria Ni{\~n}o, Mauricio Javier},
  title     = {{GRADEX-based Curve Number calibration for HEC-HMS:
               an open-source R framework with bootstrap uncertainty
               and influence diagnostics}},
  year      = {2026},
  journal   = {engrXiv preprint},
  url       = {https://github.com/MauricioVictoriaN/GCM-SCS-GRADEX-CALIB},
  note      = {R script v1.0.0, CC BY 4.0}
}
```
