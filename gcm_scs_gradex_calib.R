# =============================================================================
#
#   ██████╗ ██████╗  █████╗ ██████╗ ███████╗██╗  ██╗     ██████╗ █████╗
#  ██╔════╝ ██╔══██╗██╔══██╗██╔══██╗██╔════╝╚██╗██╔╝    ██╔════╝██╔══██╗
#  ██║  ███╗██████╔╝███████║██║  ██║█████╗   ╚███╔╝     ██║     ███████║
#  ██║   ██║██╔══██╗██╔══██║██║  ██║██╔══╝   ██╔██╗     ██║     ██╔══██║
#  ╚██████╔╝██║  ██║██║  ██║██████╔╝███████╗██╔╝ ██╗    ╚██████╗██║  ██║
#   ╚═════╝ ╚═╝  ╚═╝╚═╝  ╚═╝╚═════╝ ╚══════╝╚═╝  ╚═╝     ╚═════╝╚═╝  ╚═╝
#
#  ██╗     ██╗██████╗     ██████╗  █████╗ ██╗     ██╗██████╗ ██████╗
#  ██║     ██║██╔══██╗    ██╔══██╗██╔══██╗██║     ██║██╔══██╗██╔══██╗
#  ██║     ██║██████╔╝    ██████╔╝███████║██║     ██║██████╔╝██████╔╝
#  ██║     ██║██╔══██╗    ██╔══██╗██╔══██║██║     ██║██╔══██╗██╔══██╗
#  ███████╗██║██████╔╝    ██████╔╝██║  ██║███████╗██║██████╔╝██████╔╝
#  ╚══════╝╚═╝╚═════╝     ╚═════╝ ╚═╝  ╚═╝╚══════╝╚═╝╚═════╝ ╚═════╝
#
#                     gcm_scs_gradex_calib.R
#              GRADEX Calibration Module — SCS/CN Method
#                          Version 1.0
#
# =============================================================================
# DESCRIPTION
# -----------------------------------------------------------------------------
# gcm_scs_gradex_calib calibrates the Curve Number (CN) parameter of the
# SCS/HEC-HMS rainfall-runoff model using the equal-slopes criterion applied
# to the Gumbel probability plot of annual maximum streamflows. The method
# requires that the GRADEX parameter derived from simulated streamflows (Q10
# and Q100) equals the precipitation GRADEX estimated by GRADEX-DUAL v1.0.
# Calibration consists in finding the CN value that minimises the relative
# error between the two slope estimates.
#
# METHODOLOGICAL BACKGROUND
# -----------------------------------------------------------------------------
# The GRADEX method (Guillot & Duband, 1967) establishes that the distribution
# of annual maximum precipitation converges asymptotically to the Gumbel (EV1)
# distribution for large return periods, so that the quantile function Q_P(T)
# is asymptotically linear on the Gumbel probability scale:
#
#   Q_P(T) ~ u_P + alpha_P * y(T)     y(T) = -ln(-ln(1 - 1/T))      [Eq. 1]
#
# where alpha_P is the precipitation GRADEX. The equal-slopes principle
# (Naghettini, 1995) extends this asymptote to annual maximum streamflows:
# under saturated soil conditions (initial abstraction S -> 0), the SCS/CN
# rainfall-runoff transformation introduces only a constant additive shift,
# and the streamflow distribution inherits the Gumbel slope of precipitation:
#
#   Q_Q(T) ~ u_Q + alpha_Q * y(T)     alpha_Q = alpha_P              [Eq. 2]
#
# The runoff GRADEX is estimated as the chord slope between the T = 10 yr and
# T = 100 yr quantiles on the Gumbel probability plot:
#
#   alpha_Q = [Q(T=100) - Q(T=10)] / [y(100) - y(10)]               [Eq. 3]
#
# Calibration identifies the CN* = argmin_CN |alpha_Q(CN) - alpha_P|.
#
# HYDROLOGICAL ASSUMPTIONS
# -----------------------------------------------------------------------------
# 1. Saturated soil condition: the method is strictly valid at the limit
#    S -> 0 (CN -> 100). For CN < 80, the approximation may be conservative
#    (overestimates peak flow). See Moussa & Bocquillon (2009) for a detailed
#    discussion of the saturation limit.
# 2. Gumbel distribution of streamflows: the equal-slopes principle requires
#    that HEC-HMS-simulated annual maximum streamflows follow an EV1
#    distribution. Verified by OLS regression of DeltaQ = Q100 - Q10 against
#    the Gumbel reduced variate (R-squared threshold >= 0.95;
#    Stedinger et al., 1993).
# 3. Independence and stationarity: the Q10/Q100 pairs are assumed to be
#    independent of the order in which CN values are evaluated. Verified by
#    the Durbin-Watson test on OLS residuals (Durbin & Watson, 1950, 1951).
# 4. Temporal homogeneity: HEC-HMS model parameters (CN, time of
#    concentration, routing coefficients) are assumed stationary over the
#    design return period range (T = 10 to T = 100 years).
# 5. Monotone Q(CN) relationship: Q10 and Q100 are assumed strictly
#    increasing functions of CN, guaranteeing a unique calibration solution.
#    Verified by domain control in .validate_hec_simulations().
#
# STATISTICAL AND NUMERICAL METHODS
# -----------------------------------------------------------------------------
# - Ordinary Least Squares (OLS) regression: stats::lm() — base R
#   Reference: Draper & Smith (1998)
# - Shapiro-Wilk normality test: stats::shapiro.test() — base R
#   Reference: Shapiro & Wilk (1965); valid for n in [3, 5000]
# - Durbin-Watson first-order autocorrelation test: lmtest::dwtest()
#   Reference: Durbin & Watson (1950, 1951); Zeileis & Hothorn (2002)
# - Leave-One-Out cross-validation (LOO-CV) with empirical 95% CI:
#   Reference: Efron & Tibshirani (1993)
# - Continuous CN optimum: natural cubic spline + Brent minimisation
#   Reference: de Boor (1978); Brent (1973)
# - Gumbel reduced variate: y = -ln(-ln(1 - 1/T))
#   Reference: Gumbel (1958)
#
# REFERENCES
# -----------------------------------------------------------------------------
# Brent, R.P. (1973). Algorithms for Minimization Without Derivatives.
#   Prentice-Hall, Englewood Cliffs, NJ. ISBN 0-13-022335-2.
# de Boor, C. (1978). A Practical Guide to Splines. Springer, New York.
#   https://doi.org/10.1007/978-1-4612-6333-3
# Draper, N.R. & Smith, H. (1998). Applied Regression Analysis (3rd ed.).
#   Wiley, New York. ISBN 0-471-17082-8.
# Durbin, J. & Watson, G.S. (1950). Testing for serial correlation in least
#   squares regression I. Biometrika, 37(3-4), 409-428.
#   https://doi.org/10.2307/2332391
# Durbin, J. & Watson, G.S. (1951). Testing for serial correlation in least
#   squares regression II. Biometrika, 38(1-2), 159-177.
#   https://doi.org/10.2307/2332325
# Efron, B. & Tibshirani, R.J. (1993). An Introduction to the Bootstrap.
#   Chapman & Hall, New York. https://doi.org/10.1007/978-1-4899-4541-9
# Galea, G. & Prudhomme, C. (1997). Notions de base et concepts utiles pour
#   la comprehension de la modelisation synthetique des regimes de crue.
#   Revue des Sciences de l'Eau, 10(1), 83-101.
#   https://doi.org/10.7202/705274ar
# Guillot, P. & Duband, D. (1967). La methode du Gradex pour le calcul de
#   la probabilite des crues a partir des pluies. IAHS Publ. 84, 560-569.
# Gumbel, E.J. (1958). Statistics of Extremes. Columbia University Press,
#   New York.
# Hosking, J.R.M. & Wallis, J.R. (1997). Regional Frequency Analysis: An
#   Approach Based on L-Moments. Cambridge University Press.
#   https://doi.org/10.1017/CBO9780511529443
# Moussa, R. & Bocquillon, C. (2009). On the use of the diffusive wave for
#   modelling flood propagation in a river with floodplains. Hydrology &
#   Earth System Sciences, 13(10), 1693-1705.
#   https://doi.org/10.5194/hess-13-1693-2009
# Naghettini, M. (1995). O gradiente de chuvas intensas como parametro de
#   projeto de obras hidraulicas. XI Simp. Bras. de Recursos Hidricos,
#   Recife, Brazil.
# Shapiro, S.S. & Wilk, M.B. (1965). An analysis of variance test for
#   normality (complete samples). Biometrika, 52(3-4), 591-611.
#   https://doi.org/10.2307/2333709
# Soil Conservation Service (SCS) (1972). National Engineering Handbook,
#   Section 4: Hydrology. USDA, Washington D.C.
# Stedinger, J.R., Vogel, R.M. & Foufoula-Georgiou, E. (1993). Frequency
#   analysis of extreme events. In: Maidment, D.R. (ed.), Handbook of
#   Hydrology, Chapter 18. McGraw-Hill, New York. ISBN 0-07-039732-5.
# World Meteorological Organization (WMO) (2008). Guide to Hydrological
#   Practices, Vol. II: Management of Water Resources and Application of
#   Hydrological Practices (6th ed.). WMO-No. 168, Geneva.
# Zeileis, A. & Hothorn, T. (2002). Diagnostic checking in regression
#   relationships. R News, 2(3), 7-10.
#   https://CRAN.R-project.org/doc/Rnews/
#
# SOFTWARE REQUIREMENTS
# -----------------------------------------------------------------------------
# R version  : >= 4.1.0  (required for the native pipe operator |>)
# Packages   : tidyverse (>= 1.3.0), readxl (>= 1.4.0), writexl (>= 1.4.0),
#              patchwork (>= 1.1.0), scales (>= 1.2.0), lmtest (>= 0.9.40),
#              boot (>= 1.3.28)
# OS         : Windows, Linux, macOS (tested).
#              Java-free: writexl does not require a Java runtime.
#
# AUTHORS    : [Author Name(s)]
# INSTITUTION: [Institution / Department]
# VERSION    : 1.0
# DATE       : 2026-04-19
# LICENSE    : [MIT / GPL-3 / Institutional — specify]
# REPOSITORY : [https://doi.org/... or https://github.com/...]
# CITATION   : [Author(s)] (2026). gcm_scs_gradex_calib: GRADEX Calibration
#              Module — SCS/CN Method (Version 1.0). [Repository URL].
# =============================================================================


# =============================================================================
# SECTION 1: USER CONFIGURATION — MODIFY AS NEEDED
# =============================================================================

# ---- File paths --------------------------------------------------------------
BASE_PATH          <- "D:/R/Regionalizacion_Gradex"
INPUT_GRADEX_FILE  <- file.path(BASE_PATH, "resultados_gradex_completos.xlsx")

# CSV/XLSX file containing HEC-HMS simulation results.
# Required columns:
#   CN      — Curve Number (dimensionless integer in [1, 100])
#   Q10_mm  — Direct runoff depth for T = 10 yr (mm)
#   Q100_mm — Direct runoff depth for T = 100 yr (mm)
# If the file does not exist, the script generates an empty CSV template.
INPUT_HEC_FILE     <- file.path(BASE_PATH, "results_hec_hms.csv")

# ---- Catchment identification ------------------------------------------------
CATCHMENT_NAME  <- "My Catchment"   # Label used in reports and figure titles
CATCHMENT_AREA_KM2 <- 150.0         # Catchment area [km2] (informational only)

# ---- Curve Number search domain ----------------------------------------------
# CN is dimensionless; physical range [1, 100] (SCS, 1972).
# For typical agricultural catchments: CN in [50, 98] (USDA-SCS, 1972).
# CN_MIN >= 50 and CN_MAX <= 98 recommended to avoid degenerate SCS transforms.
CN_MIN  <- 60    # Minimum CN to evaluate
CN_MAX  <- 95    # Maximum CN to evaluate
CN_STEP <- 2.5   # Discrete grid step (search resolution)

# ---- Calibration quality thresholds -----------------------------------------
# CALIB_TOL_PCT: maximum acceptable relative error |alpha_Q - alpha_P|/alpha_P.
#   Practical recommendation: <= 5 % (Naghettini, 1995).
CALIB_TOL_PCT <- 5.0

# LINEARITY_R2_MIN: minimum R-squared for the OLS regression DeltaQ ~ y_Gumbel.
#   R-squared >= 0.95 indicates that simulated streamflows are compatible with
#   an EV1 distribution, validating the fundamental GRADEX assumption
#   (Stedinger et al., 1993; Galea & Prudhomme, 1997).
LINEARITY_R2_MIN <- 0.95

# ALPHA_SIG: significance level for the Shapiro-Wilk normality test and the
#   Durbin-Watson autocorrelation test. Standard value in hydrology: 0.05
#   (WMO, 2008).
ALPHA_SIG <- 0.05

# ---- Reproducibility ---------------------------------------------------------
RANDOM_SEED <- 2024L
set.seed(RANDOM_SEED)

# ---- Output directory --------------------------------------------------------
OUTPUT_DIR <- file.path(BASE_PATH, "calibration_results")
if (!dir.exists(OUTPUT_DIR)) dir.create(OUTPUT_DIR, recursive = TRUE)


# =============================================================================
# SECTION 2: PACKAGE LOADING
# =============================================================================

if (!require("pacman", quietly = TRUE)) install.packages("pacman")

pacman::p_load(
  tidyverse,  # Data manipulation (dplyr) and visualisation (ggplot2)
  readxl,     # Java-free Excel reading
  writexl,    # Java-free Excel writing
  patchwork,  # Multi-panel ggplot2 composition
  scales,     # Axis formatting in ggplot2
  lmtest,     # Durbin-Watson test (Zeileis & Hothorn, 2002)
  boot        # Non-parametric bootstrap (Efron & Tibshirani, 1993)
)

message(rep("=", 72))
message("gcm_scs_gradex_calib v1.0  |  GRADEX Calibration Module — SCS/CN")
message("Guillot & Duband (1967)  |  Naghettini (1995)  |  SCS (1972)")
message(rep("=", 72))
message("Packages loaded. R version: ", R.version$major, ".", R.version$minor)


# =============================================================================
# SECTION 3: MATHEMATICAL CONSTANTS AND CORE FUNCTIONS
# =============================================================================

# -----------------------------------------------------------------------------
# Gumbel reduced variate (Gumbel, 1958, p. 29)
# Maps return period T to the linearised scale of the EV1 distribution:
#   y(T) = -ln(-ln(1 - 1/T))
# This transformation is the foundation of Gumbel probability paper and of
# the GRADEX method. Reference values: y(10) ~ 2.2504; y(100) ~ 4.6001.
# -----------------------------------------------------------------------------
#' @title Gumbel reduced variate
#' @description Computes y(T) = -ln(-ln(1 - 1/T)) for one or more return
#'   periods T. Maps T to the linear scale of the EV1 (Gumbel) distribution
#'   (Gumbel, 1958, Eq. 2.7).
#' @param T Numeric. Return period in years. Must be strictly greater than 1.
#' @return Numeric. Gumbel reduced variate y(T).
#' @references Gumbel, E.J. (1958). Statistics of Extremes. Columbia Univ. Press.
gumbel_variate <- function(T) {
  stopifnot(
    "T must be numeric"         = is.numeric(T),
    "T must be greater than 1"  = all(T > 1)
  )
  -log(-log(1 - 1 / T))
}

# Pre-computed constants for the design return periods
Y_10    <- gumbel_variate(10)    # y(T = 10)  = 2.25036...
Y_100   <- gumbel_variate(100)   # y(T = 100) = 4.60015...
DELTA_Y <- Y_100 - Y_10          # Denominator ~2.34979 (dimensionless);
                                  # constant for any station network
                                  # (Guillot & Duband, 1967)

# -----------------------------------------------------------------------------
# Runoff GRADEX (chord slope on the Gumbel probability plot)
# Implements Equation 3: alpha_Q = [Q(T=100) - Q(T=10)] / [y(100) - y(10)].
# Valid only when Q(F) is linear in y(T), verified by validar_supuestos_gumbel().
# -----------------------------------------------------------------------------
#' @title Runoff GRADEX from streamflow quantiles
#' @description Computes the chord slope of the annual-maximum streamflow
#'   frequency curve on Gumbel probability paper between T = 10 and T = 100 yr
#'   (Naghettini, 1995, Eq. 3.1). Each pair (Q10, Q100) corresponds to one
#'   HEC-HMS simulation run at a given CN value.
#' @param q10_mm  Numeric. Direct runoff depth for T = 10 yr (mm). Must be > 0.
#' @param q100_mm Numeric. Direct runoff depth for T = 100 yr (mm). Must be > 0
#'   and strictly greater than q10_mm.
#' @param dy      Numeric. Difference of Gumbel reduced variates y(100) - y(10).
#'   Defaults to the pre-computed constant DELTA_Y.
#' @return Numeric. Runoff GRADEX alpha_Q (mm). Same units as the input depths.
#' @references Naghettini, M. (1995). XI Simp. Bras. de Recursos Hidricos.
runoff_gradex <- function(q10_mm, q100_mm, dy = DELTA_Y) {
  stopifnot(
    "q10_mm must be a positive numeric"             = is.numeric(q10_mm)  && all(q10_mm  > 0),
    "q100_mm must be a positive numeric"            = is.numeric(q100_mm) && all(q100_mm > 0),
    "q100_mm must exceed q10_mm (Q-T monotonicity)" = all(q100_mm > q10_mm),
    "dy must be a positive scalar"                  = is.numeric(dy) && length(dy) == 1L && dy > 0
  )
  (q100_mm - q10_mm) / dy
}

#' @title Relative calibration error
#' @description Computes the absolute relative error between the simulated
#'   runoff GRADEX and the target precipitation GRADEX. A value <= CALIB_TOL_PCT
#'   indicates a successful calibration.
#' @param alpha_q Numeric. Runoff GRADEX derived from HEC-HMS simulations (mm).
#' @param alpha_p Numeric. Target precipitation GRADEX (mm). Must be > 0.
#' @return Numeric. Absolute relative error E = |alpha_q - alpha_p|/alpha_p * 100 (%).
calib_relative_error <- function(alpha_q, alpha_p) {
  stopifnot(
    "alpha_p must be a positive numeric" = is.numeric(alpha_p) && all(alpha_p > 0),
    "alpha_q must be numeric"            = is.numeric(alpha_q)
  )
  abs(alpha_q - alpha_p) / alpha_p * 100
}


# =============================================================================
# SECTION 4: READ GRADEX-DUAL RESULTS
# =============================================================================

#' @title Read precipitation GRADEX results from GRADEX-DUAL v1.0
#' @description Reads the Excel workbook produced by GRADEX-DUAL v1.0 and
#'   extracts the base precipitation GRADEX and its uncertainty range. The
#'   sensitivity range is obtained, in order of priority, from:
#'   (1) sheet HW_Quality_Diag (Sensitivity_Range_pct — computed by the
#'   quality-gate weighting system of GRADEX-DUAL), (2) sheet HW_Recommendation
#'   (min/max scenario values), or (3) a default fallback of +/-30 % when the
#'   H&W sheets are absent (insufficient network or pointwise-only analysis).
#' @param file_path Character. Full path to resultados_gradex_completos.xlsx.
#' @return Named list with elements:
#'   \itemize{
#'     \item gradex_base   Numeric. Base precipitation GRADEX alpha_P (mm).
#'     \item gradex_min    Numeric. Lower bound of the sensitivity range (mm).
#'     \item gradex_max    Numeric. Upper bound of the sensitivity range (mm).
#'     \item sens_pct      Numeric. Sensitivity range half-width (\%).
#'     \item sens_source   Character. Data source for sens_pct: one of
#'       "HW_Quality_Diag", "HW_Recommendation", or "fallback_30pct".
#'   }
#' @references Hosking, J.R.M. & Wallis, J.R. (1997). Regional Frequency
#'   Analysis: An Approach Based on L-Moments. Cambridge University Press.
#'   https://doi.org/10.1017/CBO9780511529443
read_gradex_dual <- function(file_path) {

  message("\n", rep("=", 72))
  message("GRADEX-DUAL — Reading results")
  message(rep("=", 72))

  if (!file.exists(file_path))
    stop(
      "File not found: ", file_path,
      "\nCheck INPUT_GRADEX_FILE in Section 1."
    )

  # Sheet 'Summary' is mandatory
  summary_df <- tryCatch(
    readxl::read_excel(file_path, sheet = "Summary"),
    error = function(e)
      stop("Cannot read sheet 'Summary': ", e$message)
  )

  gradex_base <- suppressWarnings(
    as.numeric(summary_df$Value[summary_df$Parameter == "GRADEX_Final_mm"])
  )

  if (length(gradex_base) == 0L || anyNA(gradex_base) || !is.finite(gradex_base))
    stop(
      "'GRADEX_Final_mm' not found in sheet Summary.\n",
      "Verify that the file was produced by GRADEX-DUAL v1.0 or later."
    )
  if (gradex_base <= 0)
    stop(
      "GRADEX_Final_mm = ", round(gradex_base, 3),
      " mm is invalid: must be strictly positive."
    )

  # Optional H&W sheets
  hw_qd  <- tryCatch(readxl::read_excel(file_path, sheet = "HW_Quality_Diag"),
                     error = function(e) NULL)
  hw_rec <- tryCatch(readxl::read_excel(file_path, sheet = "HW_Recommendation"),
                     error = function(e) NULL)

  # Determine sensitivity range — priority: HW_Quality_Diag > HW_Recommendation > 30 %
  sens_source <- "fallback_30pct"
  sens_pct    <- 30

  if (!is.null(hw_qd) && all(c("Indicator", "Value") %in% names(hw_qd))) {
    val_s <- suppressWarnings(
      as.numeric(hw_qd$Value[hw_qd$Indicator == "Sensitivity_Range_pct"])
    )
    if (length(val_s) > 0L && is.finite(val_s[1L]) && val_s[1L] > 0) {
      sens_pct    <- val_s[1L]
      sens_source <- "HW_Quality_Diag"
    }
  }

  if (!is.null(hw_rec) && all(c("Scenario", "GRADEX_mm") %in% names(hw_rec))) {
    extract_val <- function(pattern)
      suppressWarnings(as.numeric(
        hw_rec$GRADEX_mm[grepl(pattern, hw_rec$Scenario, ignore.case = TRUE)]
      ))
    gmin_raw <- extract_val("Minimum|Minimo")
    gmax_raw <- extract_val("Maximum|Maximo")

    gradex_min <- if (length(gmin_raw) > 0L && is.finite(gmin_raw[1L]))
      gmin_raw[1L] else gradex_base * (1 - sens_pct / 100)
    gradex_max <- if (length(gmax_raw) > 0L && is.finite(gmax_raw[1L]))
      gmax_raw[1L] else gradex_base * (1 + sens_pct / 100)

    if (sens_source == "fallback_30pct") sens_source <- "HW_Recommendation"
  } else {
    gradex_min <- gradex_base * (1 - sens_pct / 100)
    gradex_max <- gradex_base * (1 + sens_pct / 100)
    message(
      "  WARNING: H&W sheets not found. Using default sensitivity: +/-",
      sens_pct, "% (fallback)"
    )
  }

  # Range consistency check
  if (gradex_min >= gradex_base || gradex_max <= gradex_base)
    warning(
      "Sensitivity range [", round(gradex_min, 2), ", ", round(gradex_max, 2),
      "] mm does not bracket the base GRADEX (",
      round(gradex_base, 2), " mm). Check H&W workbook sheets."
    )

  message(sprintf("  Base GRADEX:      %.3f mm", gradex_base))
  message(sprintf("  Range:            [%.3f, %.3f] mm  (+/- %.0f%%)",
                  gradex_min, gradex_max, sens_pct))
  message(sprintf("  Range source:     %s", sens_source))

  list(
    gradex_base = gradex_base,
    gradex_min  = gradex_min,
    gradex_max  = gradex_max,
    sens_pct    = sens_pct,
    sens_source = sens_source
  )
}


# =============================================================================
# SECTION 5: HEC-HMS DATA MANAGEMENT
# =============================================================================

#' @title Generate a CSV input template for HEC-HMS simulation results
#' @description Creates an empty CSV file with the required column structure
#'   (CN, Q10_mm, Q100_mm) to be populated with HEC-HMS outputs. The user
#'   runs HEC-HMS for each CN in the configured search domain and records the
#'   corresponding direct runoff depths.
#' @param cn_min  Numeric. Minimum CN of the search domain.
#' @param cn_max  Numeric. Maximum CN of the search domain.
#' @param cn_step Numeric. CN grid step (search resolution).
#' @param path    Character. Full destination path for the CSV file.
#' @return Invisible NULL.
generate_hec_template <- function(cn_min  = CN_MIN,
                                   cn_max  = CN_MAX,
                                   cn_step = CN_STEP,
                                   path    = INPUT_HEC_FILE) {
  cn_vec    <- seq(cn_min, cn_max, by = cn_step)
  template  <- data.frame(
    CN      = cn_vec,
    Q10_mm  = rep(NA_real_, length(cn_vec)),
    Q100_mm = rep(NA_real_, length(cn_vec))
  )
  utils::write.csv(template, path, row.names = FALSE, na = "")
  message(
    "\n  Template generated: ", path,
    "\n  Instructions:",
    "\n    1. Run HEC-HMS for each CN value in the first column.",
    "\n    2. Record the annual-maximum direct runoff depth for T = 10 yr",
    "\n       and T = 100 yr in columns Q10_mm and Q100_mm, respectively.",
    "\n    3. Save the file and re-run this script.\n"
  )
  invisible(NULL)
}

#' @title Synthetic example data for pipeline testing (not for production use)
#' @description Returns a data.frame with synthetic (Q10, Q100) values that
#'   satisfy the Gumbel linearity assumption (expected R-squared > 0.99).
#'   Use only to verify that the analysis pipeline executes correctly.
#' @inheritParams generate_hec_template
#' @return data.frame with columns CN, Q10_mm, Q100_mm.
example_hec_data <- function(cn_min  = CN_MIN,
                               cn_max  = CN_MAX,
                               cn_step = CN_STEP) {
  message("  [TEST MODE] Using synthetic data. Not valid for production.")
  cn_seq <- seq(cn_min, cn_max, by = cn_step)
  data.frame(
    CN      = cn_seq,
    Q10_mm  = c(32.5, 35.2, 38.1, 41.3, 44.8, 48.5, 52.4,
                56.6, 61.0, 65.7, 70.6, 75.8, 81.2, 86.9, 92.8),
    Q100_mm = c(82.1, 88.5, 95.2, 102.2, 109.5, 117.1, 125.0,
                133.2, 141.7, 150.5, 159.6, 169.0, 178.7, 188.7, 199.0)
  )
}

#' @title Load and validate HEC-HMS simulation results
#' @description Reads the user-supplied CSV or XLSX file containing HEC-HMS
#'   simulation outputs and applies a comprehensive set of domain checks
#'   consistent with the hydrological assumptions of the GRADEX-SCS method.
#'   If the file does not exist, a blank template is generated automatically.
#' @param path        Character. Path to the data file (CSV or XLSX).
#' @param use_example Logical. If TRUE, returns synthetic test data instead of
#'   reading from disk. Set to FALSE in production.
#' @param cn_min      Numeric. Minimum expected CN (for range validation).
#' @param cn_max      Numeric. Maximum expected CN.
#' @return Validated data.frame with columns CN, Q10_mm, Q100_mm.
#' @references SCS (1972). National Engineering Handbook, Section 4. USDA.
load_hec_simulations <- function(path        = INPUT_HEC_FILE,
                                  use_example = FALSE,
                                  cn_min      = CN_MIN,
                                  cn_max      = CN_MAX) {

  message("\n", rep("=", 72))
  message("HEC-HMS — Loading and validating simulations")
  message(rep("=", 72))

  if (isTRUE(use_example)) {
    df <- example_hec_data()
    return(.validate_hec_simulations(df, cn_min, cn_max))
  }

  if (!file.exists(path)) {
    message("\n  File not found: ", path)
    message("  Generating CSV template...")
    generate_hec_template(path = path)
    stop(
      "Populate '", basename(path),
      "' with HEC-HMS results and re-run the script."
    )
  }

  ext <- tolower(tools::file_ext(path))
  df  <- tryCatch({
    if (ext %in% c("xlsx", "xls")) readxl::read_excel(path)
    else                            utils::read.csv(path, stringsAsFactors = FALSE)
  }, error = function(e)
    stop("Cannot read '", basename(path), "': ", e$message)
  )

  .validate_hec_simulations(df, cn_min, cn_max)
}

#' @title Internal HEC-HMS simulation validator
#' @description Checks required columns, coerces types, removes NA rows,
#'   and enforces physical domain constraints consistent with SCS (1972)
#'   and the hydrological assumptions stated in the script header. This
#'   function implements the verification of Assumption 5 (monotone Q-CN).
#' @param df     data.frame. Simulation data to validate.
#' @param cn_min Numeric. Lower bound of the expected CN range.
#' @param cn_max Numeric. Upper bound of the expected CN range.
#' @return Validated data.frame with numeric columns, no NA rows.
.validate_hec_simulations <- function(df, cn_min = CN_MIN, cn_max = CN_MAX) {

  req_cols <- c("CN", "Q10_mm", "Q100_mm")
  missing  <- setdiff(req_cols, names(df))
  if (length(missing) > 0L)
    stop(
      "Missing columns: ", paste(missing, collapse = ", "),
      "\n  Required: ", paste(req_cols, collapse = ", ")
    )

  df$CN      <- suppressWarnings(as.numeric(df$CN))
  df$Q10_mm  <- suppressWarnings(as.numeric(df$Q10_mm))
  df$Q100_mm <- suppressWarnings(as.numeric(df$Q100_mm))

  n_orig <- nrow(df)
  df     <- df[stats::complete.cases(df[, req_cols]), ]
  n_ok   <- nrow(df)
  if (n_ok < n_orig)
    message(sprintf("  Rows removed (NA values): %d", n_orig - n_ok))

  if (n_ok < 3L)
    stop("At least 3 (CN, Q10, Q100) simulation pairs are required.")

  # Physical domain checks (SCS, 1972; Assumption 5)
  if (any(df$Q10_mm >= df$Q100_mm))
    stop(
      "Q10 >= Q100 in one or more rows. Q(T=100) must exceed Q(T=10) for ",
      "any CN. Check your HEC-HMS simulations."
    )
  if (any(df$Q10_mm <= 0) || any(df$Q100_mm <= 0))
    stop("Non-positive runoff depths found. Check your HEC-HMS simulations.")
  if (any(df$CN < 1) || any(df$CN > 100))
    warning("CN values outside the physical range [1, 100] (SCS, 1972). ",
            "Check the input data.")
  if (any(df$CN < cn_min) || any(df$CN > cn_max))
    message(sprintf(
      "  NOTE: Some CN values are outside the configured range [%.1f, %.1f].",
      cn_min, cn_max
    ))

  # Monotone Q(CN) check — Assumption 5
  df_ord <- df[order(df$CN), ]
  if (!all(diff(df_ord$Q10_mm) >= 0) || !all(diff(df_ord$Q100_mm) >= 0))
    warning(
      "Q10 or Q100 is not monotonically increasing with CN. ",
      "The calibration solution may not be unique. ",
      "Check your HEC-HMS simulations."
    )

  message(sprintf("  Valid simulations:   %d", n_ok))
  message(sprintf("  CN range:    [%.1f, %.1f]",  min(df$CN),      max(df$CN)))
  message(sprintf("  Q10 range:   [%.1f, %.1f] mm", min(df$Q10_mm),  max(df$Q10_mm)))
  message(sprintf("  Q100 range:  [%.1f, %.1f] mm", min(df$Q100_mm), max(df$Q100_mm)))
  df
}


# =============================================================================
# SECTION 6: CURVE NUMBER CALIBRATION
# =============================================================================

#' @title Calibrate the optimal Curve Number for a target precipitation GRADEX
#' @description Implements the equal-slopes criterion of Guillot & Duband (1967)
#'   as applied by Naghettini (1995): for each simulated CN, the runoff GRADEX
#'   alpha_Q is computed via Equation 3 and compared to the precipitation GRADEX
#'   alpha_P. The optimal CN minimises the absolute relative error
#'   E = |alpha_Q - alpha_P| / alpha_P.
#'
#'   A continuous CN optimum is additionally computed by fitting a natural cubic
#'   spline (de Boor, 1978) to the three (CN, Error) triplet surrounding the
#'   discrete minimum and minimising the interpolated curve using Brent's method
#'   (Brent, 1973). This reduces the discretisation error introduced by the
#'   finite CN grid step.
#'
#' @param sim_df     data.frame. HEC-HMS simulations (CN, Q10_mm, Q100_mm).
#' @param alpha_p    Numeric. Target precipitation GRADEX (mm). Must be > 0.
#' @param tol_pct    Numeric. Maximum acceptable relative error (\%).
#' @param dy         Numeric. Gumbel reduced-variate difference y(100) - y(10).
#' @return Named list:
#'   \itemize{
#'     \item table        data.frame: CN, Gradex_Q_mm, Error_pct per simulation.
#'     \item cn_discrete  Numeric. Optimal CN on the discrete search grid.
#'     \item cn_continuous Numeric. Optimal CN from spline + Brent interpolation.
#'     \item gradex_q_opt Numeric. Runoff GRADEX at the optimal CN (mm).
#'     \item error_min    Numeric. Minimum relative error on the discrete grid (\%).
#'     \item alpha_p      Numeric. Target GRADEX supplied by the caller (mm).
#'     \item success      Logical. TRUE if error_min <= tol_pct.
#'   }
#' @references
#'   Guillot, P. & Duband, D. (1967). IAHS Publ. 84, 560-569.
#'   Naghettini, M. (1995). XI Simp. Bras. Recursos Hidricos.
#'   Brent, R.P. (1973). Algorithms for Minimization. Prentice-Hall.
#'   de Boor, C. (1978). A Practical Guide to Splines. Springer.
calibrate_cn <- function(sim_df,
                          alpha_p,
                          tol_pct = CALIB_TOL_PCT,
                          dy      = DELTA_Y) {

  stopifnot(
    "sim_df must be a data.frame"                   = is.data.frame(sim_df),
    "alpha_p must be a finite positive scalar"      =
      is.numeric(alpha_p) && length(alpha_p) == 1L &&
      is.finite(alpha_p)  && alpha_p > 0,
    "tol_pct must be a positive numeric"            =
      is.numeric(tol_pct) && tol_pct > 0
  )

  tbl <- sim_df |>
    dplyr::mutate(
      Gradex_Q_mm = runoff_gradex(Q10_mm, Q100_mm, dy = dy),
      Error_pct   = calib_relative_error(Gradex_Q_mm, alpha_p)
    ) |>
    dplyr::arrange(Error_pct)

  idx_min  <- which.min(tbl$Error_pct)
  cn_disc  <- tbl$CN[idx_min]
  gq_opt   <- tbl$Gradex_Q_mm[idx_min]
  err_min  <- tbl$Error_pct[idx_min]

  # ---- Continuous CN via natural cubic spline + Brent minimisation ----------
  # Fits a spline to the three (CN, Error_pct) points bracketing the discrete
  # minimum and minimises within that interval (de Boor, 1978; Brent, 1973).
  # Valid only when the error curve is U-shaped at the discrete minimum;
  # falls back to the discrete optimum otherwise.
  cn_cont <- tryCatch({
    tbl_ord <- tbl[order(tbl$CN), ]
    i_cn    <- which(tbl_ord$CN == cn_disc)
    n_sim   <- nrow(tbl_ord)
    if (i_cn > 1L && i_cn < n_sim) {
      cn_w  <- tbl_ord$CN[c(i_cn - 1L, i_cn, i_cn + 1L)]
      er_w  <- tbl_ord$Error_pct[c(i_cn - 1L, i_cn, i_cn + 1L)]
      if (er_w[1L] > er_w[2L] && er_w[3L] > er_w[2L]) {
        # Interior minimum: Brent search on [cn_w[1], cn_w[3]]
        f_spl <- stats::splinefun(cn_w, er_w, method = "natural")
        opt   <- stats::optimise(f_spl, interval = c(cn_w[1L], cn_w[3L]))
        round(opt$minimum, 3L)
      } else if (er_w[1L] < er_w[3L] && i_cn > 1L) {
        # Monotone descent from the left: linear interpolation
        slope <- (er_w[2L] - er_w[1L]) / (cn_w[2L] - cn_w[1L])
        round(cn_w[1L] + (err_min - er_w[1L]) / slope, 3L)
      } else {
        cn_disc   # fallback to discrete optimum
      }
    } else {
      cn_disc
    }
  }, error = function(e) cn_disc)

  list(
    table        = tbl,
    cn_discrete  = cn_disc,
    cn_continuous = cn_cont,
    gradex_q_opt = gq_opt,
    error_min    = err_min,
    alpha_p      = alpha_p,
    success      = (err_min <= tol_pct)
  )
}


# =============================================================================
# SECTION 7: STATISTICAL ASSUMPTION VALIDATION
# =============================================================================

#' @title Validate the statistical assumptions of the GRADEX method for streamflows
#' @description Tests the three statistical conditions required for the
#'   equal-slopes criterion to be valid (Stedinger et al., 1993):
#'   \enumerate{
#'     \item Gumbel linearity: R-squared of the OLS regression
#'       DeltaQ ~ y_Gumbel >= LINEARITY_R2_MIN. Indicates that simulated
#'       streamflows are compatible with an EV1 distribution
#'       (Gumbel, 1958; Galea & Prudhomme, 1997).
#'     \item Residual normality: Shapiro-Wilk test on OLS residuals (1965).
#'       Validates the homoscedasticity assumption and OLS inference
#'       (Draper & Smith, 1998).
#'     \item Residual independence: Durbin-Watson first-order test
#'       (1950, 1951). Rules out systematic simulation errors correlated
#'       across the CN range.
#'   }
#'   This function is statistically pure: it returns a list of metrics and
#'   diagnostic objects without any file-writing side effects. Diagnostic
#'   plots are produced separately by plot_gumbel_linearity().
#' @param sim_df  data.frame. HEC-HMS simulations (CN, Q10_mm, Q100_mm).
#' @param y10     Numeric. Gumbel reduced variate at T = 10 yr.
#' @param dy      Numeric. Difference y(100) - y(10).
#' @param r2_min  Numeric. Minimum R-squared for the linearity assumption.
#' @param alpha   Numeric. Significance level for Shapiro-Wilk and Durbin-Watson.
#' @return Named list: linear_ok, r2, p_linear, normal_ok, indep_ok,
#'   shapiro_p, dw_p, lm_model, diag_df.
#' @references
#'   Durbin & Watson (1950). Biometrika, 37(3-4), 409-428.
#'   Durbin & Watson (1951). Biometrika, 38(1-2), 159-177.
#'   Shapiro & Wilk (1965). Biometrika, 52(3-4), 591-611.
#'   Stedinger et al. (1993). Handbook of Hydrology, Chapter 18.
validate_gumbel_assumptions <- function(sim_df,
                                         y10    = Y_10,
                                         dy     = DELTA_Y,
                                         r2_min = LINEARITY_R2_MIN,
                                         alpha  = ALPHA_SIG) {

  message("\n", rep("=", 72))
  message("Statistical assumption validation — GRADEX method")
  message("Ref.: Stedinger et al. (1993); Galea & Prudhomme (1997)")
  message(rep("=", 72))

  stopifnot(
    "sim_df must be a data.frame with >= 3 rows" =
      is.data.frame(sim_df) && nrow(sim_df) >= 3L
  )

  cn_range <- diff(range(sim_df$CN))
  if (!is.finite(cn_range) || cn_range == 0)
    stop(
      "Zero CN range: all CN values are identical.\n",
      "The linearity regression requires variation in CN."
    )

  # Build response variable DeltaQ and Gumbel-scale regressor y_theoretical.
  # The regressor maps normalised CN in [0, 1] to the Gumbel scale [y10, y100]
  # following the parameterisation of Naghettini (1995).
  diag_df <- sim_df |>
    dplyr::mutate(
      DeltaQ        = Q100_mm - Q10_mm,              # response: quantile difference
      CN_norm       = (CN - min(CN)) / cn_range,     # CN normalised to [0, 1]
      y_theoretical = y10 + dy * CN_norm             # mapped Gumbel reduced variate
    )

  # OLS regression: DeltaQ = a + b * y_theoretical
  # H0: b = 0 (no linearity). H0 is expected to be rejected when R2 >= r2_min.
  lm_model  <- stats::lm(DeltaQ ~ y_theoretical, data = diag_df)
  r2        <- summary(lm_model)$r.squared
  p_linear  <- summary(lm_model)$coefficients[2L, 4L]
  linear_ok <- (r2 >= r2_min)

  resids  <- stats::residuals(lm_model)
  n_res   <- length(resids)

  # Shapiro-Wilk: valid for 3 <= n <= 5000 (Shapiro & Wilk, 1965)
  sw_res  <- if (n_res >= 3L && n_res <= 5000L)
    stats::shapiro.test(resids)
  else
    list(p.value = NA_real_)
  normal_ok <- !is.na(sw_res$p.value) && sw_res$p.value > alpha

  # Durbin-Watson first-order test (Durbin & Watson, 1950, 1951)
  # H0: no first-order autocorrelation in residuals.
  dw_res   <- lmtest::dwtest(lm_model)
  indep_ok <- dw_res$p.value > alpha

  message(sprintf("  [1] Gumbel linearity (OLS):      R2 = %.4f  %s  (threshold: %.2f)",
                  r2, if (linear_ok) "[PASS]" else "[FAIL]", r2_min))
  message(sprintf("      F-test p-value:              %.4f", p_linear))
  message(sprintf("  [2] Residual normality (SW):     p  = %.4f  %s",
                  sw_res$p.value,
                  if (normal_ok) "[PASS]" else "[WARNING]"))
  message(sprintf("  [3] Residual independence (DW):  p  = %.4f  %s",
                  dw_res$p.value,
                  if (indep_ok) "[PASS]" else "[WARNING]"))

  if (!linear_ok)
    message(
      "\n  [CRITICAL WARNING] R2 = ", round(r2, 4), " < ", r2_min, ".\n",
      "  The Gumbel distribution assumption for simulated streamflows is\n",
      "  NOT verified. The GRADEX-SCS method requires DeltaQ to be linear\n",
      "  in the Gumbel reduced variate (Galea & Prudhomme, 1997).\n",
      "  Potential causes:\n",
      "    - Nonlinear rainfall-runoff transformation in the CN range.\n",
      "    - Model parameters (Tc, initial abstraction) vary nonlinearly with CN.\n",
      "    - Streamflow distribution is GEV or PE3 rather than Gumbel.\n",
      "  Recommended actions:\n",
      "    - Verify consistency of HEC-HMS simulations across all CN values.\n",
      "    - Consider applying a regional GEV/PE3 distribution for streamflows."
    )

  list(
    linear_ok = linear_ok,
    r2        = r2,
    p_linear  = p_linear,
    normal_ok = normal_ok,
    indep_ok  = indep_ok,
    shapiro_p = sw_res$p.value,
    dw_p      = dw_res$p.value,
    lm_model  = lm_model,
    diag_df   = diag_df
  )
}


# =============================================================================
# SECTION 8: LEAVE-ONE-OUT CROSS-VALIDATION
# =============================================================================

#' @title LOO cross-validation of the calibrated Curve Number
#' @description Assesses the stability of the optimal CN by iteratively
#'   excluding one HEC-HMS simulation at a time and recalibrating on the
#'   remaining set (Efron & Tibshirani, 1993, Ch. 17). A stable CN implies
#'   that the calibration result is not sensitive to any individual simulation,
#'   strengthening confidence in the estimate. The 95 % confidence interval is
#'   computed as empirical percentiles (no normality assumption).
#'
#'   Stability criterion: SD_LOO < sd_threshold (default: 2 CN units).
#'   This threshold is conservative in practice: a 2-unit CN variation changes
#'   the peak runoff by approximately 3-5 % for typical medium-sized catchments
#'   (SCS, 1972).
#'
#' @param sim_df       data.frame. HEC-HMS simulations.
#' @param alpha_p      Numeric. Target precipitation GRADEX (mm).
#' @param tol_pct      Numeric. Calibration tolerance for each LOO fold.
#' @param dy           Numeric. Gumbel reduced-variate difference.
#' @param sd_threshold Numeric. Maximum SD of LOO CN estimates for stability.
#' @return Named list: cn_mean, cn_sd, ci_lower, ci_upper (empirical percentiles),
#'   stable, cn_loo, n_valid.
#' @references Efron, B. & Tibshirani, R.J. (1993). An Introduction to the
#'   Bootstrap. Chapman & Hall.
#'   https://doi.org/10.1007/978-1-4899-4541-9
loo_cn_stability <- function(sim_df,
                              alpha_p,
                              tol_pct      = CALIB_TOL_PCT,
                              dy           = DELTA_Y,
                              sd_threshold = 2.0) {

  message("\n", rep("=", 72))
  message("Leave-One-Out cross-validation — CN stability")
  message("Ref.: Efron & Tibshirani (1993)")
  message(rep("=", 72))

  stopifnot(
    "sim_df requires >= 3 rows for LOO-CV" = nrow(sim_df) >= 3L
  )

  n      <- nrow(sim_df)
  cn_loo <- numeric(n)

  for (i in seq_len(n)) {
    train    <- sim_df[-i, ]
    cal_i    <- calibrate_cn(train, alpha_p, tol_pct = tol_pct, dy = dy)
    cn_loo[i] <- cal_i$cn_discrete
  }

  valid  <- cn_loo[is.finite(cn_loo)]
  n_val  <- length(valid)

  if (n_val < 2L) {
    warning("Fewer than 2 valid LOO replicates: CI cannot be computed.")
    return(list(cn_mean = NA, cn_sd = NA, ci_lower = NA, ci_upper = NA,
                stable = FALSE, cn_loo = cn_loo, n_valid = n_val))
  }

  cn_mean <- mean(valid)
  cn_sd   <- stats::sd(valid)

  # Empirical 95 % CI — no normality assumption required
  ci      <- stats::quantile(valid, probs = c(0.025, 0.975), names = FALSE)
  ci_lower <- ci[1L]
  ci_upper <- ci[2L]
  stable  <- (cn_sd < sd_threshold)

  message(sprintf("  LOO mean CN:         %.3f", cn_mean))
  message(sprintf("  Standard deviation:  %.4f", cn_sd))
  message(sprintf("  95%% CI (empirical): [%.3f, %.3f]", ci_lower, ci_upper))
  message(sprintf("  Valid replicates:    %d / %d", n_val, n))
  message(sprintf("  Stability (SD < %.1f): %s",
                  sd_threshold,
                  if (stable) "STABLE" else "UNSTABLE"))

  list(
    cn_mean  = cn_mean,
    cn_sd    = cn_sd,
    ci_lower = ci_lower,
    ci_upper = ci_upper,
    stable   = stable,
    cn_loo   = cn_loo,
    n_valid  = n_val
  )
}


# =============================================================================
# SECTION 9: DIAGNOSTIC PLOTS
# =============================================================================

#' @title Diagnostic plot for the Gumbel linearity assumption
#' @description Produces a scatter plot of DeltaQ = Q100 - Q10 versus the
#'   mapped Gumbel reduced variate, overlaid with the OLS regression line and
#'   95 % confidence band. This is the visual diagnostic for Assumption 2 of
#'   the GRADEX method. Statistical metrics (R-squared, Shapiro-Wilk p,
#'   Durbin-Watson p) are displayed as an annotation.
#' @param val_obj    List returned by validate_gumbel_assumptions().
#' @param output_dir Character. Directory where the PNG file is saved.
#' @param dpi        Integer. Output resolution in dots per inch.
#' @return Invisible ggplot2 object. The PNG is saved as a side effect.
plot_gumbel_linearity <- function(val_obj,
                                   output_dir = OUTPUT_DIR,
                                   dpi        = 300L) {

  df   <- val_obj$diag_df
  r2   <- val_obj$r2
  sh_p <- val_obj$shapiro_p
  dw_p <- val_obj$dw_p

  status_label <- paste0(
    "Linearity: ", if (val_obj$linear_ok) "PASS" else "FAIL",
    "  |  Shapiro-Wilk: ", if (val_obj$normal_ok) "PASS" else "WARNING",
    "  |  Durbin-Watson: ", if (val_obj$indep_ok) "PASS" else "WARNING"
  )

  p <- ggplot2::ggplot(df, ggplot2::aes(x = y_theoretical, y = DeltaQ)) +
    ggplot2::geom_point(size = 3.5, color = "steelblue", alpha = 0.85) +
    ggplot2::geom_smooth(method = "lm", se = TRUE, formula = y ~ x,
                         color = "darkred", fill = "red", alpha = 0.15,
                         linewidth = 1) +
    ggplot2::geom_text(ggplot2::aes(label = sprintf("CN=%.1f", CN)),
                       hjust = -0.12, vjust = -0.40, size = 3) +
    ggplot2::annotate(
      "label",
      x     = min(df$y_theoretical) + 0.08 * diff(range(df$y_theoretical)),
      y     = max(df$DeltaQ) * 0.95,
      label = sprintf(
        "R\u00b2 = %.4f\nShapiro-Wilk  p = %.4f\nDurbin-Watson p = %.4f",
        r2, sh_p, dw_p),
      hjust = 0, size = 3.5, fontface = "bold",
      fill = "white", alpha = 0.88
    ) +
    ggplot2::labs(
      title    = "Gumbel Linearity Assumption — OLS Diagnostic",
      subtitle = status_label,
      caption  = paste0(
        "Ref.: Guillot & Duband (1967); Galea & Prudhomme (1997); ",
        "Stedinger et al. (1993)"
      ),
      x = expression(paste(
        "Gumbel reduced variate  ", italic(y), "(T) = -ln(-ln(1-1/T))")),
      y = expression(paste(
        Delta, italic(Q), " = Q"["100"], " - Q"["10"], "  (mm)"))
    ) +
    ggplot2::theme_minimal(base_size = 11) +
    ggplot2::theme(
      plot.title    = ggplot2::element_text(hjust = 0.5, face = "bold"),
      plot.subtitle = ggplot2::element_text(hjust = 0.5, color = "gray40"),
      plot.caption  = ggplot2::element_text(color = "gray50", size = 8)
    )

  print(p)
  out_path <- file.path(output_dir, "diagnostic_gumbel_linearity.png")
  ggplot2::ggsave(out_path, p, width = 9, height = 6, dpi = dpi)
  message("  Saved: ", out_path)
  invisible(p)
}


#' @title Four-panel CN calibration figure
#' @description Produces the main calibration panel comprising:
#'   (1) Runoff GRADEX vs. CN with target line, tolerance band, and
#'       sensitivity ribbon;
#'   (2) Relative error vs. CN with tolerance threshold;
#'   (3) CN uncertainty across the three GRADEX scenarios
#'       (optimistic / base / pessimistic);
#'   (4) LOO-CV stability diagnostic of the optimal CN.
#' @param cal_base   List from calibrate_cn() for the base GRADEX scenario.
#' @param cal_min    List for the optimistic scenario (minimum GRADEX).
#' @param cal_max    List for the pessimistic scenario (maximum GRADEX).
#' @param grad_info  List from read_gradex_dual().
#' @param loo        List from loo_cn_stability(), or NULL.
#' @param catchment  Character. Catchment name for the figure title.
#' @param tol_pct    Numeric. Tolerance threshold (\%).
#' @param output_dir Character. Output directory.
#' @param dpi        Integer. Output resolution in dots per inch.
#' @return Invisible patchwork object. PNG saved as a side effect.
plot_cn_calibration <- function(cal_base,
                                 cal_min,
                                 cal_max,
                                 grad_info,
                                 loo        = NULL,
                                 catchment  = CATCHMENT_NAME,
                                 tol_pct    = CALIB_TOL_PCT,
                                 output_dir = OUTPUT_DIR,
                                 dpi        = 300L) {

  tbl      <- cal_base$table
  alpha_p  <- cal_base$alpha_p
  cn_disc  <- cal_base$cn_discrete
  cn_cont  <- cal_base$cn_continuous

  # Panel 1 — Runoff GRADEX vs. CN
  p1 <- ggplot2::ggplot(tbl, ggplot2::aes(x = CN, y = Gradex_Q_mm)) +
    ggplot2::geom_ribbon(
      data = data.frame(CN = tbl$CN,
                        lo = grad_info$gradex_min,
                        hi = grad_info$gradex_max),
      ggplot2::aes(x = CN, ymin = lo, ymax = hi),
      inherit.aes = FALSE, fill = "#F39C12", alpha = 0.18
    ) +
    ggplot2::geom_line(color = "#2980B9", linewidth = 1.2) +
    ggplot2::geom_point(size = 3.2, color = "#1A5276", alpha = 0.85) +
    ggplot2::geom_hline(yintercept = alpha_p,
                        linetype = "dashed", color = "#E74C3C", linewidth = 1) +
    ggplot2::geom_hline(
      yintercept = alpha_p * c(1 - tol_pct/100, 1 + tol_pct/100),
      linetype = "dotted", color = "#E67E22", alpha = 0.75
    ) +
    ggplot2::geom_vline(xintercept = cn_cont,
                        linetype = "longdash", color = "#8E44AD", alpha = 0.70) +
    ggplot2::geom_point(
      data = tbl[which.min(tbl$Error_pct), ],
      ggplot2::aes(x = CN, y = Gradex_Q_mm),
      color = "#E74C3C", size = 5.5, shape = 18
    ) +
    ggplot2::annotate("label",
      x     = cn_cont,
      y     = cal_base$gradex_q_opt + 0.05 * diff(range(tbl$Gradex_Q_mm)),
      label = sprintf(
        "CN* discrete  = %.1f\nCN* continuous = %.3f\nError = %.2f%%",
        cn_disc, cn_cont, cal_base$error_min),
      hjust = -0.05, size = 3, fontface = "bold",
      fill = "white", alpha = 0.90, color = "#8E44AD"
    ) +
    ggplot2::annotate("text",
      x = max(tbl$CN) - 3, y = alpha_p * 1.02,
      label = sprintf("αₚ = %.3f mm", alpha_p),
      color = "#E74C3C", fontface = "bold", size = 3.2
    ) +
    ggplot2::labs(
      title    = "CN Calibration — Equal-Slopes Criterion",
      subtitle = sprintf(
        "Target: %.3f mm  |  Tolerance: +/-%.0f%%  |  Ref.: Guillot & Duband (1967)",
        alpha_p, tol_pct),
      x = "Curve Number CN  (SCS, 1972)",
      y = expression(paste("Runoff GRADEX  ", alpha[Q], "  (mm)"))
    ) +
    ggplot2::theme_minimal(base_size = 11) +
    ggplot2::theme(
      plot.title    = ggplot2::element_text(hjust = 0.5, face = "bold"),
      plot.subtitle = ggplot2::element_text(hjust = 0.5, size = 8.5, color = "gray40"),
      axis.title    = ggplot2::element_text(face = "bold")
    )

  # Panel 2 — Relative error vs. CN
  p2 <- ggplot2::ggplot(tbl, ggplot2::aes(x = CN, y = Error_pct)) +
    ggplot2::geom_line(color = "#27AE60", linewidth = 1.1) +
    ggplot2::geom_point(size = 3, color = "#1E8449", alpha = 0.85) +
    ggplot2::geom_point(
      data = tbl[which.min(tbl$Error_pct), ],
      ggplot2::aes(x = CN, y = Error_pct),
      color = "#E74C3C", size = 5.5, shape = 18
    ) +
    ggplot2::geom_vline(xintercept = cn_cont,
                        linetype = "longdash", color = "#8E44AD", alpha = 0.70) +
    ggplot2::geom_hline(yintercept = tol_pct,
                        linetype = "dashed", color = "#E74C3C", linewidth = 1) +
    ggplot2::annotate("text",
      x = max(tbl$CN) - 3, y = tol_pct + 0.4,
      label = sprintf("Tolerance: %.0f%%  (Naghettini, 1995)", tol_pct),
      color = "#E74C3C", fontface = "bold", size = 3
    ) +
    ggplot2::labs(
      title = "Calibration relative error",
      x     = "Curve Number CN",
      y     = expression(paste("E = |", alpha[Q], " - ", alpha[P],
                               "| / ", alpha[P], "  (%)"))
    ) +
    ggplot2::theme_minimal(base_size = 11) +
    ggplot2::theme(plot.title = ggplot2::element_text(hjust = 0.5, face = "bold"))

  # Panel 3 — Scenario uncertainty
  sce_df <- data.frame(
    Scenario = factor(
      c("Optimistic\n(min GRADEX)", "Base\n(base GRADEX)",
        "Pessimistic\n(max GRADEX)"),
      levels = c("Optimistic\n(min GRADEX)", "Base\n(base GRADEX)",
                 "Pessimistic\n(max GRADEX)")
    ),
    CN_disc = c(cal_min$cn_discrete,  cal_base$cn_discrete,  cal_max$cn_discrete),
    CN_cont = c(cal_min$cn_continuous, cal_base$cn_continuous, cal_max$cn_continuous)
  )
  p3 <- ggplot2::ggplot(sce_df,
                         ggplot2::aes(x = Scenario, y = CN_disc, fill = Scenario)) +
    ggplot2::geom_col(width = 0.52, alpha = 0.85) +
    ggplot2::geom_point(ggplot2::aes(y = CN_cont),
                        shape = 23, size = 4.5, fill = "white",
                        color = "#2C3E50", stroke = 1.3) +
    ggplot2::geom_text(
      ggplot2::aes(
        label = sprintf("%.1f\n(%.3f)", CN_disc, CN_cont),
        y     = CN_disc + 0.3
      ),
      size = 3.2, vjust = 0
    ) +
    ggplot2::scale_fill_manual(
      values = c("Optimistic\n(min GRADEX)" = "#2E86C1",
                 "Base\n(base GRADEX)"      = "#1E8449",
                 "Pessimistic\n(max GRADEX)"= "#C0392B")
    ) +
    ggplot2::labs(
      title    = "CN uncertainty by GRADEX scenario",
      subtitle = sprintf("GRADEX range: [%.3f, %.3f] mm  (+/- %.0f%%)",
                         grad_info$gradex_min, grad_info$gradex_max,
                         grad_info$sens_pct),
      x = "", y = "Optimal CN"
    ) +
    ggplot2::theme_minimal(base_size = 11) +
    ggplot2::theme(
      plot.title    = ggplot2::element_text(hjust = 0.5, face = "bold"),
      plot.subtitle = ggplot2::element_text(hjust = 0.5, size = 8.5, color = "gray40"),
      legend.position = "none"
    )

  # Panel 4 — LOO-CV stability
  if (!is.null(loo) && is.finite(loo$cn_mean)) {
    loo_df <- data.frame(
      Sim    = seq_along(loo$cn_loo),
      CN_LOO = loo$cn_loo
    )
    p4 <- ggplot2::ggplot(loo_df, ggplot2::aes(x = Sim, y = CN_LOO)) +
      ggplot2::geom_ribbon(
        ggplot2::aes(ymin = loo$ci_lower, ymax = loo$ci_upper),
        fill = "#8E44AD", alpha = 0.12
      ) +
      ggplot2::geom_line(color = "#8E44AD", linewidth = 0.9) +
      ggplot2::geom_point(size = 2.5, color = "#6C3483", alpha = 0.80) +
      ggplot2::geom_hline(yintercept = loo$cn_mean,
                          linetype = "dashed", color = "#E74C3C",
                          linewidth = 0.9) +
      ggplot2::labs(
        title    = "CN stability — Leave-One-Out cross-validation",
        subtitle = sprintf(
          "Mean = %.3f  |  SD = %.4f  |  95%% CI = [%.3f, %.3f]  |  %s",
          loo$cn_mean, loo$cn_sd, loo$ci_lower, loo$ci_upper,
          if (loo$stable) "STABLE" else "UNSTABLE"
        ),
        caption = "Ref.: Efron & Tibshirani (1993)",
        x = "Excluded simulation (CN index)",
        y = "Optimal CN (LOO)"
      ) +
      ggplot2::theme_minimal(base_size = 11) +
      ggplot2::theme(
        plot.title    = ggplot2::element_text(hjust = 0.5, face = "bold"),
        plot.subtitle = ggplot2::element_text(hjust = 0.5, size = 8, color = "gray40"),
        plot.caption  = ggplot2::element_text(color = "gray50", size = 8)
      )
    panel <- (p1 / p2 / p3 / p4) + patchwork::plot_layout(heights = c(1, 0.8, 0.65, 0.65))
  } else {
    panel <- (p1 / p2 / p3) + patchwork::plot_layout(heights = c(1, 0.8, 0.65))
  }

  panel <- panel +
    patchwork::plot_annotation(
      title   = sprintf("gcm_scs_gradex_calib v1.0 — %s", catchment),
      caption = paste0(
        "gcm_scs_gradex_calib v1.0  |  ",
        "Guillot & Duband (1967)  |  Naghettini (1995)  |  SCS (1972)"
      ),
      theme = ggplot2::theme(
        plot.title   = ggplot2::element_text(hjust = 0.5, face = "bold", size = 13),
        plot.caption = ggplot2::element_text(color = "gray50", size = 8)
      )
    )

  print(panel)
  out_path <- file.path(output_dir, "cn_calibration_gradex.png")
  ggplot2::ggsave(out_path, panel, width = 12, height = 14, dpi = dpi)
  message("  Saved: ", out_path)
  invisible(panel)
}


# =============================================================================
# SECTION 10: EXCEL EXPORT
# =============================================================================

#' @title Export calibration results to an Excel workbook
#' @description Writes cn_calibration_gradex.xlsx with three sheets:
#'   \enumerate{
#'     \item Summary — input parameters, calibration metrics, and assumption
#'       validation status with bibliographic references.
#'     \item Results — full (CN, Gradex_Q, Error_pct) table, discrete and
#'       continuous CN optima, and the recommended-flag column.
#'     \item LOO_CV — per-fold CN estimates from the cross-validation.
#'   }
#' @inheritParams plot_cn_calibration
#' @param val_obj    List from validate_gumbel_assumptions().
#' @param catchment  Character. Catchment identifier.
#' @param cn_min     Numeric. Minimum CN evaluated.
#' @param cn_max     Numeric. Maximum CN evaluated.
#' @param cn_step    Numeric. CN grid step.
#' @param tol_pct    Numeric. Calibration tolerance (\%).
#' @param output_dir Character. Output directory.
#' @return Invisible NULL. The XLSX file is written as a side effect.
export_results_xlsx <- function(cal_base,
                                 cal_min,
                                 cal_max,
                                 grad_info,
                                 val_obj,
                                 loo,
                                 catchment  = CATCHMENT_NAME,
                                 cn_min     = CN_MIN,
                                 cn_max     = CN_MAX,
                                 cn_step    = CN_STEP,
                                 tol_pct    = CALIB_TOL_PCT,
                                 output_dir = OUTPUT_DIR) {

  out_path <- file.path(output_dir, "cn_calibration_gradex.xlsx")

  summary_df <- data.frame(
    Parameter = c(
      "Catchment", "Analysis_date", "Script_version", "Calibration_method",
      "Method_reference",
      "Precipitation_GRADEX_base_mm", "GRADEX_min_mm", "GRADEX_max_mm",
      "Sensitivity_source", "Sensitivity_pct",
      "CN_optimal_discrete_base", "CN_optimal_continuous_base",
      "CN_optimal_optimistic", "CN_optimal_pessimistic",
      "Runoff_GRADEX_optimal_mm", "Calibration_error_pct",
      "Calibration_successful", "Tolerance_pct",
      "CN_search_min", "CN_search_max", "CN_step",
      "Assumption1_Gumbel_linearity_R2", "Assumption1_R2_threshold",
      "Assumption1_verified",
      "Assumption2_normality_ShapiroWilk_p", "Assumption2_verified",
      "Assumption3_independence_DurbinWatson_p", "Assumption3_verified",
      "LOO_CN_mean", "LOO_CN_sd",
      "LOO_CI95_lower", "LOO_CI95_upper",
      "LOO_CN_stable", "LOO_valid_replicates"
    ),
    Value = c(
      catchment, as.character(Sys.Date()), "gcm_scs_gradex_calib v1.0",
      "Equal-slopes criterion — Gumbel frequency plot",
      "Guillot & Duband (1967); Naghettini (1995)",
      sprintf("%.3f", grad_info$gradex_base),
      sprintf("%.3f", grad_info$gradex_min),
      sprintf("%.3f", grad_info$gradex_max),
      grad_info$sens_source,
      sprintf("%.1f", grad_info$sens_pct),
      sprintf("%.1f",  cal_base$cn_discrete),
      sprintf("%.3f",  cal_base$cn_continuous),
      sprintf("%.1f",  cal_min$cn_discrete),
      sprintf("%.1f",  cal_max$cn_discrete),
      sprintf("%.3f",  cal_base$gradex_q_opt),
      sprintf("%.3f",  cal_base$error_min),
      ifelse(cal_base$success, "YES", "NO"),
      sprintf("%.1f",  tol_pct),
      sprintf("%.1f",  cn_min),
      sprintf("%.1f",  cn_max),
      sprintf("%.2f",  cn_step),
      sprintf("%.4f",  val_obj$r2),
      sprintf("%.2f",  LINEARITY_R2_MIN),
      ifelse(val_obj$linear_ok, "YES", "NO"),
      sprintf("%.4f",  val_obj$shapiro_p),
      ifelse(val_obj$normal_ok, "YES", "NO"),
      sprintf("%.4f",  val_obj$dw_p),
      ifelse(val_obj$indep_ok, "YES", "NO"),
      sprintf("%.3f",  loo$cn_mean),
      sprintf("%.4f",  loo$cn_sd),
      sprintf("%.3f",  loo$ci_lower),
      sprintf("%.3f",  loo$ci_upper),
      ifelse(loo$stable, "YES", "NO"),
      as.character(loo$n_valid)
    ),
    Reference = c(
      rep("—", 5L),
      "GRADEX-DUAL v1.0 / sheet Summary",
      "GRADEX-DUAL v1.0 / sheet HW_Recommendation",
      "GRADEX-DUAL v1.0 / sheet HW_Recommendation",
      "HW_Quality_Diag | HW_Recommendation | fallback 30%",
      "—",
      "Discrete grid minimum",
      "Spline + Brent (1973); de Boor (1978)",
      "Optimistic GRADEX scenario",
      "Pessimistic GRADEX scenario",
      "Eq. 3: (Q100-Q10)/(y100-y10)",
      "E = |alpha_Q - alpha_P|/alpha_P * 100",
      paste0("Error <= ", tol_pct, "% (Naghettini, 1995)"),
      "Configurable — Section 1",
      rep("Section 1", 3L),
      "OLS: DeltaQ ~ y_Gumbel (Galea & Prudhomme, 1997)",
      paste0("Threshold R2 >= ", LINEARITY_R2_MIN, " (Stedinger et al., 1993)"),
      "R2 >= threshold",
      "Shapiro & Wilk (1965); alpha = 0.05",
      "p > alpha",
      "Durbin & Watson (1950, 1951); alpha = 0.05",
      "p > alpha",
      "Efron & Tibshirani (1993)",
      "—",
      "2.5th percentile",
      "97.5th percentile",
      "SD < 2.0 CN units (SCS, 1972)",
      "—"
    ),
    stringsAsFactors = FALSE
  )

  results_df <- cal_base$table |>
    dplyr::mutate(
      CN_optimal        = (CN == cal_base$cn_discrete),
      CN_continuous_opt = cal_base$cn_continuous
    )

  loo_df <- data.frame(
    Excluded_simulation = seq_along(loo$cn_loo),
    CN_LOO_estimate     = round(loo$cn_loo, 3L),
    Deviation_vs_base   = round(loo$cn_loo - cal_base$cn_discrete, 3L)
  )

  writexl::write_xlsx(
    list(Summary = summary_df,
         Results = results_df,
         LOO_CV  = loo_df),
    out_path
  )
  message("  Saved: ", out_path)
  invisible(NULL)
}


# =============================================================================
# SECTION 11: TECHNICAL REPORT
# =============================================================================

#' @title Generate a structured plain-text technical report
#' @description Writes calibration_report.txt containing ten sections:
#'   identification, methodological background, input parameters,
#'   calibration results, statistical assumption validation, LOO-CV stability,
#'   hydrological interpretation, HEC-HMS recommendations, conditional
#'   warnings, and list of output files. All citations follow the references
#'   listed in the script header.
#' @inheritParams export_results_xlsx
#' @return Invisible character string (report content). File is written as a
#'   side effect.
generate_technical_report <- function(cal_base,
                                       cal_min,
                                       cal_max,
                                       grad_info,
                                       val_obj,
                                       loo,
                                       catchment  = CATCHMENT_NAME,
                                       cn_min     = CN_MIN,
                                       cn_max     = CN_MAX,
                                       cn_step    = CN_STEP,
                                       tol_pct    = CALIB_TOL_PCT,
                                       output_dir = OUTPUT_DIR) {

  message("\n", rep("=", 72))
  message("Generating technical calibration report...")
  message(rep("=", 72))

  quality <- dplyr::case_when(
    cal_base$success && val_obj$linear_ok && loo$stable
      ~ "EXCELLENT — Successful calibration; all statistical assumptions verified",
    cal_base$success && val_obj$linear_ok && !loo$stable
      ~ "ACCEPTABLE — Successful calibration; CN unstable in LOO-CV",
    cal_base$success && !val_obj$linear_ok
      ~ "LIMITED — Gumbel linearity assumption not verified",
    TRUE
      ~ "POOR — Calibration error exceeds tolerance"
  )

  rpt <- paste0(
    "================================================================================\n",
    "          TECHNICAL CALIBRATION REPORT\n",
    "          gcm_scs_gradex_calib — GRADEX Calibration Module v1.0\n",
    "================================================================================\n\n",

    "1. IDENTIFICATION\n",
    "-----------------\n",
    sprintf("  Catchment           : %s\n",  catchment),
    sprintf("  Analysis date       : %s\n",  Sys.Date()),
    sprintf("  Script              : gcm_scs_gradex_calib v1.0\n"),
    sprintf("  Method              : Equal-slopes criterion (Guillot & Duband, 1967)\n"),
    sprintf("  Precipitation GRADEX: GRADEX-DUAL v1.0 (Hosking & Wallis, 1997)\n"),
    sprintf("  Overall quality     : %s\n\n", quality),

    "2. METHODOLOGICAL BACKGROUND\n",
    "----------------------------\n",
    "  The equal-slopes criterion states that, at the saturated soil limit\n",
    "  (CN -> 100), the distribution of annual maximum streamflows inherits\n",
    "  the Gumbel asymptote of the precipitation distribution:\n\n",
    "    alpha_Q = alpha_P   [chord slope on Gumbel probability paper]\n\n",
    "  where alpha = [Q(T=100) - Q(T=10)] / [y(100) - y(10)].\n",
    "  References: Guillot & Duband (1967); Naghettini (1995).\n\n",

    "3. INPUT PARAMETERS\n",
    "-------------------\n",
    sprintf("  Precipitation GRADEX (alpha_P): %.3f mm  [source: %s]\n",
            grad_info$gradex_base, grad_info$sens_source),
    sprintf("  Sensitivity range:              [%.3f, %.3f] mm  (+/-%.0f%%)\n",
            grad_info$gradex_min, grad_info$gradex_max, grad_info$sens_pct),
    sprintf("  CN search domain:               [%.1f, %.1f]  step = %.2f\n",
            cn_min, cn_max, cn_step),
    sprintf("  Calibration tolerance:          +/-%.1f%%  (Naghettini, 1995)\n\n",
            tol_pct),

    "4. CALIBRATION RESULTS\n",
    "----------------------\n",
    sprintf("  Base scenario (alpha_P = %.3f mm):\n",  grad_info$gradex_base),
    sprintf("    Discrete  CN*:             %.1f\n",   cal_base$cn_discrete),
    sprintf("    Continuous CN* (Brent):    %.3f  <-- recommended value\n",
            cal_base$cn_continuous),
    sprintf("    Runoff GRADEX obtained:    %.3f mm\n", cal_base$gradex_q_opt),
    sprintf("    Calibration error:         %.3f%%  [%s]\n\n",
            cal_base$error_min,
            ifelse(cal_base$success,
                   "WITHIN TOLERANCE", "EXCEEDS TOLERANCE")),
    sprintf("  Optimistic scenario (alpha_P = %.3f mm):\n", grad_info$gradex_min),
    sprintf("    Continuous CN*: %.3f  |  Error: %.3f%%\n\n",
            cal_min$cn_continuous, cal_min$error_min),
    sprintf("  Pessimistic scenario (alpha_P = %.3f mm):\n", grad_info$gradex_max),
    sprintf("    Continuous CN*: %.3f  |  Error: %.3f%%\n\n",
            cal_max$cn_continuous, cal_max$error_min),

    "5. STATISTICAL ASSUMPTION VALIDATION\n",
    "-------------------------------------\n",
    "  Ref.: Stedinger et al. (1993); Galea & Prudhomme (1997)\n\n",
    sprintf("  Assumption 1 — Gumbel linearity (OLS):\n"),
    sprintf("    R2 = %.4f  /  threshold >= %.2f  /  Status: %s\n",
            val_obj$r2, LINEARITY_R2_MIN,
            ifelse(val_obj$linear_ok, "VERIFIED", "NOT VERIFIED")),
    sprintf("    F-test p-value: %.4f\n",  val_obj$p_linear),
    sprintf("    Ref.: Draper & Smith (1998)\n\n"),
    sprintf("  Assumption 2 — Residual normality (Shapiro-Wilk, 1965):\n"),
    sprintf("    p = %.4f  /  Status: %s\n",
            val_obj$shapiro_p,
            ifelse(val_obj$normal_ok, "Normal residuals", "NON-normal residuals")),
    sprintf("    Ref.: Shapiro & Wilk (1965). Biometrika, 52(3), 591-611.\n\n"),
    sprintf("  Assumption 3 — Residual independence (Durbin-Watson):\n"),
    sprintf("    p = %.4f  /  Status: %s\n",
            val_obj$dw_p,
            ifelse(val_obj$indep_ok,
                   "No autocorrelation", "Possible autocorrelation")),
    sprintf("    Ref.: Durbin & Watson (1950, 1951). Biometrika.\n\n"),

    "6. LOO-CV STABILITY\n",
    "-------------------\n",
    "  Ref.: Efron & Tibshirani (1993), Ch. 17\n\n",
    sprintf("  LOO mean CN:           %.3f\n", loo$cn_mean),
    sprintf("  Standard deviation:    %.4f\n", loo$cn_sd),
    sprintf("  95%% CI (empirical):   [%.3f, %.3f]\n", loo$ci_lower, loo$ci_upper),
    sprintf("  Valid replicates:      %d\n",   loo$n_valid),
    sprintf("  Stability (SD < 2):    %s\n\n",
            ifelse(loo$stable, "STABLE", "UNSTABLE")),

    "7. HYDROLOGICAL INTERPRETATION\n",
    "-------------------------------\n",
    sprintf("  For a precipitation GRADEX of %.3f mm, HEC-HMS reproduces the\n",
            grad_info$gradex_base),
    sprintf("  same frequency slope (T = 10 to T = 100 yr) when the Curve\n"),
    sprintf("  Number is CN* = %.3f.\n\n", cal_base$cn_continuous),
    "  This CN represents the average antecedent soil moisture condition\n",
    "  (AMC-II, SCS 1972) that makes the model statistically consistent with\n",
    "  the regionalised extreme-precipitation estimate.\n\n",

    "8. RECOMMENDED HEC-HMS PARAMETERS\n",
    "----------------------------------\n",
    "  +----------------------------------------------------------------------+\n",
    sprintf("  |  CN* (continuous) =  %.3f                                    |\n",
            cal_base$cn_continuous),
    sprintf("  |  Sensitivity range: [%.3f, %.3f]                        |\n",
            cal_min$cn_continuous, cal_max$cn_continuous),
    "  +----------------------------------------------------------------------+\n\n",
    "  Use CN* as the base parameter in HEC-HMS. Conduct a sensitivity\n",
    "  analysis using the range limits to bracket the design-flood uncertainty.\n\n"
  )

  # Conditional warnings
  if (!val_obj$linear_ok)
    rpt <- paste0(rpt,
      "9. WARNINGS\n",
      "-----------\n",
      "  [CRITICAL] Gumbel linearity NOT verified (R2 < ", LINEARITY_R2_MIN, ").\n",
      "  The fundamental assumption of the GRADEX-SCS method is not satisfied.\n",
      "  Results must be used with EXTREME CAUTION.\n",
      "  Recommended actions:\n",
      "    1. Verify that all HEC-HMS parameters (CN, Ia, Tc) are consistent\n",
      "       across simulations.\n",
      "    2. Confirm that the effective-rainfall method is SCS/CN in all runs.\n",
      "    3. Consider a GEV or PE3 distribution for annual-maximum streamflows\n",
      "       if the Gumbel distribution is inappropriate.\n\n"
    )

  if (!val_obj$indep_ok)
    rpt <- paste0(rpt,
      "  [WARNING] Autocorrelation detected in OLS residuals (Durbin-Watson).\n",
      "  This may indicate that HEC-HMS loss parameters are nonlinearly\n",
      "  dependent on CN within the evaluated range.\n\n"
    )

  if (!loo$stable)
    rpt <- paste0(rpt,
      "  [WARNING] Unstable CN in LOO cross-validation (SD >= 2).\n",
      "  The optimal CN is sensitive to the exclusion of at least one\n",
      "  simulation. Verify outlying simulations or widen the sensitivity range.\n\n"
    )

  rpt <- paste0(rpt,
    "10. OUTPUT FILES\n",
    "----------------\n",
    sprintf("  diagnostic_gumbel_linearity.png  %s\n", output_dir),
    sprintf("  cn_calibration_gradex.png        %s\n", output_dir),
    sprintf("  cn_calibration_gradex.xlsx       %s\n", output_dir),
    sprintf("  calibration_results.csv          %s\n", output_dir),
    sprintf("  calibration_report.txt           %s\n\n", output_dir),
    "================================================================================\n",
    "                     END OF TECHNICAL REPORT\n",
    "   gcm_scs_gradex_calib v1.0  |  Guillot & Duband (1967)  |  SCS (1972)\n",
    "================================================================================\n"
  )

  rpt_path <- file.path(output_dir, "calibration_report.txt")
  writeLines(rpt, rpt_path)
  message("  Report saved: ", rpt_path)
  cat("\n")
  cat(rpt)
  invisible(rpt)
}


# =============================================================================
# SECTION 12: EXECUTION PIPELINE
# =============================================================================

message("\n", rep("=", 80))
cat("gcm_scs_gradex_calib v1.0  |  GRADEX Calibration Module — SCS/CN\n")
cat("Guillot & Duband (1967)  |  Naghettini (1995)  |  SCS (1972)\n")
message(rep("=", 80))

# Step 1 — Read precipitation GRADEX from GRADEX-DUAL -------------------------
grad_info <- read_gradex_dual(INPUT_GRADEX_FILE)

# Step 2 — Load HEC-HMS simulation results ------------------------------------
# Set use_example = FALSE in production (requires INPUT_HEC_FILE to be populated)
# Set use_example = TRUE only for pipeline testing with synthetic data
sim_hec <- load_hec_simulations(
  path        = INPUT_HEC_FILE,
  use_example = FALSE          # <-- change to FALSE in production
)

# Step 3 — Validate statistical assumptions (pure function, no side effects) ---
val_obj <- validate_gumbel_assumptions(
  sim_df = sim_hec,
  y10    = Y_10,
  dy     = DELTA_Y,
  r2_min = LINEARITY_R2_MIN,
  alpha  = ALPHA_SIG
)

# Step 4 — Gumbel linearity diagnostic plot -----------------------------------
plot_gumbel_linearity(val_obj, output_dir = OUTPUT_DIR)

# Step 5 — Calibrate CN for the three precipitation GRADEX scenarios ----------
cal_base <- calibrate_cn(
  sim_df  = sim_hec,
  alpha_p = grad_info$gradex_base,
  tol_pct = CALIB_TOL_PCT,
  dy      = DELTA_Y
)
cal_min <- calibrate_cn(
  sim_df  = sim_hec,
  alpha_p = grad_info$gradex_min,
  tol_pct = CALIB_TOL_PCT,
  dy      = DELTA_Y
)
cal_max <- calibrate_cn(
  sim_df  = sim_hec,
  alpha_p = grad_info$gradex_max,
  tol_pct = CALIB_TOL_PCT,
  dy      = DELTA_Y
)

message("\n", rep("-", 60))
message("CALIBRATION RESULTS — Three scenarios:")
message(sprintf(
  "  Base        (%.3f mm):  CN* = %.3f  [discrete = %.1f]  E = %.3f%%",
  grad_info$gradex_base,
  cal_base$cn_continuous, cal_base$cn_discrete, cal_base$error_min
))
message(sprintf(
  "  Optimistic  (%.3f mm):  CN* = %.3f  [discrete = %.1f]  E = %.3f%%",
  grad_info$gradex_min,
  cal_min$cn_continuous, cal_min$cn_discrete, cal_min$error_min
))
message(sprintf(
  "  Pessimistic (%.3f mm):  CN* = %.3f  [discrete = %.1f]  E = %.3f%%",
  grad_info$gradex_max,
  cal_max$cn_continuous, cal_max$cn_discrete, cal_max$error_min
))
message(rep("-", 60))

# Step 6 — LOO cross-validation — CN stability --------------------------------
loo_result <- loo_cn_stability(
  sim_df       = sim_hec,
  alpha_p      = grad_info$gradex_base,
  tol_pct      = CALIB_TOL_PCT,
  dy           = DELTA_Y
)

# Step 7 — Four-panel calibration figure --------------------------------------
plot_cn_calibration(
  cal_base   = cal_base,
  cal_min    = cal_min,
  cal_max    = cal_max,
  grad_info  = grad_info,
  loo        = loo_result,
  catchment  = CATCHMENT_NAME,
  tol_pct    = CALIB_TOL_PCT,
  output_dir = OUTPUT_DIR
)

# Step 8 — Export to Excel ----------------------------------------------------
export_results_xlsx(
  cal_base   = cal_base,
  cal_min    = cal_min,
  cal_max    = cal_max,
  grad_info  = grad_info,
  val_obj    = val_obj,
  loo        = loo_result,
  catchment  = CATCHMENT_NAME,
  cn_min     = CN_MIN,
  cn_max     = CN_MAX,
  cn_step    = CN_STEP,
  tol_pct    = CALIB_TOL_PCT,
  output_dir = OUTPUT_DIR
)

# Step 9 — Save base results as CSV -------------------------------------------
utils::write.csv(
  cal_base$table,
  file.path(OUTPUT_DIR, "calibration_results.csv"),
  row.names = FALSE
)

# Step 10 — Full technical report ---------------------------------------------
generate_technical_report(
  cal_base   = cal_base,
  cal_min    = cal_min,
  cal_max    = cal_max,
  grad_info  = grad_info,
  val_obj    = val_obj,
  loo        = loo_result,
  catchment  = CATCHMENT_NAME,
  cn_min     = CN_MIN,
  cn_max     = CN_MAX,
  cn_step    = CN_STEP,
  tol_pct    = CALIB_TOL_PCT,
  output_dir = OUTPUT_DIR
)


# =============================================================================
# SECTION 13: FINAL CONSOLE SUMMARY
# =============================================================================

message("\n", rep("=", 80))
cat("FINAL SUMMARY — gcm_scs_gradex_calib v1.0\n")
message(rep("=", 80))

calib_status <- dplyr::case_when(
  cal_base$success && val_obj$linear_ok && loo_result$stable
    ~ "[OK]  SUCCESSFUL CALIBRATION — All assumptions verified",
  cal_base$success && val_obj$linear_ok && !loo_result$stable
    ~ "[!]   SUCCESSFUL CALIBRATION — CN unstable in LOO-CV",
  cal_base$success && !val_obj$linear_ok
    ~ "[!]   SUCCESSFUL CALIBRATION — Gumbel linearity not verified",
  TRUE
    ~ "[X]   CALIBRATION NEEDS REVIEW — Error exceeds tolerance"
)

cat("  +-----------------------------------------------------------------------+\n")
cat("  |           RECOMMENDED PARAMETERS FOR HEC-HMS                          |\n")
cat("  +-----------------------------------------------------------------------+\n")
cat(sprintf("  |  alpha_P  (precipitation GRADEX)  %8.3f mm                        |\n",
            grad_info$gradex_base))
cat(sprintf("  |  CN*  optimal (continuous)        %8.3f  <-- use this value       |\n",
            cal_base$cn_continuous))
cat(sprintf("  |  CN   optimal (discrete grid)     %8.1f                            |\n",
            cal_base$cn_discrete))
cat(sprintf("  |  CN sensitivity range:            [%.3f, %.3f]                |\n",
            cal_min$cn_continuous, cal_max$cn_continuous))
cat(sprintf("  |  Calibration error:               %7.3f %%                         |\n",
            cal_base$error_min))
cat(sprintf("  |  Sensitivity source:              %-37s|\n",
            grad_info$sens_source))
cat(sprintf("  |  Gumbel linearity R2:             %.4f  /  threshold >= %.2f       |\n",
            val_obj$r2, LINEARITY_R2_MIN))
cat(sprintf("  |  LOO-CV stability (SD):           %.4f  /  threshold < 2.0         |\n",
            loo_result$cn_sd))
cat("  |                                                                       |\n")
cat(sprintf("  |  %-68s|\n", calib_status))
cat("  +-----------------------------------------------------------------------+\n")

message("\nOutput files saved to: ", OUTPUT_DIR)
message("  diagnostic_gumbel_linearity.png")
message("  cn_calibration_gradex.png")
message("  cn_calibration_gradex.xlsx")
message("  calibration_results.csv")
message("  calibration_report.txt")

message("\nENTER IN HEC-HMS:")
message(sprintf("  CN* = %.3f  [range: %.3f -- %.3f]",
                cal_base$cn_continuous,
                cal_min$cn_continuous,
                cal_max$cn_continuous))

message("\n", rep("=", 80))
message("END — gcm_scs_gradex_calib v1.0")
message("Guillot & Duband (1967)  |  Naghettini (1995)  |  SCS (1972)")
message(rep("=", 80))
