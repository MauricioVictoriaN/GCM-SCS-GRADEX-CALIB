# GCM SCS GRADEX CALIB v1.0: Módulo de Calibración del Número de Curva (CN)

**Autor:** Mauricio Javier Victoria Niño
**ORCID:** 0009-0003-4328-5691
**Estatus:** Investigador Independiente

## Descripción
Este repositorio contiene el código en R para la calibración del Número de Curva (CN) del modelo SCS/HEC-HMS. El módulo implementa la teoría asintótica GRADEX y el principio de igualdad de pendientes, integrándose con los resultados de **GRADEX-DUAL v1.0**.

## Características Técnicas
- Calibración mediante búsqueda en malla refinada con interpolación spline cúbica y optimización de Brent.
- Verificación de supuestos: Regresión OLS (linealidad Gumbel), Shapiro-Wilk y Durbin-Watson.
- Análisis de estabilidad mediante validación cruzada Leave-One-Out (LOO-CV).

## Estado del Proyecto
Este repositorio es **PRIVADO** y contiene propiedad intelectual en proceso de revisión por pares para su publicación científica.

## Licencia y Autoría
© 2024 Mauricio Javier Victoria Niño. Todos los derechos reservados. El código fuente se liberará tras la aceptación del artículo asociado.
