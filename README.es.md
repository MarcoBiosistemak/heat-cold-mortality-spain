# Muertes por calor y frío en España: código y datos

*[English version](README.md)*

Este repositorio acompaña a dos artículos:

1. **Muertes por calor y frío en España, 2015–2026: cuántas, cómo lo sabemos y con qué seguridad.**
2. **¿Qué días deberían activar una alerta por calor? Comparación de umbrales de temperatura y predicciones de muertes en las 52 provincias de España, 2023–2026.**

Autores: Marco Capó y Ane Fullaondo, Biosistemak (Bilbao).

Todos los datos son abiertos y las muertes son recuentos diarios por provincia: aquí no hay datos personales.

## Qué hay en cada carpeta

| Carpeta | Contenido |
|---|---|
| `papers/` | Los datos de cada figura de los artículos (ficheros CSV pequeños) y los programas que las dibujan |
| `heatmort/` | El programa en Python: descargas, temperatura ponderada por población, modelo estadístico, aprendizaje automático, simulaciones, alertas y predicciones |
| `R/` | El modelo estadístico de referencia en R |
| `analyses/` | Análisis adicionales que leen los resultados del programa |
| `inputs/` | Umbrales oficiales de calor por zona (2026 y anteriores) y número de alertas emitidas en 2025 (Ministerio de Sanidad) |
| `configs/` | Todas las opciones del análisis, en un fichero |
| `slurms/` | Trabajos para ejecutarlo todo en un clúster |
| `docs/` | Cómo ejecutarlo, fuentes de datos y cómo adaptarlo a otro país |
| `tests/` | Pruebas automáticas, con datos inventados |

## Volver a dibujar las figuras (un minuto)

Hace falta Python 3.10 o posterior.

```bash
pip install numpy pandas matplotlib
python papers/1_burden/make_figures.py
python papers/2_alerts/make_figures.py
```

## Repetir el estudio completo

Necesita decenas de gigabytes de descargas y un clúster: véase [`docs/RUNNING.md`](docs/RUNNING.md) (en inglés). Hacen falta claves gratuitas (Copernicus, ECMWF y
AEMET). **Guárdalas en tu carpeta personal, nunca en esta.**

## Licencia

Código: MIT. Los datos conservan la licencia de sus fuentes, que figuran en [`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md).
