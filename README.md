# Clasificación, reducción de dimensionalidad y clustering

Tarea 2 del curso **Análisis de Datos** (Universidad de Concepción, 2025). Trabajo en pareja: Joaquín San Martín y Mario Salgado Orellana.

Dos problemas de machine learning con scikit-learn:

1. **Clasificación:** predecir si un estudiante es adicto a las redes sociales, comparando **regresión logística** y **random forest**.
2. **Reducción de dimensionalidad y clustering:** comparar **PCA**, **UMAP** y **t-SNE** sobre 1.000 canciones de Spotify y agruparlas con **K-Means**.

**Tecnologías:** Python, pandas, NumPy, Matplotlib, seaborn, scikit-learn, UMAP y Jupyter.

## Problema 1: adicción a redes sociales

Encuesta a 705 estudiantes de 16 a 25 años de distintos países, con su uso diario de redes sociales, horas de sueño, salud mental y un puntaje de adicción de 1 a 10. Se considera adicto a quien tiene un puntaje de 6 o más (el 66,5 % de la muestra).

- **Exploración:** a más horas de uso diario, menos horas de sueño (correlación de **−0,76**), y quienes tienen mayor puntaje de adicción duermen menos.
- **Modelos:** regresión logística y random forest con 7 variables (edad, sexo, nivel académico, uso diario, horas de sueño, salud mental y conflictos por redes sociales), 70 % entrenamiento y 30 % prueba, más validación cruzada de 5 folds.

| Métrica | Regresión logística | Random forest |
|---|---|---|
| Accuracy | 0,98 | 0,98 |
| Precisión (adictos) | 1,00 | 0,99 |
| Recall (adictos) | 0,96 | 0,98 |
| AUC | 0,99 | 1,00 |
| AUC promedio en validación cruzada | 0,989 | 0,993 |

Los dos modelos rinden casi igual. Random forest detecta a más adictos (mayor recall) y la regresión logística es más fácil de interpretar.

![Correlaciones entre sueño, uso diario y adicción](figuras/p1_correlaciones.png)

## Problema 2: canciones de Spotify

1.000 canciones con 15 variables numéricas (popularidad, seguidores del artista, duración, bailabilidad, energía, acústica, instrumentalidad, tempo, etc.), estandarizadas antes de reducirlas.

- **Reducción de dimensionalidad:** PCA necesita unas **10 de 15 componentes** para conservar el 90 % de la varianza. **UMAP** separa los grupos de canciones mucho mejor que PCA, y de forma más estable que t-SNE, así que se usó para el clustering, con 4 dimensiones.
- **Clustering:** K-Means con K de 2 a 10, eligiendo K con el *Silhouette Score*. El mejor fue **K = 4 (0,697)**. Las inicializaciones `k-means++` y `random` dieron el mismo puntaje, y `k-means++` fue más rápida.
- **Grupos encontrados:** pop comercial y bailable; canciones bailables en modo menor, de tono más emocional; éxitos de artistas muy populares (más de 100 millones de seguidores); y temas instrumentales, acústicos y poco populares.

![PCA vs UMAP](figuras/p2_pca_umap.png)

![Clusters de K-Means sobre UMAP](figuras/p2_clusters_kmeans_umap.png)

## Limitaciones

- En el problema 1, las métricas tan altas indican que las variables separan casi perfectamente a los adictos en este dataset, que es pequeño (705 respuestas). No asegura el mismo desempeño con otra población.
- En el problema 2, el *Silhouette Score* se calculó en el espacio de UMAP, que tiende a formar grupos compactos, así que sobreestima la separación respecto de los datos originales.

## Estructura

```
├── problema1_clasificacion_adiccion_redes_sociales.ipynb
├── problema2_reduccion_dimensionalidad_y_clustering.ipynb
├── datos/          P1_Adiccion-RRSS.csv y P2_Spotify.csv (entregados por el curso)
└── figuras/        figuras usadas en este README
```

## Cómo correrlo

```bash
pip install -r requirements.txt
```

Abre los notebooks desde la raíz del repositorio; leen los datos desde `datos/`. Python 3.12.
