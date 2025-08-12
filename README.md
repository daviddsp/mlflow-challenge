# 🚀 MLflow DevOps Clustering - Versión Balanceada

Sistema de clustering inteligente para equipos DevOps con MLflow, análisis temporal y benchmarks industriales.

## 📊 Características

- **🎯 Clustering Balanceado**: Train/Test split estratificado por categorías
- **📈 Datos Temporales Reales**: Procesamiento de parquet files con fechas reales
- **🏭 Benchmarks Industriales**: Clasificación basada en estándares de la industria
- **🚨 Detección de Patrones Problemáticos**: Identifica PRs grandes con revisión superficial
- **📊 Dashboard Interactivo**: 6 tabs con análisis avanzados
- **🔬 MLflow Integration**: Tracking completo de experimentos y modelos

## 🎯 Categorías de Performance

- **Elite Performers**: Los mejores equipos en todos los aspectos
- **Good Performers**: Buen rendimiento general con margen de mejora
- **Fair Performers**: Rendimiento promedio, requiere mejora
- **Needs Focus**: Equipos con patrones problemáticos detectados

## 🚨 Patrones Problemáticos Detectados

- ⚠️ **PRs grandes + revisión superficial**: Riesgo de bugs o deuda técnica
- ⚠️ **Desarrollo lento + deploy eficiente**: Bottleneck en coding/review  
- ⚠️ **Revisión ineficiente**: Revisión más larga que desarrollo
- ⚠️ **Baja frecuencia de deploy**: Menos de 0.1 deploys/día

## 🐳 Ejecución con Docker

```bash
# Levantar aplicación completa
docker-compose up --build

# Accesos:
# 🌐 MLflow UI: http://localhost:5500
# 📊 Dashboard: http://localhost:8050
```

## 🏠 Ejecución Local

```bash
# 1. Instalar dependencias
pip install -r requirements_docker.txt

# 2. Entrenar modelo
python train_balanced_mlflow.py

# 3. Ejecutar dashboard
python dashboard_enhanced.py
```

## 📂 Estructura del Proyecto

```
├── 🤖 train_balanced_mlflow.py    # Script principal de entrenamiento
├── 📊 dashboard_enhanced.py       # Dashboard interactivo
├── 🔧 advanced_analytics.py       # Funciones de análisis avanzado
├── 🐳 docker-compose.yml          # Orquestación Docker
├── 🐳 Dockerfile                  # Imagen Docker
├── 📦 requirements_docker.txt     # Dependencias
├── 📁 data/
│   ├── clusters_output_balanced.csv    # Datos finales procesados
│   └── history_balanced/              # Historial temporal
├── 📁 devlake_parquet_backup/          # Datos fuente (parquet)
├── 📁 mlruns/                          # Experimentos MLflow
└── 📄 insights_balanced.txt            # Resumen de insights
```

## 📊 Datos de Salida

### `clusters_output_balanced.csv`
Contiene para cada equipo:
- Métricas DevOps: `pr_size`, `cycle_time`, `review_time`, `deploy_time`, `deployment_frequency`
- Benchmarks: `enhanced_performance_score`, `enhanced_categoria`
- Clustering: `cluster`, `categoria_final`
- Recomendaciones: `recommendations`
- Fechas reales: `created_at`, `fecha_min`, `fecha_max`

## 🎛️ Dashboard - 6 Tabs Interactivos

1. **📊 Resumen de Clusters**: Distribución y métricas generales
2. **👥 Análisis por Equipo**: Comparaciones detalladas
3. **🔍 Equipos Similares**: Análisis de similitud y distancias
4. **📈 Tendencias Temporales**: Evolución mensual de métricas
5. **🔄 Evolución de Clusters**: Cambios de categoría en el tiempo
6. **🏭 Benchmarks Industriales**: Análisis de patrones problemáticos

## 🔬 MLflow Tracking

El sistema registra automáticamente:
- **Parámetros**: Features, algoritmo, número de clusters
- **Métricas**: Silhouette score, Calinski-Harabasz, distribución balanceada
- **Modelos**: Pipeline completo (Scaler + KMeans)
- **Artefactos**: Datos procesados, insights de benchmarks

## 🎯 Mejoras Implementadas

### ✅ **Entrenamiento Balanceado**
- Train/Test split 70%/30% estratificado
- Evaluación en conjunto de prueba
- Clasificación más estricta y realista

### ✅ **Detección de Problemas**
- Análisis específico del patrón: "PR grande + revisión rápida"
- Penalizaciones por patrones problemáticos
- Recomendaciones automáticas

### ✅ **Datos Temporales Reales**
- Procesamiento de parquet files con fechas reales
- Período: 2024-10-13 a 2025-07-18
- Agregación por equipo y mes

### ✅ **MLflow Completo**
- Tracking de experimentos
- Registro de modelos versionado
- Artifacts para reproducibilidad

## 📈 Resultados Típicos

```
📊 67 equipos clasificados con distribución balanceada
🎯 Benchmarks industriales aplicados exitosamente  
🚨 ~25% equipos con patrones problemáticos detectados
📊 Métricas de evaluación (test set):
   Silhouette Score: ~0.35-0.45
   Calinski-Harabasz Score: ~50-70
```

## 🔧 Configuración

### Docker
- **MLflow UI**: Puerto 5500
- **Dashboard**: Puerto 8050
- **Volúmenes**: Código, datos y mlruns montados

### Local
- **MLflow UI**: http://localhost:5000
- **Dashboard**: http://localhost:8051

---

**💡 Consejo**: El sistema está optimizado para detectar patrones problemáticos específicos como PRs grandes con revisiones superficiales, exactamente como solicitaste.