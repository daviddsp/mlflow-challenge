# 🚀 GUÍA COMPLETA DE USO DEL PROYECTO DEVOPS CLUSTERING

## 📋 RESUMEN DEL PROYECTO
Sistema completo de análisis y clustering DevOps que:
- ✅ Entrena modelos con datos temporales reales
- ✅ Aplica benchmarks industriales balanceados
- ✅ Separa datos train/test para validación robusta
- ✅ Detecta patrones problemáticos automáticamente
- ✅ Proporciona dashboard interactivo
- ✅ Integra con MLflow para tracking de experimentos

## 🎯 FLUJO DE TRABAJO RECOMENDADO

### 1. 🔄 ENTRENAR EL MODELO (Cada vez que tengas datos nuevos)

```bash
# Opción A: Con Docker (Recomendado)
docker-compose up --build

# Opción B: Local (si Docker no funciona)
python train_balanced_mlflow.py
```

**¿Qué hace esto?**
- Carga datos desde `devlake_parquet_backup/`
- Aplica limpieza y transformaciones DevOps
- Entrena modelo con separación 70/30 train/test
- Guarda modelo en MLflow
- Genera `data/clusters_output_balanced.csv`

### 2. 📊 VER EL DASHBOARD INTERACTIVO

```bash
# Iniciar dashboard
python dashboard_enhanced.py

# Abrir en navegador:
# http://localhost:8051
```

**¿Qué puedes ver?**
- 📈 **Radar Charts**: Performance por equipo
- 🔥 **Heatmaps**: Correlaciones entre métricas
- 📅 **Tendencias Temporales**: Evolución de equipos
- 🎯 **Benchmarks Industriales**: Categorías y patrones
- 👥 **Similaridad de Equipos**: Equipos parecidos
- 🔍 **Análisis de Clusters**: Distribución y características

### 3. 🧪 MLflow UI (Seguimiento de Experimentos)

```bash
# Iniciar MLflow UI
mlflow ui --host 0.0.0.0 --port 5000

# Abrir en navegador:
# http://localhost:5000
```

**¿Qué puedes ver?**
- 📊 Métricas de calidad (Silhouette, Calinski-Harabasz)
- 📁 Artefactos (datos procesados, insights)
- 🔄 Historial de entrenamientos
- 📈 Comparación entre experimentos

### 4. 🔬 VALIDAR CON DATOS NO VISTOS

```bash
# Evaluar modelo en datos de test
python test_model_predictions.py
```

**¿Qué obtienes?**
- 📊 Métricas en datos que el modelo NUNCA vio
- 📄 Archivo: `data/test_results/test_predictions_YYYYMMDD_HHMMSS.csv`
- 🎯 Análisis de precisión por categoría
- 📈 Distribución de clusters predichos

### 5. 🔮 PREDECIR EQUIPOS NUEVOS

```bash
# Ejemplos predefinidos
python predict_new_teams.py elite      # Equipo de alto rendimiento
python predict_new_teams.py good       # Equipo promedio bueno
python predict_new_teams.py poor       # Equipo problemático

# Equipo personalizado
python predict_new_teams.py 3.5 20.0 2.0 0.5 1.2 "Mi Equipo"
#                           ^    ^    ^    ^    ^
#                           |    |    |    |    └─ Deployment frequency (deploys/día)
#                           |    |    |    └──────── Deploy time (horas)
#                           |    |    └─────────────── Review time (horas)
#                           |    └──────────────────── Cycle time (horas)
#                           └───────────────────────── PR size (horas de coding)
```

## 🗂️ ESTRUCTURA DE ARCHIVOS IMPORTANTES

```
📦 mlflow-projects/
├── 🔧 SCRIPTS PRINCIPALES
│   ├── train_balanced_mlflow.py       # Entrenamiento principal
│   ├── dashboard_enhanced.py          # Dashboard interactivo
│   ├── test_model_predictions.py      # Validación con test data
│   └── predict_new_teams.py          # Predicciones individuales
│
├── 📊 DATOS
│   ├── devlake_parquet_backup/        # Datos originales temporales
│   ├── data/
│   │   ├── clusters_output_balanced.csv      # Resultados balanceados
│   │   ├── history_balanced/                 # Historial por mes
│   │   └── test_results/                     # Validaciones
│   └── mlruns/                        # Experimentos MLflow
│
├── 🐳 DOCKER
│   ├── docker-compose.yml            # Orquestación completa
│   ├── Dockerfile                    # Imagen base
│   └── requirements_docker.txt       # Dependencias
│
└── 📚 DOCUMENTACIÓN
    ├── README.md                     # Descripción general
    ├── GUIA_DE_USO_COMPLETA.md      # Esta guía
    └── COMO_USAR_DATOS_TEST.md      # Detalles de validación
```

## 🎯 CASOS DE USO ESPECÍFICOS

### A) **ANÁLISIS MENSUAL DE EQUIPOS**

```bash
# 1. Entrenar con datos más recientes
docker-compose up --build

# 2. Ver tendencias en dashboard
python dashboard_enhanced.py
# → Ir a pestaña "Tendencias Temporales"

# 3. Comparar con mes anterior
ls data/history_balanced/
```

### B) **EVALUACIÓN DE EQUIPO NUEVO**

```bash
# 1. Obtener métricas del equipo nuevo:
# - PR Size promedio en horas
# - Cycle Time promedio en horas  
# - Review Time promedio en horas
# - Deploy Time promedio en horas
# - Deployment Frequency (deploys por día)

# 2. Hacer predicción
python predict_new_teams.py [métricas] "Nombre del Equipo"

# 3. Comparar con benchmarks industriales
```

### C) **IDENTIFICAR EQUIPOS PROBLEMÁTICOS**

```bash
# 1. Ver dashboard
python dashboard_enhanced.py
# → Ir a "Benchmarks Industriales"
# → Buscar equipos "Needs Focus"

# 2. Analizar patrones específicos
grep "Patrones problemáticos" data/clusters_output_balanced.csv

# 3. Ver recomendaciones detalladas
python -c "
import pandas as pd
df = pd.read_csv('data/clusters_output_balanced.csv')
problematic = df[df['enhanced_categoria'] == 'Needs Focus']
print(problematic[['equipo', 'recommendations']].to_string())
"
```

### D) **COMPARAR RENDIMIENTO ENTRE EQUIPOS**

```bash
# 1. Abrir dashboard
python dashboard_enhanced.py
# → Ir a "Similaridad de Equipos"

# 2. Buscar equipos similares a uno específico
# → Usar filtros en dashboard

# 3. Análisis programático
python -c "
import pandas as pd
df = pd.read_csv('data/clusters_output_balanced.csv')
elite = df[df['enhanced_categoria'] == 'Elite performers']
print('🌟 Equipos Elite:')
print(elite[['equipo', 'pr_size', 'cycle_time', 'deployment_frequency']].head())
"
```

## ⚙️ CONFIGURACIÓN Y PERSONALIZACIÓN

### 📏 **Ajustar Benchmarks Industriales**
Edita `train_balanced_mlflow.py` líneas 95-115:
```python
elite_thresholds = {
    'pr_size': 2.0,        # Horas máximas para PR elite
    'cycle_time': 24.0,    # Horas máximas para ciclo elite
    'review_time': 4.0,    # Horas máximas para review elite
    'deploy_time': 1.0,    # Horas máximas para deploy elite
    'deployment_frequency': 1.0  # Deploys mínimos por día
}
```

### 🎨 **Personalizar Dashboard**
Edita `dashboard_enhanced.py`:
- Colores: líneas 200-220
- Métricas mostradas: líneas 300-400
- Filtros: líneas 500-600

### 🔄 **Automatizar Entrenamientos**
```bash
# Crear script de automatización
echo '#!/bin/bash
cd /path/to/mlflow-projects
docker-compose up --build
python test_model_predictions.py
' > auto_train.sh

chmod +x auto_train.sh

# Programar con cron (cada lunes a las 9 AM)
# 0 9 * * 1 /path/to/auto_train.sh
```

## 🚨 TROUBLESHOOTING

### ❌ **"No hay datos para mostrar" en Dashboard**
```bash
# Verificar archivos
ls -la data/
head data/clusters_output_balanced.csv

# Re-entrenar si necesario
python train_balanced_mlflow.py
```

### ❌ **Error de MLflow**
```bash
# Limpiar MLflow
rm -rf mlruns/
mkdir mlruns

# Re-entrenar
python train_balanced_mlflow.py
```

### ❌ **Docker no inicia**
```bash
# Verificar Docker
docker --version
docker-compose --version

# Alternativa local
python train_balanced_mlflow.py
python dashboard_enhanced.py
```

## 📈 MÉTRICAS DE CALIDAD

### ✅ **Buenas Métricas**
- **Silhouette Score > 0.3**: Clusters bien definidos
- **Distribución balanceada**: No más del 50% en una categoría
- **Patrones detectados**: >20% equipos con recomendaciones específicas

### ⚠️ **Señales de Alerta**
- **Silhouette Score < 0.2**: Clusters poco definidos
- **Todos en una categoría**: Thresholds mal calibrados
- **Sin patrones problemáticos**: Detección muy permisiva

## 🎯 PRÓXIMOS PASOS

1. **📊 Monitoreo Continuo**: Entrenar mensualmente
2. **🔍 Análisis Específico**: Equipos de interés particular
3. **📈 Mejora Iterativa**: Ajustar benchmarks según feedback
4. **🤖 Automatización**: Scripts para equipos nuevos
5. **📱 Alertas**: Notificaciones para equipos problemáticos

---
🚀 **¡Tu sistema DevOps está listo para análisis avanzado!** 🎯