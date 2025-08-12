# 🚀 COMANDOS PRINCIPALES DEL PROYECTO

## ✅ ESTADO ACTUAL
- ✅ **Docker ejecutado exitosamente**
- ✅ **Modelo entrenado**: 67 equipos (46 train, 21 test)
- ✅ **Datos balanceados**: 35.8% Needs Focus, 34.3% Elite, 25.4% Good, 4.5% Fair
- ✅ **Validación robusta**: 21 equipos NUNCA vistos por el modelo
- ✅ **Calidad**: Silhouette Score 0.353 (Buena)

---

## 🎯 COMANDOS PRINCIPALES

### 1️⃣ **DASHBOARD INTERACTIVO** (Principal)
```bash
python dashboard_enhanced.py
```
- **URL**: http://localhost:8051
- **Qué puedes ver**:
  - 📈 Radar Charts por equipo
  - 🔥 Heatmaps de correlaciones  
  - 📅 Tendencias temporales
  - 🎯 Benchmarks industriales
  - 👥 Similaridad entre equipos
  - 🔍 Análisis de clusters

### 2️⃣ **MLflow UI** (Experimentos)
```bash
mlflow ui --host 0.0.0.0 --port 5000
```
- **URL**: http://localhost:5000
- **Qué puedes ver**:
  - 📊 Experimentos y métricas
  - 📁 Modelos registrados
  - 📈 Comparación de entrenamientos
  - 📄 Artefactos generados

### 3️⃣ **VALIDAR CON DATOS NO VISTOS**
```bash
python test_model_predictions.py
```
- **Qué hace**: Evalúa el modelo con los 21 equipos que NUNCA vio
- **Genera**: `data/test_results/test_predictions_YYYYMMDD_HHMMSS.csv`
- **Métricas**: Silhouette, Calinski-Harabasz, distribución de clusters

### 4️⃣ **PREDECIR EQUIPOS NUEVOS**
```bash
# Ejemplos predefinidos
python predict_new_teams.py elite     # Equipo de alto rendimiento
python predict_new_teams.py good      # Equipo promedio bueno
python predict_new_teams.py poor      # Equipo problemático

# Equipo personalizado
python predict_new_teams.py 3.5 20.0 2.0 0.5 1.2 "Mi Equipo"
#                           ^    ^    ^    ^    ^
#                           |    |    |    |    └─ Deployment frequency (deploys/día)
#                           |    |    |    └──────── Deploy time (horas)
#                           |    |    └─────────────── Review time (horas)
#                           |    └──────────────────── Cycle time (horas)
#                           └───────────────────────── PR size (horas de coding)
```

### 5️⃣ **RE-ENTRENAR MODELO** (Con nuevos datos)
```bash
# Opción A: Docker completo (Recomendado)
docker-compose up --build

# Opción B: Solo entrenamiento local
python train_balanced_mlflow.py
```

---

## 📊 ARCHIVOS IMPORTANTES GENERADOS

### 📄 **Datos Procesados**
- `data/clusters_output_balanced.csv` - Datos principales con clasificación
- `data/history_balanced/clusters_YYYY-MM.csv` - Historial mensual
- `data/test_results/` - Validaciones con datos no vistos

### 🔬 **Experimentos MLflow**
- `mlruns/` - Todos los experimentos y modelos
- `insights_balanced.txt` - Resumen de insights

---

## 🔍 ANÁLISIS ESPECÍFICOS

### 📈 **Ver Equipos Problemáticos**
```bash
# En CSV
grep "Needs Focus" data/clusters_output_balanced.csv

# Análisis detallado
python -c "
import pandas as pd
df = pd.read_csv('data/clusters_output_balanced.csv')
problematic = df[df['enhanced_categoria'] == 'Needs Focus']
print(problematic[['equipo', 'recommendations']].head(10))
"
```

### 🌟 **Ver Equipos Elite**
```bash
# En CSV
grep "Elite performers" data/clusters_output_balanced.csv

# Análisis detallado
python -c "
import pandas as pd
df = pd.read_csv('data/clusters_output_balanced.csv')
elite = df[df['enhanced_categoria'] == 'Elite performers']
print(elite[['equipo', 'pr_size', 'cycle_time', 'deployment_frequency']].head(10))
"
```

### 📊 **Distribución Completa**
```bash
python -c "
import pandas as pd
df = pd.read_csv('data/clusters_output_balanced.csv')
print('📊 Distribución por categoría:')
print(df['enhanced_categoria'].value_counts())
print('\n🚨 Patrones problemáticos:')
problematic = df['recommendations'].str.contains('problemáticos', na=False).sum()
print(f'   {problematic} equipos ({(problematic/len(df))*100:.1f}%)')
"
```

---

## 🚨 COMANDOS DE MANTENIMIENTO

### 🔄 **Reiniciar Dashboard**
```bash
pkill -f dashboard_enhanced
python dashboard_enhanced.py
```

### 🧹 **Limpiar MLflow**
```bash
rm -rf mlruns/
mkdir mlruns
python train_balanced_mlflow.py
```

### 🐳 **Comandos Docker**
```bash
# Ver logs
docker-compose logs -f

# Parar servicios
docker-compose down

# Reiniciar
docker-compose restart
```

---

## 🎯 PRÓXIMOS PASOS RECOMENDADOS

1. **📊 Explora el Dashboard**: Ve a http://localhost:8051
2. **🔍 Analiza equipos específicos**: Busca tu equipo en el dashboard
3. **📈 Revisa tendencias**: Ve la pestaña "Tendencias Temporales"
4. **🎯 Benchmarks**: Compara con estándares industriales
5. **🔮 Predice equipos nuevos**: Usa `predict_new_teams.py` para evaluar equipos

---

🚀 **¡Tu sistema DevOps está completamente operativo!** 🎯