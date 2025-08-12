# 🐳 PASOS PARA EJECUTAR EN DOCKER

## 🚀 EJECUCIÓN COMPLETA EN DOCKER

### 📋 PASO 1: Verificar Prerequisites
```bash
# Verificar que Docker esté corriendo
docker --version
docker-compose --version

# Verificar que tengas los datos
ls devlake_parquet_backup/
```

### 🔧 PASO 2: Ejecutar Todo el Sistema
```bash
# Comando principal - Ejecuta MLflow + Entrenamiento + Dashboard
docker-compose up --build
```

**¿Qué hace este comando?**
- ✅ Construye la imagen Docker con todas las dependencias
- ✅ Inicia MLflow UI en puerto 5000
- ✅ Ejecuta el entrenamiento balanceado (`train_balanced_mlflow.py`)
- ✅ Inicia el dashboard en puerto 8050
- ✅ Monta tus datos locales en el contenedor

### 📊 PASO 3: Acceder a las Interfaces

Una vez que el comando anterior termine (verás "🚀 ¡Entrenamiento balanceado completado exitosamente!"):

```bash
# MLflow UI (Experimentos y Modelos)
http://localhost:5000

# Dashboard Interactivo (Análisis Visual)
http://localhost:8050
```

### 🔄 COMANDOS ÚTILES DURANTE LA EJECUCIÓN

```bash
# Ver logs en tiempo real
docker-compose logs -f

# Ejecutar comandos dentro del contenedor
docker-compose exec mlflow_knn bash

# Parar el sistema
docker-compose down

# Reiniciar solo el servicio
docker-compose restart
```

### 📁 ARCHIVOS GENERADOS (Se crean automáticamente)

Después de la ejecución tendrás:
```
📦 Tu directorio local/
├── 📊 data/
│   ├── clusters_output_balanced.csv     # Datos procesados
│   ├── history_balanced/                # Historial mensual
│   └── test_results/                    # Validaciones
├── 🔬 mlruns/                          # Experimentos MLflow
└── 📄 insights_balanced.txt            # Resumen de insights
```

## 🎯 FLUJO TÍPICO DE USO

### 1️⃣ **Primera Ejecución (Setup Inicial)**
```bash
# Clonar/descargar el proyecto
cd /tu/directorio/mlflow-projects

# Asegurar que tengas los datos de DevLake
ls devlake_parquet_backup/

# Ejecutar por primera vez
docker-compose up --build
```

### 2️⃣ **Ejecuciones Siguientes (Updates)**
```bash
# Para nuevos datos o re-entrenamiento
docker-compose up --build

# Si solo quieres el dashboard (datos ya existen)
docker-compose up
```

### 3️⃣ **Solo Dashboard (Sin re-entrenar)**
```bash
# Si ya tienes datos y solo quieres ver el dashboard
python dashboard_enhanced.py
# Ir a: http://localhost:8051
```

## 🔧 CONFIGURACIÓN DOCKER

### 📄 docker-compose.yml (Ya está configurado)
```yaml
version: '3.8'
services:
  mlflow_knn:
    build: .
    ports:
      - "5000:5000"    # MLflow UI
      - "8050:8050"    # Dashboard
    volumes:
      - .:/app         # Monta tu código
      - ./data:/app/data               # Datos procesados
      - ./mlruns:/app/mlruns          # Experimentos MLflow
      - ./devlake_parquet_backup:/app/devlake_parquet_backup  # Datos origen
    command: >
      bash -c "mlflow ui --host 0.0.0.0 --port 5000 &
               python /app/train_balanced_mlflow.py &&
               python /app/dashboard_enhanced.py --host 0.0.0.0 --port 8050"
```

### 📄 Dockerfile (Ya está configurado)
```dockerfile
FROM python:3.11-slim
RUN apt-get update && apt-get install -y build-essential curl
WORKDIR /app
COPY requirements_docker.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
```

## 🚨 TROUBLESHOOTING DOCKER

### ❌ "Cannot connect to Docker daemon"
```bash
# En Mac/Windows: Asegurar que Docker Desktop esté corriendo
# En Linux:
sudo systemctl start docker
```

### ❌ "Port 5000 already in use"
```bash
# Encontrar proceso usando puerto 5000
lsof -i :5000

# Matar proceso si es necesario
pkill -f mlflow

# O cambiar puerto en docker-compose.yml:
ports:
  - "5001:5000"  # Usar puerto 5001 local
```

### ❌ "Build failed"
```bash
# Limpiar Docker cache
docker system prune -a

# Reconstruir desde cero
docker-compose build --no-cache
docker-compose up
```

### ❌ "No such file or directory"
```bash
# Verificar que estés en el directorio correcto
pwd
ls docker-compose.yml

# Verificar permisos
chmod +x train_balanced_mlflow.py
```

## 📊 VALIDACIÓN DE FUNCIONAMIENTO

Después de ejecutar `docker-compose up --build`, deberías ver:

```bash
✅ Datos cargados: 60293 registros de 114 equipos
✅ Después de limpieza: 10868 registros de 67 equipos
✅ 67 equipos procesados
✅ MLflow configurado exitosamente
✅ Modelo entrenado y registrado en MLflow
✅ Guardado: /app/data/clusters_output_balanced.csv
🚀 ¡Entrenamiento balanceado completado exitosamente!
🌐 MLflow UI: http://localhost:5000
📊 Dashboard: http://localhost:8050
```

## 🎯 COMANDOS RÁPIDOS

```bash
# Ejecución completa (recomendado)
docker-compose up --build

# Solo dashboard (datos ya existen)
python dashboard_enhanced.py

# Solo MLflow UI
mlflow ui --host 0.0.0.0 --port 5000

# Validar datos de test
python test_model_predictions.py

# Predecir equipo nuevo
python predict_new_teams.py 3.5 20.0 2.0 0.5 1.2 "Mi Equipo"
```

---
🐳 **¡Tu sistema DevOps está listo en Docker!** 🚀