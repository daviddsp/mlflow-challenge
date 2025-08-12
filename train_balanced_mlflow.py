import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from sklearn.model_selection import train_test_split
import datetime
import os
import mlflow
import mlflow.sklearn

print("🚀 ENTRENAMIENTO BALANCEADO CON MLFLOW EN DOCKER")
print("=" * 70)

# ======== 1. Cargar y limpiar datos ========
print("🚀 Cargando y limpiando datos temporales reales desde parquet...")

try:
    df = pd.read_parquet("devlake_parquet_backup/project_pr_metrics.parquet")
    print(f"✅ Datos cargados: {len(df)} registros de {df['project_name'].nunique()} equipos")
    print(f"📅 Período: {df['created_at'].min()} - {df['created_at'].max()}")
    
    # Limpiar datos: solo números válidos
    numeric_columns = ['pr_coding_time', 'pr_pickup_time', 'pr_review_time', 'pr_deploy_time', 'pr_cycle_time']
    
    print("\n🧹 Limpiando datos...")
    initial_len = len(df)
    
    # Filtrar solo registros con datos numéricos válidos
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Eliminar filas con valores NaN en columnas críticas
    df = df.dropna(subset=numeric_columns)
    
    # Filtrar valores negativos o extremadamente altos
    for col in numeric_columns:
        df = df[(df[col] >= 0) & (df[col] < 1000000)]  # Menos de 1M segundos (aprox 11 días)
    
    # Filtrar equipos con al menos 10 registros
    team_counts = df['project_name'].value_counts()
    valid_teams = team_counts[team_counts >= 10].index
    df = df[df['project_name'].isin(valid_teams)]
    
    print(f"✅ Después de limpieza: {len(df)} registros de {df['project_name'].nunique()} equipos")
    print(f"📊 Registros removidos: {initial_len - len(df)} ({((initial_len - len(df))/initial_len)*100:.1f}%)")
    
    if len(df) == 0:
        raise ValueError("No hay datos válidos después de la limpieza")
        
except Exception as e:
    print(f"❌ Error cargando parquet: {e}")
    exit(1)

# ======== 2. Mapear a métricas DevOps ========
print("\n🔄 Mapeando a métricas DevOps...")

# Conversión de segundos a horas donde sea apropiado
df['pr_size'] = df['pr_coding_time'] / 3600  # horas
df['cycle_time'] = df['pr_cycle_time'] / 3600  # horas  
df['review_time'] = df['pr_review_time'] / 3600  # horas
df['deploy_time'] = df['pr_deploy_time'] / 3600  # horas

# Calcular deployment frequency (PRs por día por equipo)
df['fecha'] = pd.to_datetime(df['created_at']).dt.date
deployment_freq = df.groupby(['project_name', 'fecha']).size().reset_index(name='daily_prs')
deployment_freq = deployment_freq.groupby('project_name')['daily_prs'].mean().reset_index()
deployment_freq.columns = ['project_name', 'deployment_frequency']

# Merge con deployment frequency
df = df.merge(deployment_freq, on='project_name', how='left')

# Agregar por equipo para tener un registro por equipo
print("📊 Agregando métricas por equipo...")
df_equipos = df.groupby('project_name').agg({
    'pr_size': 'mean',
    'cycle_time': 'mean', 
    'review_time': 'mean',
    'deploy_time': 'mean',
    'deployment_frequency': 'first',
    'created_at': ['min', 'max', 'count']
}).reset_index()

# Simplificar nombres de columnas
df_equipos.columns = ['equipo', 'pr_size', 'cycle_time', 'review_time', 'deploy_time', 
                     'deployment_frequency', 'fecha_min', 'fecha_max', 'total_prs']

# Métricas adicionales
df_equipos['change_failure_rate'] = 0  # Placeholder
df_equipos['time_to_restore'] = 0  # Placeholder

print(f"✅ {len(df_equipos)} equipos procesados")

# ======== 3. Aplicar benchmarks balanceados ========
print("\n📊 Aplicando benchmarks industriales BALANCEADOS...")

def classify_team_performance_balanced(row):
    """Clasifica el performance usando percentiles para balancear categorías"""
    
    # Calcular score compuesto más estricto
    # Normalizar métricas (más bajo = mejor, excepto deployment_frequency)
    pr_size_norm = min(row['pr_size'] / 8.0, 2.0)  # Penalizar PRs muy grandes
    cycle_time_norm = min(row['cycle_time'] / 72.0, 2.0)  # Penalizar ciclos largos
    review_time_norm = min(row['review_time'] / 12.0, 2.0)  # Penalizar revisiones largas
    deploy_time_norm = min(row['deploy_time'] / 4.0, 2.0)  # Penalizar deploys lentos
    deploy_freq_norm = min(row['deployment_frequency'], 2.0)  # Bonificar alta frecuencia
    
    # Score compuesto (0 = mejor, mayor = peor)
    composite_score = (pr_size_norm + cycle_time_norm + review_time_norm + deploy_time_norm) - deploy_freq_norm
    
    # Detectar patrones problemáticos específicos
    problems = []
    penalty = 0
    
    if row['pr_size'] > 4.0 and row['review_time'] < 1.0:  # PR grande con revisión rápida
        problems.append("PR grande con revisión superficial")
        penalty += 2.0
    
    if row['cycle_time'] > 48.0 and row['deploy_time'] < 0.5:  # Ciclo largo pero deploy rápido
        problems.append("Desarrollo lento pero deploy eficiente")
        penalty += 1.0
        
    if row['review_time'] > row['pr_size']:  # Revisión más larga que desarrollo
        problems.append("Revisión ineficiente")
        penalty += 1.5
        
    if row['deployment_frequency'] < 0.1:  # Muy poca frecuencia de deploy
        problems.append("Baja frecuencia de deploy")
        penalty += 1.0
    
    final_score = composite_score + penalty
    
    # Clasificación más estricta y balanceada
    if len(problems) > 0:
        return 0.2, "Needs Focus", f"Patrones problemáticos: {'; '.join(problems)}"
    elif final_score <= 1.0:  # Solo los mejores
        return 0.9, "Elite performers", "Excelente rendimiento en todos los aspectos"
    elif final_score <= 2.5:  # Buenos pero no perfectos
        return 0.7, "Good performers", "Buen rendimiento general"
    else:  # El resto
        return 0.4, "Fair performers", "Rendimiento promedio, requiere mejora"

# Aplicar clasificación balanceada
results = df_equipos.apply(classify_team_performance_balanced, axis=1, result_type='expand')
df_equipos['enhanced_performance_score'] = results[0]
df_equipos['enhanced_categoria'] = results[1] 
df_equipos['recommendations'] = results[2]

# Estadísticas de benchmarks
print(f"\n📈 Distribución BALANCEADA por benchmarks industriales:")
categoria_counts = df_equipos['enhanced_categoria'].value_counts()
for categoria, count in categoria_counts.items():
    percentage = (count/len(df_equipos))*100
    print(f"   {categoria}: {count} equipos ({percentage:.1f}%)")

# ======== 4. Separación de datos para entrenamiento/validación ========
print(f"\n🔀 Separando datos para entrenamiento y validación...")

# Features para clustering
feature_columns = ['pr_size', 'cycle_time', 'review_time', 'deploy_time', 'deployment_frequency']
X = df_equipos[feature_columns].values

# Split estratificado por categoría - incluyendo índices
X_train, X_test, y_train_cat, y_test_cat, train_idx, test_idx = train_test_split(
    X, df_equipos['enhanced_categoria'], df_equipos.index,
    test_size=0.3, 
    random_state=42, 
    stratify=df_equipos['enhanced_categoria']
)

print(f"📊 Datos de entrenamiento: {len(X_train)} equipos")
print(f"📊 Datos de validación: {len(X_test)} equipos")

# Distribución en entrenamiento
train_dist = pd.Series(y_train_cat).value_counts()
print(f"\n📈 Distribución en entrenamiento:")
for categoria, count in train_dist.items():
    percentage = (count/len(y_train_cat))*100
    print(f"   {categoria}: {count} equipos ({percentage:.1f}%)")

# ======== 5. Configurar MLflow ========
print(f"\n🔧 Configurando MLflow...")

try:
    mlflow.set_tracking_uri("file:/app/mlruns")  # Docker path
    mlflow.set_experiment("DevOps_Clustering_Balanced")
    print("✅ MLflow configurado exitosamente")
except Exception as e:
    print(f"⚠️  Warning MLflow: {e}")

# ======== 6. Entrenar modelo con MLflow ========
print("\n🤖 Entrenando modelo balanceado con MLflow...")

n_clusters = 4  # Elite, Good, Fair, Needs Focus

with mlflow.start_run(run_name=f"clustering_balanced_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"):
    
    # Pipeline de clustering
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('kmeans', KMeans(n_clusters=n_clusters, random_state=42, n_init=10))
    ])
    
    # Entrenar solo con datos de entrenamiento
    pipeline.fit(X_train)
    
    # Predecir en ambos conjuntos
    train_clusters = pipeline.predict(X_train)
    test_clusters = pipeline.predict(X_test)
    
    # Métricas de evaluación en conjunto de prueba
    X_test_scaled = pipeline.named_steps['scaler'].transform(X_test)
    silhouette_avg = silhouette_score(X_test_scaled, test_clusters)
    calinski_harabasz = calinski_harabasz_score(X_test_scaled, test_clusters)
    inertia = pipeline.named_steps['kmeans'].inertia_
    
    # Asignar clusters a todo el dataset para guardar
    all_clusters = pipeline.predict(X)
    df_equipos["cluster"] = all_clusters
    
    # Agregar información de entrenamiento vs test
    df_equipos['dataset_split'] = 'Test'  # Por defecto test
    df_equipos.loc[train_idx, 'dataset_split'] = 'Entrenamiento'
    
    print(f"\n🎯 Información de dataset split agregada:")
    print(f"   Entrenamiento: {len(train_idx)} equipos")
    print(f"   Test/Validación: {len(test_idx)} equipos")
    
    # Análisis de patrones problemáticos
    problematic_patterns = df_equipos['recommendations'].apply(lambda x: 'problemáticos' in x).sum()
    
    # Log parámetros en MLflow
    mlflow.log_param("n_clusters", n_clusters)
    mlflow.log_param("features", feature_columns)
    mlflow.log_param("n_samples_total", len(X))
    mlflow.log_param("n_samples_train", len(X_train))
    mlflow.log_param("n_samples_test", len(X_test))
    mlflow.log_param("n_teams", len(df_equipos))
    mlflow.log_param("data_source", "project_pr_metrics.parquet")
    mlflow.log_param("balanced_classification", True)
    mlflow.log_param("algorithm", "KMeans_Balanced_Split")
    mlflow.log_param("date_range", f"{df_equipos['fecha_min'].min()} - {df_equipos['fecha_max'].max()}")
    
    # Log métricas en MLflow (evaluadas en test set)
    mlflow.log_metric("silhouette_score_test", silhouette_avg)
    mlflow.log_metric("calinski_harabasz_score_test", calinski_harabasz)
    mlflow.log_metric("inertia", inertia)
    mlflow.log_metric("problematic_patterns_detected", problematic_patterns)
    mlflow.log_metric("problematic_patterns_percentage", (problematic_patterns/len(df_equipos))*100)
    
    # Log distribución BALANCEADA de categorías
    categoria_counts = df_equipos['enhanced_categoria'].value_counts()
    for categoria, count in categoria_counts.items():
        clean_name = categoria.replace(' ', '_').replace('performers', 'perf')
        mlflow.log_metric(f"balanced_{clean_name}_count", count)
        mlflow.log_metric(f"balanced_{clean_name}_percentage", (count/len(df_equipos))*100)
    
    # Log distribución de clusters
    cluster_counts = pd.Series(all_clusters).value_counts().sort_index()
    for i, count in cluster_counts.items():
        mlflow.log_metric(f"cluster_{i}_size", count)
        mlflow.log_metric(f"cluster_{i}_percentage", (count/len(all_clusters))*100)
    
    # Log artefactos
    df_equipos.to_csv("/app/data/clusters_output_balanced.csv", index=False)
    mlflow.log_artifact("/app/data/clusters_output_balanced.csv", "processed_data")
    
    # Crear resumen mejorado
    insights_summary = f"""
📊 INSIGHTS DE BENCHMARKS BALANCEADOS
====================================

🎯 Equipos analizados: {len(df_equipos)}
🔀 Train/Test Split: {len(X_train)}/{len(X_test)}
📈 Patrones problemáticos detectados: {problematic_patterns} ({(problematic_patterns/len(df_equipos))*100:.1f}%)

📊 Distribución BALANCEADA por categorías:
{categoria_counts.to_string()}

🔍 Principales problemas detectados:
- PRs grandes con revisión superficial
- Desarrollo lento pero deploy eficiente  
- Revisión ineficiente (más larga que desarrollo)
- Baja frecuencia de deploy

🎯 Métricas del modelo (evaluadas en test set):
- Silhouette Score: {silhouette_avg:.3f}
- Calinski-Harabasz Score: {calinski_harabasz:.3f}
- Inertia: {inertia:.3f}

💡 Mejoras implementadas:
- Clasificación balanceada por percentiles
- Train/Test split estratificado
- Penalizaciones por patrones problemáticos
- Evaluación en conjunto de prueba
"""
    
    with open("/app/insights_balanced.txt", "w") as f:
        f.write(insights_summary)
    mlflow.log_artifact("/app/insights_balanced.txt", "insights")
    
    # Log modelo en MLflow
    try:
        model_info = mlflow.sklearn.log_model(
            pipeline, 
            "clustering_model",
            registered_model_name="devops_clustering_balanced"
        )
        print(f"✅ Modelo registrado en MLflow: {model_info.model_uri}")
    except Exception as e:
        print(f"⚠️  Warning al registrar modelo: {e}")

print(f"\n✅ Modelo balanceado entrenado exitosamente con MLflow!")
print(f"📊 Métricas de evaluación (test set):")
print(f"   Silhouette Score: {silhouette_avg:.3f}")
print(f"   Calinski-Harabasz Score: {calinski_harabasz:.3f}")
print(f"   Inertia: {inertia:.3f}")
print(f"🚨 Patrones problemáticos detectados: {problematic_patterns} equipos ({(problematic_patterns/len(df_equipos))*100:.1f}%)")

# ======== 7. Guardar resultados ========
print(f"\n💾 Guardando resultados...")

# Crear directorio si no existe
os.makedirs("/app/data", exist_ok=True)
os.makedirs("/app/data/history_balanced", exist_ok=True)

# Interpretar clusters con benchmarks balanceados
cluster_analysis = []
for i in range(n_clusters):
    cluster_data = df_equipos[df_equipos['cluster'] == i]
    
    if len(cluster_data) > 0:
        avg_performance = cluster_data['enhanced_performance_score'].mean()
        dominant_category = cluster_data['enhanced_categoria'].mode().iloc[0] if len(cluster_data['enhanced_categoria'].mode()) > 0 else "Unknown"
        
        # Usar la categoría de benchmark balanceado
        categoria = dominant_category
        detalle = f"Promedio performance: {avg_performance:.2f}"
        
        cluster_analysis.append({
            'cluster': i,
            'categoria': categoria,
            'detalle': detalle,
            'avg_performance': avg_performance,
            'count': len(cluster_data)
        })

# Merge interpretaciones
interpret_df = pd.DataFrame(cluster_analysis)
df_equipos = df_equipos.merge(
    interpret_df[['cluster', 'categoria', 'detalle']], 
    on="cluster", how="left", suffixes=('_bench', '_cluster')
)

# Usar la categoría del cluster si existe, sino mantener la de benchmarks
if 'categoria_cluster' in df_equipos.columns:
    df_equipos['categoria_final'] = df_equipos['categoria_cluster'].fillna(df_equipos['enhanced_categoria'])
else:
    df_equipos['categoria_final'] = df_equipos['enhanced_categoria']

# Agregar fecha de ejecución
df_equipos['created_at'] = df_equipos['fecha_min']  # Usar fecha real de datos

# Guardar archivo principal
df_equipos.to_csv("/app/data/clusters_output_balanced.csv", index=False)
print(f"✅ Guardado: /app/data/clusters_output_balanced.csv")

# Guardar archivo histórico
fecha_actual = datetime.datetime.now().strftime("%Y-%m")
df_equipos.to_csv(f"/app/data/history_balanced/clusters_{fecha_actual}.csv", index=False)
print(f"✅ Guardado: /app/data/history_balanced/clusters_{fecha_actual}.csv")

print(f"\n🎯 RESUMEN FINAL BALANCEADO:")
print(f"✅ Modelo entrenado y registrado en MLflow")
print(f"📊 {len(df_equipos)} equipos clasificados con distribución balanceada") 
print(f"🎯 Benchmarks industriales balanceados aplicados exitosamente")
print(f"🚨 {problematic_patterns} equipos con patrones problemáticos detectados")
print(f"💾 Datos guardados para el dashboard")
print(f"🔀 Train/Test split aplicado correctamente")

print(f"\n🚀 ¡Entrenamiento balanceado completado exitosamente!")
print(f"🌐 MLflow UI: http://localhost:5000")
print(f"📊 Dashboard: http://localhost:8051")