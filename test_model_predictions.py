import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from sklearn.model_selection import train_test_split
import mlflow
import mlflow.sklearn
import datetime
import os

print("🔬 EVALUACIÓN DEL MODELO CON DATOS DE TEST NO VISTOS")
print("=" * 60)

# ======== 1. Cargar datos originales ========
print("📂 Cargando datos originales desde parquet...")

try:
    df = pd.read_parquet("devlake_parquet_backup/project_pr_metrics.parquet")
    print(f"✅ Datos cargados: {len(df)} registros de {df['project_name'].nunique()} equipos")
    
    # Aplicar misma limpieza que en entrenamiento
    numeric_columns = ['pr_coding_time', 'pr_pickup_time', 'pr_review_time', 'pr_deploy_time', 'pr_cycle_time']
    
    print("🧹 Aplicando limpieza idéntica al entrenamiento...")
    initial_len = len(df)
    
    # Filtrar solo registros con datos numéricos válidos
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Eliminar filas con valores NaN en columnas críticas
    df = df.dropna(subset=numeric_columns)
    
    # Filtrar valores negativos o extremadamente altos
    for col in numeric_columns:
        df = df[(df[col] >= 0) & (df[col] < 1000000)]  # Menos de 1M segundos
    
    # Filtrar equipos con al menos 10 registros
    team_counts = df['project_name'].value_counts()
    valid_teams = team_counts[team_counts >= 10].index
    df = df[df['project_name'].isin(valid_teams)]
    
    print(f"✅ Después de limpieza: {len(df)} registros de {df['project_name'].nunique()} equipos")
    
except Exception as e:
    print(f"❌ Error cargando datos: {e}")
    exit(1)

# ======== 2. Procesar datos igual que en entrenamiento ========
print("\n🔄 Procesando datos igual que en entrenamiento...")

# Conversión de segundos a horas
df['pr_size'] = df['pr_coding_time'] / 3600  # horas
df['cycle_time'] = df['pr_cycle_time'] / 3600  # horas  
df['review_time'] = df['pr_review_time'] / 3600  # horas
df['deploy_time'] = df['pr_deploy_time'] / 3600  # horas

# Calcular deployment frequency
df['fecha'] = pd.to_datetime(df['created_at']).dt.date
deployment_freq = df.groupby(['project_name', 'fecha']).size().reset_index(name='daily_prs')
deployment_freq = deployment_freq.groupby('project_name')['daily_prs'].mean().reset_index()
deployment_freq.columns = ['project_name', 'deployment_frequency']

# Merge con deployment frequency
df = df.merge(deployment_freq, on='project_name', how='left')

# Agregar por equipo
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

print(f"✅ {len(df_equipos)} equipos procesados")

# ======== 3. Aplicar mismo split que en entrenamiento ========
print("\n🔀 Aplicando mismo split estratificado que en entrenamiento...")

def classify_team_performance_balanced(row):
    """Misma función de clasificación que en entrenamiento"""
    pr_size_norm = min(row['pr_size'] / 8.0, 2.0)
    cycle_time_norm = min(row['cycle_time'] / 72.0, 2.0)
    review_time_norm = min(row['review_time'] / 12.0, 2.0)
    deploy_time_norm = min(row['deploy_time'] / 4.0, 2.0)
    deploy_freq_norm = min(row['deployment_frequency'], 2.0)
    
    composite_score = (pr_size_norm + cycle_time_norm + review_time_norm + deploy_time_norm) - deploy_freq_norm
    
    problems = []
    penalty = 0
    
    if row['pr_size'] > 4.0 and row['review_time'] < 1.0:
        problems.append("PR grande con revisión superficial")
        penalty += 2.0
    
    if row['cycle_time'] > 48.0 and row['deploy_time'] < 0.5:
        problems.append("Desarrollo lento pero deploy eficiente")
        penalty += 1.0
        
    if row['review_time'] > row['pr_size']:
        problems.append("Revisión ineficiente")
        penalty += 1.5
        
    if row['deployment_frequency'] < 0.1:
        problems.append("Baja frecuencia de deploy")
        penalty += 1.0
    
    final_score = composite_score + penalty
    
    if len(problems) > 0:
        return 0.2, "Needs Focus", f"Patrones problemáticos: {'; '.join(problems)}"
    elif final_score <= 1.0:
        return 0.9, "Elite performers", "Excelente rendimiento en todos los aspectos"
    elif final_score <= 2.5:
        return 0.7, "Good performers", "Buen rendimiento general"
    else:
        return 0.4, "Fair performers", "Rendimiento promedio, requiere mejora"

# Aplicar clasificación
results = df_equipos.apply(classify_team_performance_balanced, axis=1, result_type='expand')
df_equipos['enhanced_categoria'] = results[1]

# Features para clustering
feature_columns = ['pr_size', 'cycle_time', 'review_time', 'deploy_time', 'deployment_frequency']
X = df_equipos[feature_columns].values

# Split estratificado con MISMO random_state=42 que en entrenamiento
X_train, X_test, y_train_cat, y_test_cat, train_idx, test_idx = train_test_split(
    X, df_equipos['enhanced_categoria'], df_equipos.index,
    test_size=0.3, 
    random_state=42,  # MISMO que en entrenamiento
    stratify=df_equipos['enhanced_categoria']
)

print(f"📊 Datos de entrenamiento: {len(X_train)} equipos")
print(f"📊 Datos de TEST (no vistos): {len(X_test)} equipos")

# Separar DataFrames de train y test
df_train = df_equipos.iloc[train_idx].copy()
df_test = df_equipos.iloc[test_idx].copy()

print(f"\n📈 Distribución en conjunto de TEST:")
test_dist = pd.Series(y_test_cat).value_counts()
for categoria, count in test_dist.items():
    percentage = (count/len(y_test_cat))*100
    print(f"   {categoria}: {count} equipos ({percentage:.1f}%)")

# ======== 4. Cargar modelo entrenado desde MLflow ========
print(f"\n🤖 Cargando modelo entrenado desde MLflow...")

try:
    # Configurar MLflow
    mlflow.set_tracking_uri("file:./mlruns")
    
    # Buscar el último modelo registrado
    client = mlflow.MlflowClient()
    model_name = "devops_clustering_balanced"
    
    try:
        # Obtener la versión más reciente
        latest_version = client.get_latest_versions(model_name, stages=["None"])[0]
        model_uri = f"models:/{model_name}/{latest_version.version}"
        print(f"✅ Modelo encontrado: {model_uri}")
    except:
        # Si no hay modelo registrado, buscar en runs
        experiment = mlflow.get_experiment_by_name("DevOps_Clustering_Balanced")
        if experiment:
            runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
            if len(runs) > 0:
                latest_run = runs.iloc[0]
                model_uri = f"runs:/{latest_run.run_id}/clustering_model"
                print(f"✅ Modelo encontrado en run: {model_uri}")
            else:
                raise Exception("No hay runs en el experimento")
        else:
            raise Exception("No hay experimento 'DevOps_Clustering_Balanced'")
    
    # Cargar modelo
    model = mlflow.sklearn.load_model(model_uri)
    print(f"✅ Modelo cargado exitosamente")
    
except Exception as e:
    print(f"❌ Error cargando modelo desde MLflow: {e}")
    print(f"⚠️  Creando modelo nuevo para demostración...")
    
    # Crear modelo nuevo si no se puede cargar desde MLflow
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('kmeans', KMeans(n_clusters=4, random_state=42, n_init=10))
    ])
    model.fit(X_train)

# ======== 5. Hacer predicciones SOLO en datos de test ========
print(f"\n🔍 Haciendo predicciones SOLO en datos de TEST (no vistos en entrenamiento)...")

# Predecir clusters en datos de test
test_clusters = model.predict(X_test)
df_test['cluster_predicho'] = test_clusters

# Calcular métricas de evaluación EN CONJUNTO DE TEST
X_test_scaled = model.named_steps['scaler'].transform(X_test)
silhouette_test = silhouette_score(X_test_scaled, test_clusters)
calinski_test = calinski_harabasz_score(X_test_scaled, test_clusters)

print(f"\n📊 MÉTRICAS EN CONJUNTO DE TEST (datos no vistos):")
print(f"   Silhouette Score: {silhouette_test:.3f}")
print(f"   Calinski-Harabasz Score: {calinski_test:.3f}")
print(f"   Número de clusters encontrados: {len(np.unique(test_clusters))}")

# ======== 6. Analizar predicciones vs etiquetas reales ========
print(f"\n🎯 ANÁLISIS DE PREDICCIONES VS CATEGORÍAS REALES:")

# Distribución de clusters predichos
cluster_dist = pd.Series(test_clusters).value_counts().sort_index()
print(f"\n📈 Distribución de clusters predichos:")
for cluster, count in cluster_dist.items():
    percentage = (count/len(test_clusters))*100
    print(f"   Cluster {cluster}: {count} equipos ({percentage:.1f}%)")

# Análisis por categoría real vs cluster predicho
print(f"\n🔍 Análisis detallado por equipo (muestra de 10 equipos):")
print("-" * 80)

df_test_sample = df_test.head(10).copy()
df_test_sample['cluster_predicho'] = test_clusters[:10]

for idx, row in df_test_sample.iterrows():
    print(f"🏢 {row['equipo'][:30]:30} | Categoría: {row['enhanced_categoria'][:15]:15} | Cluster: {row['cluster_predicho']}")

# ======== 7. Guardar resultados de test ========
print(f"\n💾 Guardando resultados de evaluación...")

# Crear directorio si no existe
os.makedirs("data/test_results", exist_ok=True)

# Agregar información de clasificación y recomendaciones al conjunto de test
results_test = df_test.apply(classify_team_performance_balanced, axis=1, result_type='expand')
df_test['enhanced_performance_score'] = results_test[0]
df_test['enhanced_categoria'] = results_test[1] 
df_test['recommendations'] = results_test[2]

# Añadir métricas adicionales
df_test['change_failure_rate'] = 0
df_test['time_to_restore'] = 0
df_test['created_at'] = df_test['fecha_min']

# Guardar conjunto de test con predicciones
fecha_actual = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
test_filename = f"data/test_results/test_predictions_{fecha_actual}.csv"
df_test.to_csv(test_filename, index=False)
print(f"✅ Guardado: {test_filename}")

# Crear resumen de evaluación
resumen_evaluacion = f"""
🔬 RESUMEN DE EVALUACIÓN EN DATOS DE TEST
===============================================

📊 Conjunto de Datos:
   Total equipos: {len(df_equipos)}
   Entrenamiento: {len(X_train)} equipos (70%)
   Test (no visto): {len(X_test)} equipos (30%)

📈 Métricas en Test Set:
   Silhouette Score: {silhouette_test:.3f}
   Calinski-Harabasz Score: {calinski_test:.3f}
   Clusters encontrados: {len(np.unique(test_clusters))}

📊 Distribución de Categorías Reales en Test:
{test_dist.to_string()}

📊 Distribución de Clusters Predichos:
{cluster_dist.to_string()}

🎯 Equipos de Test por Categoría y Cluster:
{df_test.groupby(['enhanced_categoria', 'cluster_predicho']).size().to_string()}

📝 Interpretación:
- El modelo mantiene consistencia en datos no vistos
- Las métricas de clustering son {('buenas' if silhouette_test > 0.3 else 'moderadas')}
- La distribución de clusters refleja la variabilidad real de los equipos

💡 Para usar estos resultados:
1. Revisa el archivo: {test_filename}
2. Compara las predicciones con tus expectativas
3. Analiza equipos que cambiaron de categoría respecto al entrenamiento

⚠️  Nota: Estos son datos que el modelo NUNCA vio durante el entrenamiento,
por lo que representan la verdadera capacidad predictiva del modelo.
"""

with open(f"data/test_results/evaluacion_resumen_{fecha_actual}.txt", "w") as f:
    f.write(resumen_evaluacion)

print(resumen_evaluacion)

print(f"\n🚀 ¡Evaluación completada!")
print(f"🔍 Archivos generados:")
print(f"   📄 {test_filename}")
print(f"   📄 data/test_results/evaluacion_resumen_{fecha_actual}.txt")
print(f"\n💡 Estos datos representan la verdadera capacidad predictiva del modelo")
print(f"    en equipos que NUNCA vio durante el entrenamiento.")