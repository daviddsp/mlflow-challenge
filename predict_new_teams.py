import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import sys

def predict_team_performance(pr_size, cycle_time, review_time, deploy_time, deployment_frequency, team_name="Nuevo Equipo"):
    """
    Predice el cluster y categoría de performance para un equipo nuevo
    
    Args:
        pr_size: Tamaño promedio de PR en horas de coding
        cycle_time: Tiempo de ciclo promedio en horas
        review_time: Tiempo de revisión promedio en horas  
        deploy_time: Tiempo de deploy promedio en horas
        deployment_frequency: Frecuencia de deploy (deployments por día)
        team_name: Nombre del equipo (opcional)
    """
    
    print(f"🔮 PREDICCIÓN PARA EQUIPO: {team_name}")
    print("=" * 50)
    
    # Crear DataFrame con los datos del equipo
    team_data = pd.DataFrame({
        'pr_size': [pr_size],
        'cycle_time': [cycle_time], 
        'review_time': [review_time],
        'deploy_time': [deploy_time],
        'deployment_frequency': [deployment_frequency]
    })
    
    print("📊 Métricas del equipo:")
    print(f"   PR Size: {pr_size:.2f} horas")
    print(f"   Cycle Time: {cycle_time:.2f} horas")  
    print(f"   Review Time: {review_time:.2f} horas")
    print(f"   Deploy Time: {deploy_time:.2f} horas")
    print(f"   Deployment Frequency: {deployment_frequency:.2f} deploys/día")
    
    # ======== Cargar modelo desde MLflow ========
    try:
        mlflow.set_tracking_uri("file:./mlruns")
        
        # Buscar el modelo más reciente
        client = mlflow.MlflowClient()
        model_name = "devops_clustering_balanced"
        
        try:
            latest_version = client.get_latest_versions(model_name, stages=["None"])[0]
            model_uri = f"models:/{model_name}/{latest_version.version}"
            print(f"\n🤖 Cargando modelo: {model_uri}")
        except:
            # Buscar en experimentos
            experiment = mlflow.get_experiment_by_name("DevOps_Clustering_Balanced")
            if experiment:
                runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
                if len(runs) > 0:
                    latest_run = runs.iloc[0]
                    model_uri = f"runs:/{latest_run.run_id}/clustering_model"
                    print(f"\n🤖 Cargando modelo desde run: {model_uri}")
                else:
                    raise Exception("No hay runs en el experimento")
            else:
                raise Exception("Modelo no encontrado")
        
        # Cargar modelo
        model = mlflow.sklearn.load_model(model_uri)
        print("✅ Modelo cargado exitosamente")
        
    except Exception as e:
        print(f"❌ Error cargando modelo: {e}")
        print("⚠️  Por favor, ejecuta primero 'python train_balanced_mlflow.py'")
        return None
    
    # ======== Hacer predicción ========
    try:
        # Predecir cluster
        features = team_data[['pr_size', 'cycle_time', 'review_time', 'deploy_time', 'deployment_frequency']].values
        predicted_cluster = model.predict(features)[0]
        
        print(f"\n🎯 PREDICCIÓN:")
        print(f"   Cluster predicho: {predicted_cluster}")
        
        # ======== Clasificar según benchmarks ========
        def classify_performance(row):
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
        score, categoria, recomendacion = classify_performance(team_data.iloc[0])
        
        print(f"   Categoría: {categoria}")
        print(f"   Score: {score}")
        print(f"   Recomendación: {recomendacion}")
        
        # ======== Comparación con benchmarks industriales ========
        print(f"\n📏 COMPARACIÓN CON BENCHMARKS INDUSTRIALES:")
        
        # Elite thresholds
        elite_thresholds = {
            'pr_size': 2.0,
            'cycle_time': 24.0, 
            'review_time': 4.0,
            'deploy_time': 1.0,
            'deployment_frequency': 1.0
        }
        
        good_thresholds = {
            'pr_size': 8.0,
            'cycle_time': 72.0,
            'review_time': 12.0, 
            'deploy_time': 4.0,
            'deployment_frequency': 0.3
        }
        
        metrics = {
            'PR Size': (pr_size, elite_thresholds['pr_size'], good_thresholds['pr_size'], 'horas', False),
            'Cycle Time': (cycle_time, elite_thresholds['cycle_time'], good_thresholds['cycle_time'], 'horas', False),
            'Review Time': (review_time, elite_thresholds['review_time'], good_thresholds['review_time'], 'horas', False),
            'Deploy Time': (deploy_time, elite_thresholds['deploy_time'], good_thresholds['deploy_time'], 'horas', False),
            'Deploy Frequency': (deployment_frequency, elite_thresholds['deployment_frequency'], good_thresholds['deployment_frequency'], 'deploys/día', True)
        }
        
        for metric_name, (value, elite_thresh, good_thresh, unit, higher_better) in metrics.items():
            if higher_better:
                if value >= elite_thresh:
                    status = "🌟 Elite"
                elif value >= good_thresh:
                    status = "👍 Good"
                else:
                    status = "⚠️  Needs Focus"
            else:
                if value <= elite_thresh:
                    status = "🌟 Elite"
                elif value <= good_thresh:
                    status = "👍 Good"
                else:
                    status = "⚠️  Needs Focus"
            
            print(f"   {metric_name:15}: {value:8.2f} {unit:12} | {status}")
        
        # ======== Recomendaciones específicas ========
        print(f"\n💡 RECOMENDACIONES ESPECÍFICAS:")
        
        if pr_size > 8.0:
            print("   🔹 Considera dividir PRs grandes en cambios más pequeños")
        if cycle_time > 72.0:
            print("   🔹 Optimiza el flujo de desarrollo para reducir tiempo de ciclo")
        if review_time > 12.0:
            print("   🔹 Mejora la eficiencia del proceso de code review")
        if deploy_time > 4.0:
            print("   🔹 Automatiza y optimiza el proceso de deployment")
        if deployment_frequency < 0.3:
            print("   🔹 Incrementa la frecuencia de deployments para reducir riesgo")
        
        if categoria == "Elite performers":
            print("   🏆 ¡Excelente! Este equipo está en el top tier de performance")
        elif categoria == "Good performers":
            print("   👍 Buen rendimiento, con algunas oportunidades de mejora")
        elif categoria == "Fair performers":
            print("   📈 Rendimiento promedio, enfócate en las métricas más problemáticas")
        else:
            print("   🚨 Requiere atención inmediata en múltiples áreas")
        
        return {
            'cluster': int(predicted_cluster),
            'categoria': categoria,
            'score': float(score),
            'recomendacion': recomendacion
        }
        
    except Exception as e:
        print(f"❌ Error haciendo predicción: {e}")
        return None

def main():
    """Función principal para usar desde línea de comandos"""
    
    if len(sys.argv) == 1:
        print("🔮 PREDICTOR DE PERFORMANCE DEVOPS")
        print("=" * 40)
        print("Uso:")
        print("  python predict_new_teams.py <pr_size> <cycle_time> <review_time> <deploy_time> <deploy_freq> [team_name]")
        print("\nEjemplo:")
        print("  python predict_new_teams.py 3.5 20.0 2.0 0.5 1.2 'Mi Equipo'")
        print("\nEjemplos predefinidos:")
        print("  python predict_new_teams.py elite")
        print("  python predict_new_teams.py good") 
        print("  python predict_new_teams.py poor")
        return
    
    if sys.argv[1] == "elite":
        # Ejemplo de equipo elite
        result = predict_team_performance(1.5, 16.0, 2.0, 0.5, 2.0, "Equipo Elite (Ejemplo)")
    elif sys.argv[1] == "good":
        # Ejemplo de equipo bueno
        result = predict_team_performance(4.0, 36.0, 6.0, 2.0, 0.8, "Equipo Good (Ejemplo)")
    elif sys.argv[1] == "poor":
        # Ejemplo de equipo problemático
        result = predict_team_performance(12.0, 96.0, 0.5, 8.0, 0.1, "Equipo Problemático (Ejemplo)")
    else:
        # Valores proporcionados por el usuario
        if len(sys.argv) < 6:
            print("❌ Error: Se necesitan al menos 5 parámetros")
            print("Uso: python predict_new_teams.py <pr_size> <cycle_time> <review_time> <deploy_time> <deploy_freq> [team_name]")
            return
        
        try:
            pr_size = float(sys.argv[1])
            cycle_time = float(sys.argv[2])
            review_time = float(sys.argv[3])
            deploy_time = float(sys.argv[4])
            deployment_frequency = float(sys.argv[5])
            team_name = sys.argv[6] if len(sys.argv) > 6 else "Equipo Personalizado"
            
            result = predict_team_performance(pr_size, cycle_time, review_time, deploy_time, deployment_frequency, team_name)
        except ValueError:
            print("❌ Error: Todos los parámetros numéricos deben ser números")
            return
    
    if result:
        print(f"\n✅ Predicción completada exitosamente!")
    else:
        print(f"\n❌ Error en la predicción")

if __name__ == "__main__":
    main()