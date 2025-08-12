import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_similarity
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class DevOpsAnalytics:
    """Clase para análisis avanzado de métricas DevOps"""
    
    def __init__(self, df):
        self.df = df.copy()
        self.features = ['cycle_time', 'review_time', 'deploy_time', 'deployment_frequency', 'pr_size']
        self.prepare_data()
    
    def prepare_data(self):
        """Prepara los datos para análisis"""
        # Convertir fechas
        if 'fecha_ejecucion' in self.df.columns:
            self.df['fecha_ejecucion'] = pd.to_datetime(self.df['fecha_ejecucion'])
            self.df['mes_año'] = self.df['fecha_ejecucion'].dt.to_period('M').astype(str)
            self.df['trimestre'] = self.df['fecha_ejecucion'].dt.to_period('Q').astype(str)
        
        # Limpiar datos
        self.df = self.df.replace([np.inf, -np.inf], 0).fillna(0)
        
        # Crear métricas derivadas
        self.df['efficiency_score'] = (
            (1 / (self.df['cycle_time'] + 1)) * 
            self.df['deployment_frequency'] * 
            (1 / (self.df['review_time'] + 1))
        )
        
        # Verificar si las columnas de calidad existen
        if 'change_failure_rate' in self.df.columns and 'time_to_restore' in self.df.columns:
            self.df['quality_score'] = (
                (1 - self.df['change_failure_rate']) * 
                (1 / (self.df['time_to_restore'] + 1))
            )
        else:
            self.df['quality_score'] = 1.0  # Valor por defecto
    
    def analyze_team_evolution(self, team_name, months_back=12):
        """Analiza la evolución de un equipo específico"""
        team_data = self.df[self.df['equipo'] == team_name].copy()
        
        if team_data.empty:
            return None
        
        # Agregar por mes
        agg_dict = {
            'cycle_time': ['mean', 'std'],
            'deployment_frequency': ['mean', 'std'],
            'review_time': ['mean', 'std'],
            'cluster': 'first',
            'categoria': 'first'
        }
        
        # Agregar efficiency_score solo si existe
        if 'efficiency_score' in team_data.columns:
            agg_dict['efficiency_score'] = 'mean'
        
        monthly_metrics = team_data.groupby('mes_año').agg(agg_dict).round(3)
        
        monthly_metrics.columns = ['_'.join(col).strip() for col in monthly_metrics.columns]
        monthly_metrics = monthly_metrics.reset_index()
        
        # Calcular tendencias
        trends = {}
        available_metrics = ['cycle_time_mean', 'deployment_frequency_mean']
        if 'efficiency_score' in monthly_metrics.columns:
            available_metrics.append('efficiency_score')
            
        for metric in available_metrics:
            if len(monthly_metrics) > 1 and metric in monthly_metrics.columns:
                x = np.arange(len(monthly_metrics))
                y = monthly_metrics[metric].values
                trend = np.polyfit(x, y, 1)[0]  # Pendiente
                trends[metric] = trend
        
        return {
            'monthly_data': monthly_metrics,
            'trends': trends,
            'current_cluster': team_data['cluster'].iloc[-1] if not team_data.empty else None,
            'current_category': team_data['categoria'].iloc[-1] if not team_data.empty else None
        }
    
    def create_team_evolution_plot(self, team_name):
        """Crea gráfico de evolución para un equipo"""
        evolution = self.analyze_team_evolution(team_name)
        
        if not evolution:
            return go.Figure().add_annotation(text=f"No hay datos para el equipo {team_name}")
        
        monthly_data = evolution['monthly_data']
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                'Cycle Time (Tendencia ↗️ = Mejora)',
                'Deployment Frequency (Tendencia ↗️ = Mejora)', 
                'Efficiency Score',
                'Cambios de Cluster'
            ),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Cycle Time
        fig.add_trace(
            go.Scatter(
                x=monthly_data['mes_año'], 
                y=monthly_data['cycle_time_mean'],
                mode='lines+markers',
                name='Cycle Time',
                line=dict(color='blue')
            ),
            row=1, col=1
        )
        
        # Deployment Frequency
        fig.add_trace(
            go.Scatter(
                x=monthly_data['mes_año'], 
                y=monthly_data['deployment_frequency_mean'],
                mode='lines+markers',
                name='Deploy Freq',
                line=dict(color='green')
            ),
            row=1, col=2
        )
        
        # Efficiency Score (solo si existe)
        if 'efficiency_score' in monthly_data.columns:
            fig.add_trace(
                go.Scatter(
                    x=monthly_data['mes_año'], 
                    y=monthly_data['efficiency_score'],
                    mode='lines+markers',
                    name='Efficiency',
                    line=dict(color='purple')
                ),
                row=2, col=1
            )
        
        # Cluster Evolution
        cluster_colors = {0: 'green', 1: 'blue', 2: 'red', -1: 'gray'}
        fig.add_trace(
            go.Scatter(
                x=monthly_data['mes_año'], 
                y=monthly_data['cluster_first'],
                mode='lines+markers',
                name='Cluster',
                line=dict(color='orange'),
                marker=dict(size=10)
            ),
            row=2, col=2
        )
        
        fig.update_layout(
            height=600,
            title_text=f"📈 Evolución de {team_name}",
            showlegend=False
        )
        
        return fig
    
    def find_performance_patterns(self):
        """Encuentra patrones de performance entre equipos"""
        # Solo incluir efficiency_score si existe
        features_to_use = self.features.copy()
        if 'efficiency_score' in self.df.columns:
            features_to_use.append('efficiency_score')
        
        team_metrics = self.df.groupby('equipo')[features_to_use].mean()
        
        # Análisis PCA
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(team_metrics)
        
        pca = PCA(n_components=2)
        pca_result = pca.fit_transform(scaled_data)
        
        # Crear DataFrame con resultados PCA
        pca_df = pd.DataFrame({
            'equipo': team_metrics.index,
            'PC1': pca_result[:, 0],
            'PC2': pca_result[:, 1],
            'cluster': self.df.groupby('equipo')['cluster'].first(),
            'categoria': self.df.groupby('equipo')['categoria'].first()
        })
        
        return {
            'pca_df': pca_df,
            'explained_variance': pca.explained_variance_ratio_,
            'feature_importance': pd.DataFrame({
                'feature': features_to_use,
                'PC1': pca.components_[0],
                'PC2': pca.components_[1]
            })
        }
    
    def create_performance_landscape(self):
        """Crea un mapa de paisaje de performance"""
        patterns = self.find_performance_patterns()
        pca_df = patterns['pca_df']
        
        fig = px.scatter(
            pca_df, 
            x='PC1', y='PC2', 
            color='categoria',
            hover_data=['equipo'],
            title='🗺️ Mapa de Performance de Equipos (PCA)',
            labels={
                'PC1': f'PC1 ({patterns["explained_variance"][0]:.1%} varianza)',
                'PC2': f'PC2 ({patterns["explained_variance"][1]:.1%} varianza)'
            }
        )
        
        fig.update_layout(height=500)
        return fig
    
    def analyze_cluster_stability(self):
        """Analiza la estabilidad de los clusters a lo largo del tiempo"""
        if 'mes_año' not in self.df.columns:
            return None
        
        # Calcular cambios de cluster por equipo
        stability_data = []
        
        for team in self.df['equipo'].unique():
            team_data = self.df[self.df['equipo'] == team].sort_values('fecha_ejecucion')
            clusters = team_data['cluster'].tolist()
            
            # Contar cambios
            changes = sum(1 for i in range(1, len(clusters)) if clusters[i] != clusters[i-1])
            stability_score = 1 - (changes / max(len(clusters) - 1, 1))
            
            stability_data.append({
                'equipo': team,
                'changes': changes,
                'stability_score': stability_score,
                'total_records': len(clusters),
                'current_cluster': clusters[-1] if clusters else None
            })
        
        return pd.DataFrame(stability_data)
    
    def create_monthly_comparison_matrix(self):
        """Crea matriz de comparación mensual entre equipos"""
        if 'mes_año' not in self.df.columns:
            return go.Figure()
        
        # Top 15 equipos por actividad
        top_teams = self.df.groupby('equipo').size().nlargest(15).index
        df_filtered = self.df[self.df['equipo'].isin(top_teams)]
        
        # Pivotear para obtener efficiency_score por equipo y mes
        pivot_data = df_filtered.groupby(['equipo', 'mes_año'])['efficiency_score'].mean().reset_index()
        pivot_matrix = pivot_data.pivot(index='equipo', columns='mes_año', values='efficiency_score')
        
        # Crear heatmap
        fig = px.imshow(
            pivot_matrix,
            labels=dict(x="Mes", y="Equipo", color="Efficiency Score"),
            title="🔥 Mapa de Calor: Efficiency Score por Equipo y Mes",
            aspect="auto"
        )
        
        fig.update_layout(height=600)
        return fig
    
    def generate_team_recommendations(self, team_name):
        """Genera recomendaciones específicas para un equipo"""
        team_data = self.df[self.df['equipo'] == team_name]
        
        if team_data.empty:
            return "Equipo no encontrado"
        
        # Métricas actuales del equipo
        current_metrics = team_data[self.features].mean()
        
        # Comparar con benchmarks por categoría
        category = team_data['categoria'].iloc[-1]
        category_benchmark = self.df[self.df['categoria'] == category][self.features].mean()
        
        recommendations = []
        
        # Análisis específico por métrica
        if current_metrics['cycle_time'] > category_benchmark['cycle_time'] * 1.2:
            recommendations.append({
                'area': 'Cycle Time',
                'issue': f'Ciclo de desarrollo lento ({current_metrics["cycle_time"]:.1f}h vs {category_benchmark["cycle_time"]:.1f}h benchmark)',
                'recommendation': 'Implementar desarrollo incremental, automatizar testing, revisar procesos de CI/CD'
            })
        
        if current_metrics['review_time'] > category_benchmark['review_time'] * 1.2:
            recommendations.append({
                'area': 'Review Time',
                'issue': f'Tiempo de revisión elevado ({current_metrics["review_time"]:.1f}h vs {category_benchmark["review_time"]:.1f}h benchmark)',
                'recommendation': 'Establecer SLAs para reviews, dividir PRs grandes, capacitar reviewers'
            })
        
        if current_metrics['deployment_frequency'] < category_benchmark['deployment_frequency'] * 0.8:
            recommendations.append({
                'area': 'Deployment Frequency',
                'issue': f'Frecuencia de despliegue baja ({current_metrics["deployment_frequency"]:.1f} vs {category_benchmark["deployment_frequency"]:.1f} benchmark)',
                'recommendation': 'Automatizar pipeline de despliegue, implementar blue-green deployment, feature flags'
            })
        
        if not recommendations:
            recommendations.append({
                'area': 'Performance General',
                'issue': 'El equipo está performando dentro del rango esperado',
                'recommendation': 'Enfocarse en mantener la consistencia y explorar optimizaciones menores'
            })
        
        return recommendations
    
    def create_benchmark_comparison(self, team_name):
        """Crea gráfico de comparación con benchmarks"""
        recommendations = self.generate_team_recommendations(team_name)
        
        if isinstance(recommendations, str):
            return go.Figure().add_annotation(text=recommendations)
        
        team_data = self.df[self.df['equipo'] == team_name]
        category = team_data['categoria'].iloc[-1]
        
        # Datos para comparación
        team_metrics = team_data[self.features].mean()
        category_benchmark = self.df[self.df['categoria'] == category][self.features].mean()
        elite_benchmark = self.df[self.df['categoria'] == 'Elite performers'][self.features].mean()
        
        # Crear gráfico de barras comparativo
        fig = go.Figure()
        
        metrics_names = self.features
        x_pos = np.arange(len(metrics_names))
        
        fig.add_trace(go.Bar(
            name=f'{team_name}',
            x=metrics_names,
            y=team_metrics.values,
            marker_color='lightblue'
        ))
        
        fig.add_trace(go.Bar(
            name=f'Benchmark {category}',
            x=metrics_names,
            y=category_benchmark.values,
            marker_color='orange'
        ))
        
        if not elite_benchmark.isna().all():
            fig.add_trace(go.Bar(
                name='Elite Performers',
                x=metrics_names,
                y=elite_benchmark.values,
                marker_color='green'
            ))
        
        fig.update_layout(
            title=f'📊 Comparación de {team_name} con Benchmarks',
            barmode='group',
            yaxis_title='Valor de Métrica',
            height=500
        )
        
        return fig

def create_team_report(df, team_name):
    """Crea un reporte completo para un equipo específico"""
    analytics = DevOpsAnalytics(df)
    
    report = {
        'team_name': team_name,
        'evolution_chart': analytics.create_team_evolution_plot(team_name),
        'benchmark_comparison': analytics.create_benchmark_comparison(team_name),
        'recommendations': analytics.generate_team_recommendations(team_name),
        'evolution_data': analytics.analyze_team_evolution(team_name)
    }
    
    return report

def create_organization_insights(df):
    """Crea insights a nivel organizacional"""
    analytics = DevOpsAnalytics(df)
    
    insights = {
        'performance_landscape': analytics.create_performance_landscape(),
        'cluster_stability': analytics.analyze_cluster_stability(),
        'monthly_heatmap': analytics.create_monthly_comparison_matrix(),
        'patterns': analytics.find_performance_patterns()
    }
    
    return insights