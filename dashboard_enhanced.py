import pandas as pd
import dash
from dash import dcc, html, dash_table, Input, Output
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import StandardScaler
import os
import glob
from datetime import datetime, timedelta

# ======== Funciones para cargar datos ========
def load_data():
    # Intentar múltiples rutas priorizando datos temporales
    possible_paths = [
        "/app/data/clusters_output_balanced.csv",    # Ruta Docker con benchmarks balanceados
        "data/clusters_output_balanced.csv",         # Ruta local con benchmarks balanceados  
        "/app/data/clusters_output_benchmarks.csv",  # Ruta Docker con benchmarks
        "data/clusters_output_benchmarks.csv",       # Ruta local con benchmarks  
        "/app/data/clusters_output_temporal.csv",    # Ruta Docker temporal
        "data/clusters_output_temporal.csv",         # Ruta local temporal
        "/app/data/clusters_output.csv",             # Ruta Docker original
        "data/clusters_output.csv",                  # Ruta local original
        "./data/clusters_output.csv",                # Ruta local explícita
    ]
    
    for file_path in possible_paths:
        if os.path.exists(file_path):
            print(f"📊 Cargando datos desde: {file_path}")
            df = pd.read_csv(file_path)
            
            # Si tiene datos temporales, agregar información
            if 'temporal' in file_path.lower():
                print(f"🕒 Datos temporales detectados: {df['created_at'].min() if 'created_at' in df.columns else 'N/A'} - {df['created_at'].max() if 'created_at' in df.columns else 'N/A'}")
            
            return df
    
    print("❌ No se encontraron archivos de datos en ninguna ruta")
    return pd.DataFrame()

def load_history():
    # Intentar múltiples rutas para archivos históricos, priorizando temporales
    possible_patterns = [
        "/app/data/history_balanced/*.csv",    # Ruta Docker con benchmarks balanceados
        "data/history_balanced/*.csv",         # Ruta local con benchmarks balanceados
        "/app/data/history_benchmarks/*.csv",  # Ruta Docker con benchmarks
        "data/history_benchmarks/*.csv",       # Ruta local con benchmarks
        "/app/data/history_temporal/*.csv",    # Ruta Docker temporal
        "data/history_temporal/*.csv",         # Ruta local temporal
        "/app/data/history/*.csv",             # Ruta Docker original
        "data/history/*.csv",                  # Ruta local original
        "./data/history/*.csv",                # Ruta local explícita
    ]
    
    for pattern in possible_patterns:
        files = glob.glob(pattern)
        if files:
            print(f"📈 Cargando {len(files)} archivos históricos desde: {pattern}")
            df_list = [pd.read_csv(f) for f in files]
            result_df = pd.concat(df_list, ignore_index=True)
            
            # Si son datos temporales, procesar fechas
            if 'temporal' in pattern.lower() and 'created_at' in result_df.columns:
                result_df['created_at'] = pd.to_datetime(result_df['created_at'])
                result_df['fecha_ejecucion'] = result_df['created_at'].dt.date
                print(f"🕒 Datos históricos temporales: {result_df['created_at'].min()} - {result_df['created_at'].max()}")
            
            return result_df
    
    print("📊 No se encontraron archivos históricos")
    return pd.DataFrame()

# ======== Nuevas funciones de análisis ========
def find_similar_teams(df, target_team, top_n=5):
    """Encuentra equipos similares basado en métricas DevOps"""
    features = ['cycle_time', 'review_time', 'deploy_time', 'deployment_frequency', 'pr_size']
    
    # Agregar por equipo
    team_metrics = df.groupby('equipo')[features].mean().fillna(0)
    
    if target_team not in team_metrics.index:
        return pd.DataFrame()
    
    # Normalizar datos
    scaler = StandardScaler()
    team_metrics_scaled = scaler.fit_transform(team_metrics)
    
    # Calcular distancias
    target_idx = team_metrics.index.get_loc(target_team)
    distances = euclidean_distances([team_metrics_scaled[target_idx]], team_metrics_scaled)[0]
    
    # Encontrar más similares (excluyendo el mismo equipo)
    similar_indices = np.argsort(distances)[1:top_n+1]
    similar_teams = team_metrics.iloc[similar_indices].copy()
    similar_teams['distance'] = distances[similar_indices]
    similar_teams['similarity_score'] = 1 / (1 + similar_teams['distance'])
    
    return similar_teams.reset_index()

def create_radar_chart(df, teams_list, title="Comparación de Equipos"):
    """Crea un gráfico radar comparando equipos"""
    if not teams_list:
        return go.Figure()
    
    features = ['cycle_time', 'review_time', 'deploy_time', 'deployment_frequency', 'pr_size']
    team_data = df.groupby('equipo')[features].mean()
    
    fig = go.Figure()
    
    colors = px.colors.qualitative.Set1
    for i, team in enumerate(teams_list):
        if team in team_data.index:
            values = team_data.loc[team, features].tolist()
            values.append(values[0])  # Cerrar el polígono
            
            fig.add_trace(go.Scatterpolar(
                r=values,
                theta=features + [features[0]],
                fill='toself',
                name=team,
                line_color=colors[i % len(colors)]
            ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, max(team_data.max())])
        ),
        showlegend=True,
        title=title
    )
    
    return fig

def create_cluster_evolution_sankey(history_df):
    """Crea un diagrama Sankey mostrando evolución de clusters"""
    if history_df.empty:
        return go.Figure()
    
    # Preparar datos por mes
    history_df['fecha_ejecucion'] = pd.to_datetime(history_df['fecha_ejecucion'])
    history_df['mes'] = history_df['fecha_ejecucion'].dt.to_period('M').astype(str)
    
    # Obtener transiciones
    monthly_clusters = history_df.groupby(['equipo', 'mes'])['cluster'].first().reset_index()
    monthly_clusters = monthly_clusters.sort_values(['equipo', 'mes'])
    
    # Crear transiciones
    transitions = []
    for team in monthly_clusters['equipo'].unique():
        team_data = monthly_clusters[monthly_clusters['equipo'] == team].sort_values('mes')
        for i in range(len(team_data) - 1):
            source_cluster = team_data.iloc[i]['cluster']
            target_cluster = team_data.iloc[i + 1]['cluster']
            if source_cluster != target_cluster:
                transitions.append({
                    'equipo': team,
                    'source': f"Cluster {source_cluster}",
                    'target': f"Cluster {target_cluster}",
                    'mes_source': team_data.iloc[i]['mes'],
                    'mes_target': team_data.iloc[i + 1]['mes']
                })
    
    if not transitions:
        return go.Figure().add_annotation(text="No hay transiciones de cluster para mostrar")
    
    transitions_df = pd.DataFrame(transitions)
    transition_counts = transitions_df.groupby(['source', 'target']).size().reset_index(name='count')
    
    # Crear nodos únicos
    all_nodes = list(set(transition_counts['source'].tolist() + transition_counts['target'].tolist()))
    node_indices = {node: i for i, node in enumerate(all_nodes)}
    
    fig = go.Figure(data=[go.Sankey(
        node=dict(
            pad=15,
            thickness=20,
            line=dict(color="black", width=0.5),
            label=all_nodes,
            color=["lightblue" if "0" in node else "lightgreen" if "1" in node else "lightcoral" for node in all_nodes]
        ),
        link=dict(
            source=[node_indices[row['source']] for _, row in transition_counts.iterrows()],
            target=[node_indices[row['target']] for _, row in transition_counts.iterrows()],
            value=transition_counts['count'].tolist()
        )
    )])
    
    fig.update_layout(title_text="Transiciones entre Clusters", font_size=10)
    return fig

def create_performance_trend_analysis(df):
    """Análisis de tendencias de performance por equipo"""
    if 'fecha_ejecucion' not in df.columns:
        return go.Figure()
    
    df['fecha_ejecucion'] = pd.to_datetime(df['fecha_ejecucion'])
    df['mes_año'] = df['fecha_ejecucion'].dt.to_period('M').astype(str)
    
    # Calcular métricas mensuales por equipo
    monthly_metrics = df.groupby(['equipo', 'mes_año']).agg({
        'cycle_time': 'mean',
        'deployment_frequency': 'mean',
        'cluster': 'first',
        'categoria': 'first'
    }).reset_index()
    
    # Crear subplots
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Cycle Time por Equipo', 'Deployment Frequency por Equipo', 
                       'Distribución de Clusters', 'Performance Score'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    # Top 10 equipos por actividad
    top_teams = df.groupby('equipo').size().nlargest(10).index.tolist()
    
    colors = px.colors.qualitative.Set1
    for i, team in enumerate(top_teams):
        team_data = monthly_metrics[monthly_metrics['equipo'] == team]
        if not team_data.empty:
            # Cycle Time
            fig.add_trace(
                go.Scatter(x=team_data['mes_año'], y=team_data['cycle_time'], 
                          name=f'{team} - CT', line=dict(color=colors[i % len(colors)]),
                          showlegend=False),
                row=1, col=1
            )
            
            # Deployment Frequency
            fig.add_trace(
                go.Scatter(x=team_data['mes_año'], y=team_data['deployment_frequency'], 
                          name=f'{team} - DF', line=dict(color=colors[i % len(colors)]),
                          showlegend=False),
                row=1, col=2
            )
    
    # Distribución de clusters por mes
    cluster_dist = monthly_metrics.groupby(['mes_año', 'categoria']).size().reset_index(name='count')
    for categoria in cluster_dist['categoria'].unique():
        cat_data = cluster_dist[cluster_dist['categoria'] == categoria]
        fig.add_trace(
            go.Bar(x=cat_data['mes_año'], y=cat_data['count'], name=categoria),
            row=2, col=1
        )
    
    # Performance Score (combinado)
    monthly_metrics['performance_score'] = (
        (1 / (monthly_metrics['cycle_time'] + 1)) * 
        monthly_metrics['deployment_frequency']
    )
    
    avg_performance = monthly_metrics.groupby('mes_año')['performance_score'].mean().reset_index()
    fig.add_trace(
        go.Scatter(x=avg_performance['mes_año'], y=avg_performance['performance_score'],
                  mode='lines+markers', name='Performance Score Promedio',
                  line=dict(width=3, color='red')),
        row=2, col=2
    )
    
    fig.update_layout(height=800, title_text="Análisis de Tendencias de Performance")
    return fig

# ======== Inicializar App ========
print("🚀 Iniciando Dashboard Enhanced...")

# Verificar datos al inicio
test_df = load_data()
if not test_df.empty:
    print(f"✅ Datos cargados correctamente: {len(test_df)} registros de {test_df['equipo'].nunique()} equipos")
else:
    print("❌ No se pudieron cargar los datos")

app = dash.Dash(__name__, suppress_callback_exceptions=True)
app.title = "DevOps Clusters Dashboard - Enhanced"
server = app.server

# ======== Layout Mejorado ========
app.layout = html.Div([
    html.H1("🚀 DevOps Clusters Dashboard - Enhanced", style={'textAlign': 'center'}),
    
    # Auto-refresh deshabilitado para preservar filtros
    # dcc.Interval(id="interval", interval=60*1000, n_intervals=0),
    
    # Componente para refresh manual si es necesario
    html.Div([
        html.Button("🔄 Actualizar Datos", id="refresh-button", 
                   style={'margin': '10px', 'backgroundColor': '#1f77b4', 'color': 'white', 'border': 'none', 'padding': '10px', 'borderRadius': '5px'}),
        html.Span(id="last-update", style={'margin': '10px', 'fontSize': '12px', 'color': '#666'})
    ], style={'textAlign': 'center'}),
    
    dcc.Tabs(id="tabs", value="tab1", children=[
        dcc.Tab(label="📊 Resumen de Clusters", value="tab1"),
        dcc.Tab(label="👥 Análisis por Equipo", value="tab2"),
        dcc.Tab(label="🔍 Equipos Similares", value="tab3"),
        dcc.Tab(label="📈 Tendencias Temporales", value="tab4"),
        dcc.Tab(label="🔄 Evolución de Clusters", value="tab5"),
        dcc.Tab(label="📊 Benchmarks Industriales", value="tab6"),
    ]),
    
    html.Div(id="tabs-content")
])

# ======== Callback para timestamp de última actualización ========
@app.callback(
    Output("last-update", "children"),
    Input("refresh-button", "n_clicks")
)
def update_timestamp(n_clicks):
    if n_clicks is None:
        return "Dashboard iniciado"
    import datetime
    timestamp = datetime.datetime.now().strftime("%H:%M:%S")
    return f"Última actualización: {timestamp}"

# ======== Callback para renderizar pestañas ========
@app.callback(
    Output("tabs-content", "children"),
    [Input("tabs", "value"),
     Input("refresh-button", "n_clicks")]
)
def render_content(tab, n_clicks):
    df = load_data()
    history = load_history()
    
    # Actualizar timestamp de última actualización
    import datetime
    last_update = datetime.datetime.now().strftime("%H:%M:%S")
    
    if df.empty:
        return html.Div([
            html.H3("⚠ No hay datos para mostrar."),
            html.P("Ejecuta 'python train_knn_clusters.py' para generar datos si es necesario"),
            html.P("O verifica que el archivo data/clusters_output.csv exista")
        ])
    
    numeric_cols = df.select_dtypes(include="number").columns
    metricas = [c for c in numeric_cols if c not in ["cluster"]]
    
    if tab == "tab1":
        # Filtro de dataset split si existe la columna
        split_filter = html.Div()
        if 'dataset_split' in df.columns:
            split_options = [{'label': 'Todos', 'value': 'all'}]
            split_options.extend([{'label': val, 'value': val} for val in df['dataset_split'].unique()])
            split_filter = html.Div([
                html.Label("🎯 Filtrar por Conjunto de Datos:"),
                dcc.Dropdown(
                    id="split-filter",
                    options=split_options,
                    value="all",
                    style={'marginBottom': '20px'}
                )
            ])
        
        return html.Div([
            split_filter,
            html.H3("🎯 Selección de Métricas"),
            html.Div([
                html.Div([
                    html.Label("Eje X"),
                    dcc.Dropdown(
                        id="x-metric",
                        options=[{"label": m, "value": m} for m in metricas],
                        value="cycle_time"
                    ),
                ], className="six columns"),
                html.Div([
                    html.Label("Eje Y"),
                    dcc.Dropdown(
                        id="y-metric",
                        options=[{"label": m, "value": m} for m in metricas],
                        value="deployment_frequency"
                    ),
                ], className="six columns"),
            ], className="row"),
            
            dcc.Graph(id="scatter-graph"),
            
            html.H3("📋 Resumen por Cluster"),
            dash_table.DataTable(id="summary-table", page_size=10),
            
            html.H3("📊 Distribución y Tendencias"),
            html.Div([
                html.Div([dcc.Graph(id="monthly-pr-graph")], className="six columns"),
                html.Div([dcc.Graph(id="monthly-team-graph")], className="six columns"),
            ], className="row"),
        ])
    
    elif tab == "tab2":
        return html.Div([
            html.H3("🎯 Análisis Detallado por Cluster"),
            html.Label("Selecciona un Cluster"),
            dcc.Dropdown(
                id="cluster-filter",
                options=[{"label": f"Cluster {c} - {cat}", "value": c} 
                        for c, cat in df.groupby('cluster')['categoria'].first().items()],
                value=df["cluster"].unique()[0] if len(df["cluster"].unique()) > 0 else None
            ),
            html.Div(id="cluster-detail")
        ])
    
    elif tab == "tab3":
        equipos_disponibles = sorted(df['equipo'].unique())
        return html.Div([
            html.H3("🔍 Análisis de Equipos Similares"),
            html.Div([
                html.Label("Selecciona un Equipo de Referencia"),
                dcc.Dropdown(
                    id="team-selector",
                    options=[{"label": team, "value": team} for team in equipos_disponibles],
                    value=equipos_disponibles[0] if equipos_disponibles else None
                ),
            ]),
            html.Br(),
            html.Div(id="similar-teams-content")
        ])
    
    elif tab == "tab4":
        return html.Div([
            html.H3("📈 Análisis de Tendencias Temporales"),
            html.P("Evolución de performance de equipos desde 2024 hasta 2025"),
            dcc.Graph(id="performance-trends"),
            
            html.H3("📊 Métricas Históricas"),
            html.Label("Selecciona métrica para análisis temporal"),
            dcc.Dropdown(
                id="metric-selector",
                options=[{"label": m, "value": m} for m in metricas],
                value="cycle_time"
            ),
            html.Div(id="historical-analysis")
        ])
    
    elif tab == "tab5":
        return html.Div([
            html.H3("🔄 Evolución de Clusters"),
            html.P("Cómo los equipos han cambiado de cluster a lo largo del tiempo"),
            dcc.Graph(id="cluster-evolution"),
            
            html.H3("📊 Matriz de Transiciones"),
            html.Div(id="transition-matrix")
        ])
    
    elif tab == "tab6":
        return create_benchmarks_tab(df, history)

# ======== Callbacks existentes mejorados ========
@app.callback(
    [Output("scatter-graph", "figure"),
     Output("summary-table", "data"),
     Output("summary-table", "columns"),
     Output("monthly-pr-graph", "figure"),
     Output("monthly-team-graph", "figure")],
    [Input("x-metric", "value"),
     Input("y-metric", "value"),
     Input("split-filter", "value")]
)
def update_scatter(x_metric, y_metric, split_filter):
    df = load_data()
    if df.empty:
        return px.scatter(), [], [], px.box(), px.line()

    # Filtrar por conjunto de datos si está especificado
    if split_filter and split_filter != 'all' and 'dataset_split' in df.columns:
        df = df[df['dataset_split'] == split_filter]
        
    # Agregar información del conjunto de datos al título si existe
    title_suffix = ""
    if 'dataset_split' in df.columns and split_filter != 'all':
        count = len(df)
        title_suffix = f" - {split_filter} ({count} equipos)"
    elif 'dataset_split' in df.columns:
        train_count = len(df[df['dataset_split'] == 'Entrenamiento']) if 'Entrenamiento' in df['dataset_split'].values else 0
        test_count = len(df[df['dataset_split'] == 'Test']) if 'Test' in df['dataset_split'].values else 0
        title_suffix = f" - Total: {len(df)} equipos (🎓 {train_count} entrenamiento, 🧪 {test_count} test)"

    # Scatter plot mejorado con más información
    hover_data = ["equipo", "cluster", "categoria"]
    if 'dataset_split' in df.columns:
        hover_data.append("dataset_split")
    
    fig_scatter = px.scatter(
        df, x=x_metric, y=y_metric, color="categoria",
        size="pr_size", hover_data=hover_data,
        title=f"🎯 {x_metric} vs {y_metric} por Categoría de Performance{title_suffix}",
        color_discrete_map={
            "Elite performers": "#2E8B57",
            "Medium performers": "#4682B4", 
            "Low performers": "#CD5C5C",
            "Sin datos de despliegue": "#808080"
        }
    )
    fig_scatter.update_layout(height=500)

    # Resumen mejorado - incluir dataset_split si existe
    groupby_cols = ["cluster", "categoria"]
    if 'dataset_split' in df.columns:
        groupby_cols.append("dataset_split")
    
    summary = df.groupby(groupby_cols).agg({
        'cycle_time': ['mean', 'std'],
        'deployment_frequency': ['mean', 'std'],
        'review_time': ['mean', 'std'],
        'pr_size': ['mean', 'count']
    }).round(2)
    
    summary.columns = ['_'.join(col).strip() for col in summary.columns]
    summary = summary.reset_index()
    
    # Agregar emojis para mejor visualización del dataset_split
    if 'dataset_split' in summary.columns:
        summary['dataset_split'] = summary['dataset_split'].replace({
            'Entrenamiento': '🎓 Entrenamiento',
            'Test': '🧪 Test'
        })
    
    columns = [{"name": i, "id": i} for i in summary.columns]

    # Gráficos mensuales mejorados
    # Detectar columna de fecha disponible
    date_col = None
    if "created_at" in df.columns:
        date_col = "created_at"
        df["created_at"] = pd.to_datetime(df["created_at"])
        df["mes"] = df["created_at"].dt.to_period("M").astype(str)
    elif "fecha_ejecucion" in df.columns:
        date_col = "fecha_ejecucion"
        df["fecha_ejecucion"] = pd.to_datetime(df["fecha_ejecucion"])
        df["mes"] = df["fecha_ejecucion"].dt.to_period("M").astype(str)
    
    if date_col:
        fig_monthly_pr = px.violin(
            df, x="mes", y=x_metric, color="categoria", 
            title=f"📊 Distribución mensual de {x_metric} (datos temporales reales)",
            box=True
        )
        
        # Top 10 equipos para tendencias
        top_teams = df.groupby('equipo').size().nlargest(10).index
        df_top = df[df['equipo'].isin(top_teams)]
        
        monthly_team = df_top.groupby(["mes", "equipo"])[x_metric].mean().reset_index()
        fig_monthly_team = px.line(
            monthly_team, x="mes", y=x_metric, color="equipo",
            title=f"📈 Evolución mensual de {x_metric} (Top 10 Equipos - datos reales)"
        )
    else:
        fig_monthly_pr = px.box()
        fig_monthly_team = px.line()

    return fig_scatter, summary.to_dict("records"), columns, fig_monthly_pr, fig_monthly_team

# ======== Nuevos Callbacks ========
@app.callback(
    Output("similar-teams-content", "children"),
    Input("team-selector", "value"),
    prevent_initial_call=True
)
def update_similar_teams(selected_team):
    if not selected_team:
        return html.Div()
    
    df = load_data()
    similar_teams = find_similar_teams(df, selected_team, top_n=5)
    
    if similar_teams.empty:
        return html.Div([html.P(f"No se encontraron equipos similares a {selected_team}")])
    
    # Crear radar chart
    teams_to_compare = [selected_team] + similar_teams['equipo'].tolist()
    radar_fig = create_radar_chart(df, teams_to_compare, 
                                  f"🎯 Comparación: {selected_team} vs Equipos Similares")
    
    return html.Div([
        html.H4(f"🎯 Equipos similares a: {selected_team}"),
        dcc.Graph(figure=radar_fig),
        
        html.H4("📊 Ranking de Similitud"),
        dash_table.DataTable(
            data=similar_teams.round(3).to_dict("records"),
            columns=[{"name": i, "id": i} for i in similar_teams.columns],
            style_cell={'textAlign': 'left'},
            style_data_conditional=[
                {
                    'if': {'row_index': 0},
                    'backgroundColor': '#90EE90',
                    'color': 'black',
                }
            ]
        )
    ])

@app.callback(
    Output("performance-trends", "figure"),
    Input("refresh-button", "n_clicks")
)
def update_performance_trends(n_clicks):
    df = load_data()
    return create_performance_trend_analysis(df)

@app.callback(
    Output("cluster-evolution", "figure"),
    Input("refresh-button", "n_clicks")
)
def update_cluster_evolution(n_clicks):
    history = load_history()
    return create_cluster_evolution_sankey(history)

@app.callback(
    Output("historical-analysis", "children"),
    Input("metric-selector", "value"),
    prevent_initial_call=True
)
def update_historical_analysis(metric):
    history = load_history()
    if history.empty or not metric:
        return html.Div()

    history["fecha_ejecucion"] = pd.to_datetime(history["fecha_ejecucion"])
    history["mes_año"] = history["fecha_ejecucion"].dt.to_period('M').astype(str)
    
    # Análisis por equipo
    top_teams = history.groupby('equipo').size().nlargest(10).index
    history_top = history[history['equipo'].isin(top_teams)]
    
    fig_metric = px.line(
        history_top.groupby(['mes_año', 'equipo'])[metric].mean().reset_index(),
        x="mes_año", y=metric, color="equipo",
        title=f"📈 Evolución histórica de {metric}"
    )
    
    # Análisis de clusters
    cluster_evolution = history.groupby(['mes_año', 'categoria']).size().reset_index(name='count')
    fig_clusters = px.area(
        cluster_evolution, x="mes_año", y="count", color="categoria",
        title="🔄 Evolución de distribución de clusters"
    )
    
    return html.Div([
        dcc.Graph(figure=fig_metric),
        dcc.Graph(figure=fig_clusters)
    ])

# ======== Callbacks existentes (cluster detail) ========
@app.callback(
    Output("cluster-detail", "children"),
    Input("cluster-filter", "value"),
    prevent_initial_call=True
)
def update_cluster_detail(cluster_id):
    df = load_data()
    if df.empty or cluster_id is None:
        return html.Div()

    filtered = df[df["cluster"] == cluster_id]
    
    # Gráfico de barras mejorado
    fig = px.bar(
        filtered.groupby('equipo')[['cycle_time', 'review_time', 'deploy_time', 'deployment_frequency']].mean().reset_index().head(15),
        x="equipo",
        y=["cycle_time", "review_time", "deploy_time", "deployment_frequency"],
        barmode="group",
        title=f"📊 Métricas del {filtered['categoria'].iloc[0]} (Cluster {cluster_id})"
    )
    fig.update_xaxes(tickangle=45)
    
    return html.Div([
        dcc.Graph(figure=fig),
        html.H4("📋 Equipos en este cluster"),
        dash_table.DataTable(
            data=filtered[['equipo', 'cycle_time', 'review_time', 'deploy_time', 'deployment_frequency', 'pr_size']].round(2).to_dict("records"),
            columns=[{"name": i, "id": i} for i in ['equipo', 'cycle_time', 'review_time', 'deploy_time', 'deployment_frequency', 'pr_size']],
            page_size=15,
            sort_action="native",
            filter_action="native"
        )
    ])

def create_benchmarks_tab(df, df_history):
    """Tab con análisis de benchmarks industriales y patrones problemáticos"""
    
    if df.empty:
        return html.Div([
            html.H3("📊 Benchmarks Industriales"),
            html.P("⚠️ No hay datos disponibles para análisis")
        ])
    
    # Análisis de benchmarks si existen las columnas
    benchmarks_content = []
    
    # 1. Distribución por categoría de performance
    if 'enhanced_categoria' in df.columns:
        categoria_counts = df['enhanced_categoria'].value_counts()
        
        # Gráfico de distribución por categoría
        fig_categoria = px.pie(
            values=categoria_counts.values,
            names=categoria_counts.index,
            title="📊 Distribución según Benchmarks Industriales",
            color_discrete_map={
                'Elite performers': '#00cc44',
                'Good performers': '#66b3ff', 
                'Fair performers': '#ffcc00',
                'Needs Focus': '#ff4444'
            }
        )
        fig_categoria.update_traces(textposition='inside', textinfo='percent+label')
        
        benchmarks_content.extend([
            html.H4("🎯 Clasificación según Benchmarks Industriales"),
            dcc.Graph(figure=fig_categoria)
        ])
        
        # Tabla resumen por categoría
        benchmarks_content.append(
            html.Div([
                html.H5("📋 Resumen por Categoría"),
                html.Table([
                    html.Thead([
                        html.Tr([
                            html.Th("Categoría"),
                            html.Th("Equipos"),
                            html.Th("Porcentaje"),
                            html.Th("Descripción")
                        ])
                    ]),
                    html.Tbody([
                        html.Tr([
                            html.Td("🏆 Elite Performers", style={'color': '#00cc44', 'font-weight': 'bold'}),
                            html.Td(categoria_counts.get('Elite performers', 0)),
                            html.Td(f"{(categoria_counts.get('Elite performers', 0)/len(df)*100):.1f}%"),
                            html.Td("Excelente performance en todas las métricas industriales")
                        ]),
                        html.Tr([
                            html.Td("✅ Good Performers", style={'color': '#66b3ff', 'font-weight': 'bold'}),
                            html.Td(categoria_counts.get('Good performers', 0)),
                            html.Td(f"{(categoria_counts.get('Good performers', 0)/len(df)*100):.1f}%"),
                            html.Td("Buen performance general, algunas oportunidades de mejora")
                        ]),
                        html.Tr([
                            html.Td("⚠️ Fair Performers", style={'color': '#ffcc00', 'font-weight': 'bold'}),
                            html.Td(categoria_counts.get('Fair performers', 0)),
                            html.Td(f"{(categoria_counts.get('Fair performers', 0)/len(df)*100):.1f}%"),
                            html.Td("Performance promedio, varias áreas necesitan atención")
                        ]),
                        html.Tr([
                            html.Td("🚨 Needs Focus", style={'color': '#ff4444', 'font-weight': 'bold'}),
                            html.Td(categoria_counts.get('Needs Focus', 0)),
                            html.Td(f"{(categoria_counts.get('Needs Focus', 0)/len(df)*100):.1f}%"),
                            html.Td("Performance por debajo de estándares industriales, requiere intervención")
                        ])
                    ])
                ], style={'width': '100%', 'border': '1px solid #ddd', 'border-collapse': 'collapse'})
            ], style={'margin': '20px 0'})
        )
    
    # 2. Enhanced Performance Score vs Quality Penalty
    if 'enhanced_performance_score' in df.columns and 'quality_penalty' in df.columns:
        fig_score_penalty = px.scatter(
            df,
            x='enhanced_performance_score',
            y='quality_penalty',
            color='enhanced_categoria' if 'enhanced_categoria' in df.columns else 'categoria',
            title="🎯 Performance Score vs Penalizaciones por Patrones Problemáticos",
            labels={
                'enhanced_performance_score': 'Enhanced Performance Score',
                'quality_penalty': 'Quality Penalty',
                'enhanced_categoria': 'Categoría'
            },
            hover_data=['equipo'] if 'equipo' in df.columns else None
        )
        
        benchmarks_content.extend([
            html.H4("🔍 Análisis de Performance vs Penalizaciones"),
            dcc.Graph(figure=fig_score_penalty),
            html.P([
                "💡 ", html.Strong("Interpretación:"), 
                " Equipos en la zona superior derecha tienen buen performance pero muchas penalizaciones (patrones problemáticos). ",
                "Equipos en la zona inferior izquierda necesitan mejora general."
            ])
        ])
    
    # 3. Patrones problemáticos por equipo (si hay datos suficientes)
    if 'quality_penalty' in df.columns:
        # Top 10 equipos con más penalizaciones
        top_penalties = df.groupby('equipo')['quality_penalty'].mean().sort_values(ascending=False).head(10)
        
        if not top_penalties.empty:
            fig_penalties = px.bar(
                x=top_penalties.values,
                y=top_penalties.index,
                orientation='h',
                title="🚨 Top 10 Equipos con Más Patrones Problemáticos",
                labels={'x': 'Quality Penalty Promedio', 'y': 'Equipo'}
            )
            fig_penalties.update_layout(yaxis={'categoryorder': 'total ascending'})
            
            benchmarks_content.extend([
                html.H4("🚨 Equipos con Patrones Problemáticos"),
                dcc.Graph(figure=fig_penalties),
                html.P([
                    "⚠️ ", html.Strong("Alerta:"), 
                    " Estos equipos muestran patrones como PRs grandes con revisiones superficiales, ",
                    "ciclos rápidos pero deploys lentos, etc."
                ])
            ])
    
    # 4. Recomendaciones generales
    if 'enhanced_categoria' in df.columns:
        categoria_counts = df['enhanced_categoria'].value_counts()
        needs_focus_pct = (categoria_counts.get('Needs Focus', 0) / len(df)) * 100
        fair_pct = (categoria_counts.get('Fair performers', 0) / len(df)) * 100
        
        recommendations = []
        
        if needs_focus_pct > 30:
            recommendations.append("🚨 Más del 30% de equipos necesitan intervención urgente")
        if fair_pct > 25:
            recommendations.append("⚠️ Muchos equipos en nivel intermedio necesitan optimización")
        if 'quality_penalty' in df.columns and df['quality_penalty'].mean() > 1:
            recommendations.append("🔍 Patrones problemáticos detectados: enfocar en calidad de revisiones")
        
        if recommendations:
            benchmarks_content.extend([
                html.H4("💡 Recomendaciones Estratégicas"),
                html.Ul([html.Li(rec) for rec in recommendations])
            ])
    
    # Si no hay datos de benchmarks, mostrar mensaje
    if not benchmarks_content:
        benchmarks_content = [
            html.H4("📊 Benchmarks Industriales"),
            html.P("⚠️ Los datos no incluyen análisis de benchmarks industriales."),
            html.P("Para obtener este análisis, ejecuta el script train_with_industry_benchmarks.py")
        ]
    
    return html.Div([
        html.H3("📊 Análisis con Benchmarks Industriales", style={'color': '#2E86AB', 'textAlign': 'center'}),
        html.Hr(),
        html.P([
            "Este análisis utiliza benchmarks de la industria para evaluar el performance de los equipos ",
            "y detectar patrones problemáticos como PRs grandes con revisiones superficiales."
        ], style={'textAlign': 'center', 'margin': '20px 0'}),
        html.Div(benchmarks_content)
    ])

if __name__ == "__main__":
    import sys
    
    # Leer argumentos de línea de comandos
    port = 8051  # Puerto por defecto
    host = "0.0.0.0"
    
    if "--port" in sys.argv:
        try:
            port_index = sys.argv.index("--port")
            if port_index + 1 < len(sys.argv):
                port = int(sys.argv[port_index + 1])
        except (ValueError, IndexError):
            print("⚠️  Puerto inválido, usando 8051 por defecto")
    
    if "--host" in sys.argv:
        try:
            host_index = sys.argv.index("--host")
            if host_index + 1 < len(sys.argv):
                host = sys.argv[host_index + 1]
        except (ValueError, IndexError):
            print("⚠️  Host inválido, usando 0.0.0.0 por defecto")
    
    print(f"🚀 Iniciando dashboard en {host}:{port}")
    app.run(host=host, port=port, debug=True)