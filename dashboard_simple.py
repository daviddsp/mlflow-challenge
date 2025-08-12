import pandas as pd
import dash
from dash import dcc, html, dash_table, Input, Output
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import os

# ======== Funciones para cargar datos ========
def load_data():
    possible_paths = [
        "data/clusters_output_balanced.csv",
        "data/clusters_output.csv",
        "./data/clusters_output.csv",
    ]
    
    for file_path in possible_paths:
        if os.path.exists(file_path):
            print(f"📊 Cargando datos desde: {file_path}")
            df = pd.read_csv(file_path)
            return df
    
    print("❌ No se encontraron archivos de datos")
    return pd.DataFrame()

# ======== Inicializar App ========
print("🚀 Iniciando Dashboard Simple...")

# Verificar datos al inicio
test_df = load_data()
if not test_df.empty:
    print(f"✅ Datos cargados correctamente: {len(test_df)} registros de {test_df['equipo'].nunique()} equipos")
else:
    print("❌ No se pudieron cargar los datos")

app = dash.Dash(__name__)
app.title = "DevOps Dashboard - Simple"
server = app.server

# ======== Layout Simplificado ========
app.layout = html.Div([
    html.H1("🚀 DevOps Dashboard - Versión Simple", style={'textAlign': 'center'}),
    
    html.Div([
        html.Button("🔄 Actualizar", id="refresh-btn", 
                   style={'margin': '10px', 'backgroundColor': '#1f77b4', 'color': 'white', 'border': 'none', 'padding': '10px', 'borderRadius': '5px'}),
        html.Span(id="status", style={'margin': '10px', 'fontSize': '12px', 'color': '#666'})
    ], style={'textAlign': 'center'}),
    
    html.Div([
        html.H3("📊 Resumen de Clusters"),
        html.Div(id="summary-content"),
        
        html.H3("📈 Gráfico de Clusters"),
        dcc.Graph(id="simple-graph"),
        
        html.H3("📋 Tabla de Equipos"),
        html.Div(id="table-content")
    ], style={'margin': '20px'})
])

# ======== Callbacks Simplificados ========
@app.callback(
    Output("status", "children"),
    Input("refresh-btn", "n_clicks")
)
def update_status(n_clicks):
    if n_clicks is None:
        return "Dashboard iniciado ✅"
    import datetime
    timestamp = datetime.datetime.now().strftime("%H:%M:%S")
    return f"Actualizado: {timestamp} ✅"

@app.callback(
    [Output("summary-content", "children"),
     Output("simple-graph", "figure"),
     Output("table-content", "children")],
    Input("refresh-btn", "n_clicks")
)
def update_dashboard(n_clicks):
    try:
        df = load_data()
        
        if df.empty:
            return (
                html.P("⚠️ No hay datos disponibles"),
                px.scatter(title="No hay datos"),
                html.P("No hay datos para la tabla")
            )
        
        # Resumen
        cluster_counts = df['cluster'].value_counts().sort_index() if 'cluster' in df.columns else pd.Series()
        summary = html.Div([
            html.P(f"📊 Total equipos: {len(df)}"),
            html.P(f"🎯 Clusters: {len(cluster_counts)}"),
            html.Ul([html.Li(f"Cluster {k}: {v} equipos") for k, v in cluster_counts.items()])
        ])
        
        # Gráfico simple
        if 'cycle_time' in df.columns and 'deployment_frequency' in df.columns:
            fig = px.scatter(
                df, 
                x='cycle_time', 
                y='deployment_frequency', 
                color='cluster' if 'cluster' in df.columns else None,
                hover_data=['equipo'] if 'equipo' in df.columns else None,
                title="Cycle Time vs Deployment Frequency"
            )
        else:
            fig = px.bar(x=['Sin datos'], y=[1], title="Datos no disponibles")
        
        # Tabla simple
        display_cols = ['equipo', 'cluster'] if all(c in df.columns for c in ['equipo', 'cluster']) else df.columns[:3]
        table = dash_table.DataTable(
            data=df[display_cols].head(10).to_dict('records'),
            columns=[{"name": col, "id": col} for col in display_cols],
            page_size=10,
            style_cell={'textAlign': 'left'},
            style_header={'backgroundColor': 'rgb(230, 230, 230)', 'fontWeight': 'bold'}
        )
        
        return summary, fig, table
        
    except Exception as e:
        error_msg = f"❌ Error: {str(e)}"
        return (
            html.P(error_msg),
            px.scatter(title=error_msg),
            html.P(error_msg)
        )

if __name__ == "__main__":
    import sys
    port = 8052
    host = "0.0.0.0"
    
    if "--port" in sys.argv:
        try:
            port_index = sys.argv.index("--port")
            if port_index + 1 < len(sys.argv):
                port = int(sys.argv[port_index + 1])
        except (ValueError, IndexError):
            print("⚠️  Puerto inválido, usando 8052 por defecto")
    
    if "--host" in sys.argv:
        try:
            host_index = sys.argv.index("--host")
            if host_index + 1 < len(sys.argv):
                host = sys.argv[host_index + 1]
        except (ValueError, IndexError):
            print("⚠️  Host inválido, usando 0.0.0.0 por defecto")
    
    print(f"🚀 Iniciando dashboard simple en {host}:{port}")
    print(f"📊 Accede en: http://localhost:{port}")
    app.run(host=host, port=port, debug=True)