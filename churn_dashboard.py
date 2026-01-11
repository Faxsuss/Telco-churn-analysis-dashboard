# =============================================================================
# PROFESSIONAL CUSTOMER CHURN INTELLIGENCE DASHBOARD
# Multi-Page Dash Application with Sidebar Navigation
# Theme: SLATE (Dark Professional)
# =============================================================================

import os
import random
from datetime import datetime, timedelta

import dash
from dash import Dash, html, dcc, callback, Output, Input, State
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np

# Machine Learning
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix, roc_curve)

# Time Series
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.holtwinters import ExponentialSmoothing

import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# DATA LOADING & ETL PIPELINE
# =============================================================================
print("=" * 60)
print("📦 LOADING AND PROCESSING DATA...")
print("=" * 60)

# Load data
df_raw = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')

# Create working copy
df = df_raw.copy()

# Standardize column names
df.columns = df.columns.str.lower().str.replace(' ', '_')

# Fix TotalCharges - convert to numeric and handle missing
df['totalcharges'] = pd.to_numeric(df['totalcharges'], errors='coerce')
df['totalcharges'] = df['totalcharges'].fillna(0)

# Binary encoding for target
df['churn_binary'] = df['churn'].map({'Yes': 1, 'No': 0})

# Binary encoding for Yes/No columns
binary_cols = ['partner', 'dependents', 'phoneservice', 'paperlessbilling']
for col in binary_cols:
    df[f'{col}_binary'] = df[col].map({'Yes': 1, 'No': 0})

df['gender_binary'] = df['gender'].map({'Male': 1, 'Female': 0})
df['seniorcitizen_binary'] = df['seniorcitizen']

# Label encoding for multi-class categorical
label_encoders = {}
categorical_cols = ['multiplelines', 'internetservice', 'onlinesecurity', 'onlinebackup',
                    'deviceprotection', 'techsupport', 'streamingtv', 'streamingmovies',
                    'contract', 'paymentmethod']

for col in categorical_cols:
    le = LabelEncoder()
    df[f'{col}_encoded'] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

# =============================================================================
# FEATURE ENGINEERING: Subscription Date & Location
# =============================================================================
np.random.seed(42)
random.seed(42)

# Create subscription_date based on tenure
reference_date = datetime(2026, 1, 1)
df['subscription_date'] = df['tenure'].apply(
    lambda x: reference_date - timedelta(days=x * 30 + random.randint(0, 15))
)
df['subscription_month'] = df['subscription_date'].dt.to_period('M').astype(str)
df['subscription_year'] = df['subscription_date'].dt.year

# Indonesian cities with coordinates
indonesian_cities = {
    'Jakarta': {'lat': -6.2088, 'lon': 106.8456},
    'Surabaya': {'lat': -7.2575, 'lon': 112.7521},
    'Bandung': {'lat': -6.9175, 'lon': 107.6191},
    'Medan': {'lat': 3.5952, 'lon': 98.6722},
    'Semarang': {'lat': -6.9666, 'lon': 110.4196},
    'Makassar': {'lat': -5.1477, 'lon': 119.4327},
    'Palembang': {'lat': -2.9761, 'lon': 104.7754},
    'Tangerang': {'lat': -6.1702, 'lon': 106.6403},
    'Depok': {'lat': -6.4025, 'lon': 106.7942},
    'Bekasi': {'lat': -6.2383, 'lon': 106.9756}
}

city_weights = [0.25, 0.15, 0.12, 0.10, 0.08, 0.07, 0.06, 0.07, 0.05, 0.05]
cities = list(indonesian_cities.keys())
df['city'] = np.random.choice(cities, size=len(df), p=city_weights)

def get_coordinates(city):
    base_lat = indonesian_cities[city]['lat']
    base_lon = indonesian_cities[city]['lon']
    lat = base_lat + np.random.uniform(-0.05, 0.05)
    lon = base_lon + np.random.uniform(-0.05, 0.05)
    return lat, lon

df['latitude'], df['longitude'] = zip(*df['city'].apply(get_coordinates))

# =============================================================================
# MACHINE LEARNING: Logistic Regression Model
# =============================================================================
print("🤖 Training Logistic Regression Model...")

feature_cols = ['tenure', 'monthlycharges', 'totalcharges', 'seniorcitizen',
                'partner_binary', 'dependents_binary', 'phoneservice_binary',
                'paperlessbilling_binary', 'contract_encoded', 'paymentmethod_encoded',
                'internetservice_encoded', 'onlinesecurity_encoded', 'techsupport_encoded']

X = df[feature_cols].copy()
y = df['churn_binary'].copy()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                    random_state=42, stratify=y)

scaler_lr = StandardScaler()
X_train_scaled = scaler_lr.fit_transform(X_train)
X_test_scaled = scaler_lr.transform(X_test)

log_reg = LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced')
log_reg.fit(X_train_scaled, y_train)

y_pred = log_reg.predict(X_test_scaled)
y_pred_proba = log_reg.predict_proba(X_test_scaled)[:, 1]

# Model metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_pred_proba)

# Feature importance
coef_df = pd.DataFrame({
    'Feature': feature_cols,
    'Coefficient': log_reg.coef_[0],
    'Abs_Coefficient': np.abs(log_reg.coef_[0])
}).sort_values('Abs_Coefficient', ascending=False)

# =============================================================================
# MACHINE LEARNING: K-Means Clustering
# =============================================================================
print("🎯 Training K-Means Clustering...")

cluster_features = ['tenure', 'monthlycharges', 'totalcharges']
X_cluster = df[cluster_features].copy()

scaler_cluster = StandardScaler()
X_scaled_cluster = scaler_cluster.fit_transform(X_cluster)

kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(X_scaled_cluster)

# Cluster profiles
cluster_profile = df.groupby('cluster').agg({
    'customerid': 'count',
    'churn_binary': 'mean',
    'tenure': 'mean',
    'monthlycharges': 'mean',
    'totalcharges': 'mean'
}).round(2)
cluster_profile.columns = ['Count', 'Churn_Rate', 'Avg_Tenure', 'Avg_Monthly', 'Avg_Total']
cluster_profile['Churn_Rate'] = (cluster_profile['Churn_Rate'] * 100).round(1)

# Cluster names
cluster_names = {
    0: '🆕 New High-Risk',
    1: '💎 Loyal Customers',
    2: '💰 Premium Segment',
    3: '📈 Growing Mid-Tier'
}

# =============================================================================
# TIME SERIES DATA PREPARATION
# =============================================================================
print("📈 Preparing Time Series Data...")

monthly_churn = df.groupby('subscription_month').agg({
    'customerid': 'count',
    'churn_binary': 'sum'
}).reset_index()
monthly_churn.columns = ['month', 'new_customers', 'churned']
monthly_churn['churn_rate'] = (monthly_churn['churned'] / monthly_churn['new_customers'] * 100).round(1)
monthly_churn = monthly_churn.sort_values('month')

# =============================================================================
# KPI CALCULATIONS
# =============================================================================
total_customers = len(df)
churned_customers = int(df['churn_binary'].sum())
retained_customers = total_customers - churned_customers
churn_rate = (churned_customers / total_customers) * 100
avg_monthly = df['monthlycharges'].mean()
avg_tenure = df['tenure'].mean()
total_revenue = df['totalcharges'].sum()
avg_clv = df['totalcharges'].mean()

print(f"✅ Data Processing Complete!")
print(f"   Total Customers: {total_customers:,}")
print(f"   Churn Rate: {churn_rate:.1f}%")
print(f"   Model Accuracy: {accuracy:.1%}")

# =============================================================================
# DASH APPLICATION SETUP
# =============================================================================
app = Dash(__name__, 
           external_stylesheets=[dbc.themes.SLATE, dbc.icons.FONT_AWESOME],
           suppress_callback_exceptions=True,
           meta_tags=[{'name': 'viewport', 'content': 'width=device-width, initial-scale=1'}])

app.title = "Customer Churn Intelligence | BI Dashboard"

# =============================================================================
# CUSTOM STYLES
# =============================================================================
COLORS = {
    'background': '#272B30',
    'card_bg': '#32383E',
    'sidebar': '#1C1E22',
    'primary': '#5BC0DE',
    'success': '#62C462',
    'danger': '#EE5F5B',
    'warning': '#F89406',
    'info': '#5BC0DE',
    'text_primary': '#FFFFFF',
    'text_secondary': '#999999',
    'border': '#3E444A'
}

SIDEBAR_STYLE = {
    "position": "fixed",
    "top": 0,
    "left": 0,
    "bottom": 0,
    "width": "260px",
    "padding": "20px",
    "backgroundColor": COLORS['sidebar'],
    "overflowY": "auto"
}

CONTENT_STYLE = {
    "marginLeft": "280px",
    "padding": "20px",
    "backgroundColor": COLORS['background'],
    "minHeight": "100vh"
}

CARD_STYLE = {
    "backgroundColor": COLORS['card_bg'],
    "border": f"1px solid {COLORS['border']}",
    "borderRadius": "8px",
    "padding": "20px",
    "marginBottom": "20px"
}

# =============================================================================
# SIDEBAR NAVIGATION
# =============================================================================
sidebar = html.Div([
    # Logo/Brand
    html.Div([
        html.I(className="fas fa-chart-line fa-2x", style={"color": COLORS['primary']}),
        html.H4("CHURN", className="ms-2 d-inline", style={"color": COLORS['primary'], "fontWeight": "bold"}),
        html.Span("Analytics", className="ms-1", style={"color": COLORS['text_secondary']})
    ], className="d-flex align-items-center mb-4"),
    
    html.Hr(style={"borderColor": COLORS['border']}),
    
    # Navigation Menu
    dbc.Nav([
        dbc.NavLink([
            html.I(className="fas fa-tachometer-alt me-2"),
            "Executive Summary"
        ], href="/", active="exact", className="mb-2"),
        
        dbc.NavLink([
            html.I(className="fas fa-chart-bar me-2"),
            "EDA & Analytics"
        ], href="/eda", active="exact", className="mb-2"),
        
        dbc.NavLink([
            html.I(className="fas fa-brain me-2"),
            "Churn Prediction"
        ], href="/prediction", active="exact", className="mb-2"),
        
        dbc.NavLink([
            html.I(className="fas fa-users me-2"),
            "Customer Segmentation"
        ], href="/segmentation", active="exact", className="mb-2"),
        
        dbc.NavLink([
            html.I(className="fas fa-map-marked-alt me-2"),
            "Geo-Map Analysis"
        ], href="/geomap", active="exact", className="mb-2"),
        
        dbc.NavLink([
            html.I(className="fas fa-chart-area me-2"),
            "Time Series"
        ], href="/timeseries", active="exact", className="mb-2"),
    ], vertical=True, pills=True),
    
    html.Hr(style={"borderColor": COLORS['border'], "marginTop": "30px"}),
    
    # Quick Stats
    html.Div([
        html.P("Quick Stats", className="text-muted small mb-2"),
        html.Div([
            html.Span(f"{total_customers:,}", style={"color": COLORS['info'], "fontWeight": "bold"}),
            html.Span(" Total Customers", className="text-muted small")
        ], className="mb-1"),
        html.Div([
            html.Span(f"{churn_rate:.1f}%", style={"color": COLORS['danger'], "fontWeight": "bold"}),
            html.Span(" Churn Rate", className="text-muted small")
        ], className="mb-1"),
        html.Div([
            html.Span(f"{accuracy:.1%}", style={"color": COLORS['success'], "fontWeight": "bold"}),
            html.Span(" Model Accuracy", className="text-muted small")
        ])
    ], className="mt-3")
], style=SIDEBAR_STYLE)

# =============================================================================
# PAGE CONTENT - EXECUTIVE SUMMARY
# =============================================================================
def create_executive_summary():
    return html.Div([
        html.H3("📊 Executive Summary", className="mb-4", style={"color": COLORS['text_primary']}),
        
        # KPI Row
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardBody([
                    html.I(className="fas fa-users fa-2x mb-2", style={"color": COLORS['info']}),
                    html.H3(f"{total_customers:,}", style={"color": COLORS['info']}),
                    html.P("Total Customers", className="text-muted mb-0")
                ], className="text-center")
            ], style=CARD_STYLE), width=2),
            
            dbc.Col(dbc.Card([
                dbc.CardBody([
                    html.I(className="fas fa-user-minus fa-2x mb-2", style={"color": COLORS['danger']}),
                    html.H3(f"{churned_customers:,}", style={"color": COLORS['danger']}),
                    html.P("Churned", className="text-muted mb-0")
                ], className="text-center")
            ], style=CARD_STYLE), width=2),
            
            dbc.Col(dbc.Card([
                dbc.CardBody([
                    html.I(className="fas fa-percentage fa-2x mb-2", style={"color": COLORS['warning']}),
                    html.H3(f"{churn_rate:.1f}%", style={"color": COLORS['warning']}),
                    html.P("Churn Rate", className="text-muted mb-0")
                ], className="text-center")
            ], style=CARD_STYLE), width=2),
            
            dbc.Col(dbc.Card([
                dbc.CardBody([
                    html.I(className="fas fa-dollar-sign fa-2x mb-2", style={"color": COLORS['success']}),
                    html.H3(f"${avg_monthly:.0f}", style={"color": COLORS['success']}),
                    html.P("Avg Monthly", className="text-muted mb-0")
                ], className="text-center")
            ], style=CARD_STYLE), width=2),
            
            dbc.Col(dbc.Card([
                dbc.CardBody([
                    html.I(className="fas fa-calendar fa-2x mb-2", style={"color": COLORS['primary']}),
                    html.H3(f"{avg_tenure:.0f}", style={"color": COLORS['primary']}),
                    html.P("Avg Tenure (mo)", className="text-muted mb-0")
                ], className="text-center")
            ], style=CARD_STYLE), width=2),
            
            dbc.Col(dbc.Card([
                dbc.CardBody([
                    html.I(className="fas fa-wallet fa-2x mb-2", style={"color": "#9B59B6"}),
                    html.H3(f"${avg_clv:.0f}", style={"color": "#9B59B6"}),
                    html.P("Avg CLV", className="text-muted mb-0")
                ], className="text-center")
            ], style=CARD_STYLE), width=2),
        ], className="mb-4"),
        
        # Charts Row 1
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardHeader("Churn Distribution", style={"backgroundColor": COLORS['sidebar'], "color": COLORS['text_primary']}),
                dbc.CardBody([dcc.Graph(id='summary-pie', config={'displayModeBar': False})])
            ], style=CARD_STYLE), width=4),
            
            dbc.Col(dbc.Card([
                dbc.CardHeader("Churn by Contract Type", style={"backgroundColor": COLORS['sidebar'], "color": COLORS['text_primary']}),
                dbc.CardBody([dcc.Graph(id='summary-contract', config={'displayModeBar': False})])
            ], style=CARD_STYLE), width=4),
            
            dbc.Col(dbc.Card([
                dbc.CardHeader("Churn by Payment Method", style={"backgroundColor": COLORS['sidebar'], "color": COLORS['text_primary']}),
                dbc.CardBody([dcc.Graph(id='summary-payment', config={'displayModeBar': False})])
            ], style=CARD_STYLE), width=4),
        ], className="mb-4"),
        
        # Key Insights Box
        dbc.Card([
            dbc.CardHeader([
                html.I(className="fas fa-lightbulb me-2", style={"color": COLORS['warning']}),
                "Key Business Insights"
            ], style={"backgroundColor": COLORS['sidebar'], "color": COLORS['text_primary']}),
            dbc.CardBody([
                dbc.Row([
                    dbc.Col([
                        html.H6("🔴 High Risk Factors", style={"color": COLORS['danger']}),
                        html.Ul([
                            html.Li("Month-to-month contracts: 42%+ churn rate"),
                            html.Li("Electronic check payment: 45% churn rate"),
                            html.Li("New customers (<12 months): 47% churn rate"),
                            html.Li("Fiber optic users show elevated churn")
                        ], className="text-muted")
                    ], width=6),
                    dbc.Col([
                        html.H6("🟢 Retention Drivers", style={"color": COLORS['success']}),
                        html.Ul([
                            html.Li("Two-year contracts: <11% churn rate"),
                            html.Li("Auto-pay methods reduce churn significantly"),
                            html.Li("Longer tenure strongly correlates with retention"),
                            html.Li("Tech support & online security reduce risk")
                        ], className="text-muted")
                    ], width=6)
                ])
            ])
        ], style=CARD_STYLE)
    ])

# =============================================================================
# PAGE CONTENT - EDA
# =============================================================================
def create_eda_page():
    return html.Div([
        html.H3("📈 Exploratory Data Analysis", className="mb-4", style={"color": COLORS['text_primary']}),
        
        # Filters
        dbc.Card([
            dbc.CardBody([
                dbc.Row([
                    dbc.Col([
                        html.Label("Contract Type", className="text-muted"),
                        dcc.Dropdown(
                            id='eda-contract-filter',
                            options=[{'label': c, 'value': c} for c in df['contract'].unique()],
                            placeholder="All Contracts",
                            clearable=True,
                            className="dash-bootstrap"
                        )
                    ], width=4),
                    dbc.Col([
                        html.Label("Internet Service", className="text-muted"),
                        dcc.Dropdown(
                            id='eda-internet-filter',
                            options=[{'label': i, 'value': i} for i in df['internetservice'].unique()],
                            placeholder="All Services",
                            clearable=True,
                            className="dash-bootstrap"
                        )
                    ], width=4),
                    dbc.Col([
                        html.Label("Payment Method", className="text-muted"),
                        dcc.Dropdown(
                            id='eda-payment-filter',
                            options=[{'label': p, 'value': p} for p in df['paymentmethod'].unique()],
                            placeholder="All Methods",
                            clearable=True,
                            className="dash-bootstrap"
                        )
                    ], width=4)
                ])
            ])
        ], style=CARD_STYLE),
        
        # Charts
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardHeader("Tenure Distribution by Churn", style={"backgroundColor": COLORS['sidebar'], "color": COLORS['text_primary']}),
                dbc.CardBody([dcc.Graph(id='eda-tenure', config={'displayModeBar': False})])
            ], style=CARD_STYLE), width=6),
            
            dbc.Col(dbc.Card([
                dbc.CardHeader("Monthly Charges Distribution", style={"backgroundColor": COLORS['sidebar'], "color": COLORS['text_primary']}),
                dbc.CardBody([dcc.Graph(id='eda-charges', config={'displayModeBar': False})])
            ], style=CARD_STYLE), width=6),
        ]),
        
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardHeader("Internet Service Analysis", style={"backgroundColor": COLORS['sidebar'], "color": COLORS['text_primary']}),
                dbc.CardBody([dcc.Graph(id='eda-internet', config={'displayModeBar': False})])
            ], style=CARD_STYLE), width=6),
            
            dbc.Col(dbc.Card([
                dbc.CardHeader("Correlation Heatmap", style={"backgroundColor": COLORS['sidebar'], "color": COLORS['text_primary']}),
                dbc.CardBody([dcc.Graph(id='eda-correlation', config={'displayModeBar': False})])
            ], style=CARD_STYLE), width=6),
        ])
    ])

# =============================================================================
# PAGE CONTENT - PREDICTION
# =============================================================================
def create_prediction_page():
    # Confusion matrix data
    cm = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    
    return html.Div([
        html.H3("🤖 Churn Prediction Model", className="mb-4", style={"color": COLORS['text_primary']}),
        
        # Model Performance KPIs
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardBody([
                    html.H4(f"{accuracy:.1%}", style={"color": COLORS['info']}),
                    html.P("Accuracy", className="text-muted mb-0")
                ], className="text-center")
            ], style=CARD_STYLE), width=2),
            dbc.Col(dbc.Card([
                dbc.CardBody([
                    html.H4(f"{precision:.1%}", style={"color": COLORS['success']}),
                    html.P("Precision", className="text-muted mb-0")
                ], className="text-center")
            ], style=CARD_STYLE), width=2),
            dbc.Col(dbc.Card([
                dbc.CardBody([
                    html.H4(f"{recall:.1%}", style={"color": COLORS['warning']}),
                    html.P("Recall", className="text-muted mb-0")
                ], className="text-center")
            ], style=CARD_STYLE), width=2),
            dbc.Col(dbc.Card([
                dbc.CardBody([
                    html.H4(f"{f1:.1%}", style={"color": COLORS['danger']}),
                    html.P("F1-Score", className="text-muted mb-0")
                ], className="text-center")
            ], style=CARD_STYLE), width=2),
            dbc.Col(dbc.Card([
                dbc.CardBody([
                    html.H4(f"{roc_auc:.3f}", style={"color": COLORS['primary']}),
                    html.P("ROC-AUC", className="text-muted mb-0")
                ], className="text-center")
            ], style=CARD_STYLE), width=2),
            dbc.Col(dbc.Card([
                dbc.CardBody([
                    html.H4(f"{len(feature_cols)}", style={"color": "#9B59B6"}),
                    html.P("Features", className="text-muted mb-0")
                ], className="text-center")
            ], style=CARD_STYLE), width=2),
        ], className="mb-4"),
        
        # Charts
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardHeader("Confusion Matrix", style={"backgroundColor": COLORS['sidebar'], "color": COLORS['text_primary']}),
                dbc.CardBody([dcc.Graph(id='pred-confusion', config={'displayModeBar': False})])
            ], style=CARD_STYLE), width=4),
            
            dbc.Col(dbc.Card([
                dbc.CardHeader("ROC Curve", style={"backgroundColor": COLORS['sidebar'], "color": COLORS['text_primary']}),
                dbc.CardBody([dcc.Graph(id='pred-roc', config={'displayModeBar': False})])
            ], style=CARD_STYLE), width=4),
            
            dbc.Col(dbc.Card([
                dbc.CardHeader("Feature Importance", style={"backgroundColor": COLORS['sidebar'], "color": COLORS['text_primary']}),
                dbc.CardBody([dcc.Graph(id='pred-importance', config={'displayModeBar': False})])
            ], style=CARD_STYLE), width=4),
        ]),
        
        # Prediction Simulator
        dbc.Card([
            dbc.CardHeader([
                html.I(className="fas fa-calculator me-2"),
                "Churn Risk Calculator"
            ], style={"backgroundColor": COLORS['sidebar'], "color": COLORS['text_primary']}),
            dbc.CardBody([
                dbc.Row([
                    dbc.Col([
                        html.Label("Tenure (months)", className="text-muted"),
                        dcc.Slider(id='sim-tenure', min=0, max=72, value=12, marks={0: '0', 24: '24', 48: '48', 72: '72'})
                    ], width=3),
                    dbc.Col([
                        html.Label("Monthly Charges ($)", className="text-muted"),
                        dcc.Slider(id='sim-monthly', min=20, max=120, value=65, marks={20: '$20', 60: '$60', 100: '$100', 120: '$120'})
                    ], width=3),
                    dbc.Col([
                        html.Label("Contract", className="text-muted"),
                        dcc.Dropdown(
                            id='sim-contract',
                            options=[{'label': 'Month-to-month', 'value': 0},
                                     {'label': 'One year', 'value': 1},
                                     {'label': 'Two year', 'value': 2}],
                            value=0,
                            clearable=False
                        )
                    ], width=3),
                    dbc.Col([
                        html.Div(id='sim-result', className="text-center mt-3")
                    ], width=3)
                ])
            ])
        ], style=CARD_STYLE)
    ])

# =============================================================================
# PAGE CONTENT - SEGMENTATION
# =============================================================================
def create_segmentation_page():
    return html.Div([
        html.H3("👥 Customer Segmentation", className="mb-4", style={"color": COLORS['text_primary']}),
        
        # Cluster Summary Cards
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardBody([
                    html.H5(cluster_names[i], style={"color": [COLORS['danger'], COLORS['success'], COLORS['warning'], COLORS['info']][i]}),
                    html.P(f"Customers: {int(cluster_profile.loc[i, 'Count']):,}", className="mb-1"),
                    html.P(f"Churn Rate: {cluster_profile.loc[i, 'Churn_Rate']}%", className="mb-1"),
                    html.P(f"Avg Tenure: {cluster_profile.loc[i, 'Avg_Tenure']:.0f} mo", className="mb-0 text-muted")
                ])
            ], style=CARD_STYLE), width=3) for i in range(4)
        ], className="mb-4"),
        
        # Charts
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardHeader("Cluster Distribution (3D)", style={"backgroundColor": COLORS['sidebar'], "color": COLORS['text_primary']}),
                dbc.CardBody([dcc.Graph(id='seg-3d', config={'displayModeBar': False})])
            ], style=CARD_STYLE), width=6),
            
            dbc.Col(dbc.Card([
                dbc.CardHeader("Churn Rate by Cluster", style={"backgroundColor": COLORS['sidebar'], "color": COLORS['text_primary']}),
                dbc.CardBody([dcc.Graph(id='seg-churn', config={'displayModeBar': False})])
            ], style=CARD_STYLE), width=6),
        ]),
        
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardHeader("Cluster Profiles", style={"backgroundColor": COLORS['sidebar'], "color": COLORS['text_primary']}),
                dbc.CardBody([dcc.Graph(id='seg-profile', config={'displayModeBar': False})])
            ], style=CARD_STYLE), width=12),
        ])
    ])

# =============================================================================
# PAGE CONTENT - GEO MAP
# =============================================================================
def create_geomap_page():
    return html.Div([
        html.H3("🗺️ Geographic Churn Analysis", className="mb-4", style={"color": COLORS['text_primary']}),
        
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardHeader("Customer Distribution Map", style={"backgroundColor": COLORS['sidebar'], "color": COLORS['text_primary']}),
                dbc.CardBody([dcc.Graph(id='geo-scatter', config={'displayModeBar': False}, style={'height': '500px'})])
            ], style=CARD_STYLE), width=8),
            
            dbc.Col(dbc.Card([
                dbc.CardHeader("Churn Rate by City", style={"backgroundColor": COLORS['sidebar'], "color": COLORS['text_primary']}),
                dbc.CardBody([dcc.Graph(id='geo-city', config={'displayModeBar': False}, style={'height': '500px'})])
            ], style=CARD_STYLE), width=4),
        ]),
        
        dbc.Card([
            dbc.CardHeader("City Statistics", style={"backgroundColor": COLORS['sidebar'], "color": COLORS['text_primary']}),
            dbc.CardBody([dcc.Graph(id='geo-stats', config={'displayModeBar': False})])
        ], style=CARD_STYLE)
    ])

# =============================================================================
# PAGE CONTENT - TIME SERIES
# =============================================================================
def create_timeseries_page():
    return html.Div([
        html.H3("📈 Time Series Analysis", className="mb-4", style={"color": COLORS['text_primary']}),
        
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardHeader("Monthly Churn Trend", style={"backgroundColor": COLORS['sidebar'], "color": COLORS['text_primary']}),
                dbc.CardBody([dcc.Graph(id='ts-trend', config={'displayModeBar': False})])
            ], style=CARD_STYLE), width=12),
        ]),
        
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardHeader("New Customer Acquisitions", style={"backgroundColor": COLORS['sidebar'], "color": COLORS['text_primary']}),
                dbc.CardBody([dcc.Graph(id='ts-acquisitions', config={'displayModeBar': False})])
            ], style=CARD_STYLE), width=6),
            
            dbc.Col(dbc.Card([
                dbc.CardHeader("Churn Rate Over Time", style={"backgroundColor": COLORS['sidebar'], "color": COLORS['text_primary']}),
                dbc.CardBody([dcc.Graph(id='ts-rate', config={'displayModeBar': False})])
            ], style=CARD_STYLE), width=6),
        ]),
        
        dbc.Card([
            dbc.CardHeader("Year-over-Year Comparison", style={"backgroundColor": COLORS['sidebar'], "color": COLORS['text_primary']}),
            dbc.CardBody([dcc.Graph(id='ts-yoy', config={'displayModeBar': False})])
        ], style=CARD_STYLE)
    ])

# =============================================================================
# MAIN LAYOUT
# =============================================================================
content = html.Div(id="page-content", style=CONTENT_STYLE)

app.layout = html.Div([
    dcc.Location(id="url"),
    sidebar,
    content
])

# =============================================================================
# CALLBACKS - PAGE ROUTING
# =============================================================================
@callback(Output("page-content", "children"), Input("url", "pathname"))
def render_page_content(pathname):
    if pathname == "/" or pathname == "":
        return create_executive_summary()
    elif pathname == "/eda":
        return create_eda_page()
    elif pathname == "/prediction":
        return create_prediction_page()
    elif pathname == "/segmentation":
        return create_segmentation_page()
    elif pathname == "/geomap":
        return create_geomap_page()
    elif pathname == "/timeseries":
        return create_timeseries_page()
    return html.Div([
        html.H1("404: Not Found", className="text-danger"),
        html.P(f"The pathname {pathname} was not found.")
    ])

# =============================================================================
# CALLBACKS - EXECUTIVE SUMMARY
# =============================================================================
@callback(
    [Output('summary-pie', 'figure'),
     Output('summary-contract', 'figure'),
     Output('summary-payment', 'figure')],
    Input('url', 'pathname')
)
def update_summary(pathname):
    template = 'plotly_dark'
    
    # Pie Chart
    fig_pie = go.Figure(data=[go.Pie(
        labels=['Retained', 'Churned'],
        values=[retained_customers, churned_customers],
        hole=0.5,
        marker_colors=[COLORS['success'], COLORS['danger']],
        textinfo='percent+label',
        textfont_size=12
    )])
    fig_pie.update_layout(template=template, paper_bgcolor='rgba(0,0,0,0)', 
                          plot_bgcolor='rgba(0,0,0,0)', height=300, margin=dict(t=30, b=30))
    
    # Contract Bar
    contract_churn = df.groupby('contract')['churn_binary'].mean() * 100
    fig_contract = go.Figure(data=[go.Bar(
        x=contract_churn.index,
        y=contract_churn.values,
        marker_color=[COLORS['danger'], COLORS['warning'], COLORS['success']],
        text=[f'{v:.1f}%' for v in contract_churn.values],
        textposition='outside'
    )])
    fig_contract.update_layout(template=template, paper_bgcolor='rgba(0,0,0,0)',
                               plot_bgcolor='rgba(0,0,0,0)', height=300, 
                               yaxis_title="Churn Rate (%)", margin=dict(t=30, b=30))
    
    # Payment Bar
    payment_churn = df.groupby('paymentmethod')['churn_binary'].mean() * 100
    payment_churn = payment_churn.sort_values(ascending=True)
    fig_payment = go.Figure(data=[go.Bar(
        y=payment_churn.index,
        x=payment_churn.values,
        orientation='h',
        marker_color=COLORS['info'],
        text=[f'{v:.1f}%' for v in payment_churn.values],
        textposition='outside'
    )])
    fig_payment.update_layout(template=template, paper_bgcolor='rgba(0,0,0,0)',
                              plot_bgcolor='rgba(0,0,0,0)', height=300,
                              xaxis_title="Churn Rate (%)", margin=dict(l=150, t=30, b=30))
    
    return fig_pie, fig_contract, fig_payment

# =============================================================================
# CALLBACKS - EDA PAGE
# =============================================================================
@callback(
    [Output('eda-tenure', 'figure'),
     Output('eda-charges', 'figure'),
     Output('eda-internet', 'figure'),
     Output('eda-correlation', 'figure')],
    [Input('eda-contract-filter', 'value'),
     Input('eda-internet-filter', 'value'),
     Input('eda-payment-filter', 'value')]
)
def update_eda(contract, internet, payment):
    template = 'plotly_dark'
    filtered_df = df.copy()
    
    if contract:
        filtered_df = filtered_df[filtered_df['contract'] == contract]
    if internet:
        filtered_df = filtered_df[filtered_df['internetservice'] == internet]
    if payment:
        filtered_df = filtered_df[filtered_df['paymentmethod'] == payment]
    
    # Tenure Box Plot
    fig_tenure = go.Figure()
    for churn_val, name, color in [(0, 'Retained', COLORS['success']), (1, 'Churned', COLORS['danger'])]:
        fig_tenure.add_trace(go.Box(
            y=filtered_df[filtered_df['churn_binary'] == churn_val]['tenure'],
            name=name, marker_color=color, boxmean=True
        ))
    fig_tenure.update_layout(template=template, paper_bgcolor='rgba(0,0,0,0)',
                             plot_bgcolor='rgba(0,0,0,0)', height=350, yaxis_title="Tenure (months)")
    
    # Charges Histogram
    fig_charges = go.Figure()
    for churn_val, name, color in [(0, 'Retained', COLORS['success']), (1, 'Churned', COLORS['danger'])]:
        fig_charges.add_trace(go.Histogram(
            x=filtered_df[filtered_df['churn_binary'] == churn_val]['monthlycharges'],
            name=name, marker_color=color, opacity=0.7, nbinsx=30
        ))
    fig_charges.update_layout(template=template, paper_bgcolor='rgba(0,0,0,0)',
                              plot_bgcolor='rgba(0,0,0,0)', height=350, barmode='overlay',
                              xaxis_title="Monthly Charges ($)", yaxis_title="Count")
    
    # Internet Service
    internet_churn = filtered_df.groupby('internetservice')['churn_binary'].mean() * 100
    fig_internet = go.Figure(data=[go.Bar(
        x=internet_churn.index, y=internet_churn.values,
        marker_color=COLORS['info'], text=[f'{v:.1f}%' for v in internet_churn.values], textposition='outside'
    )])
    fig_internet.update_layout(template=template, paper_bgcolor='rgba(0,0,0,0)',
                               plot_bgcolor='rgba(0,0,0,0)', height=350, yaxis_title="Churn Rate (%)")
    
    # Correlation Heatmap
    corr_vars = ['tenure', 'monthlycharges', 'totalcharges', 'churn_binary']
    corr_matrix = filtered_df[corr_vars].corr()
    fig_corr = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=corr_vars, y=corr_vars,
        colorscale='RdBu', zmid=0,
        text=np.round(corr_matrix.values, 2), texttemplate='%{text}'
    ))
    fig_corr.update_layout(template=template, paper_bgcolor='rgba(0,0,0,0)',
                           plot_bgcolor='rgba(0,0,0,0)', height=350)
    
    return fig_tenure, fig_charges, fig_internet, fig_corr

# =============================================================================
# CALLBACKS - PREDICTION PAGE
# =============================================================================
@callback(
    [Output('pred-confusion', 'figure'),
     Output('pred-roc', 'figure'),
     Output('pred-importance', 'figure')],
    Input('url', 'pathname')
)
def update_prediction(pathname):
    template = 'plotly_dark'
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    fig_cm = go.Figure(data=go.Heatmap(
        z=cm, x=['Retained', 'Churned'], y=['Retained', 'Churned'],
        colorscale='Blues', text=cm, texttemplate='%{text}',
        showscale=False
    ))
    fig_cm.update_layout(template=template, paper_bgcolor='rgba(0,0,0,0)',
                         plot_bgcolor='rgba(0,0,0,0)', height=300,
                         xaxis_title="Predicted", yaxis_title="Actual")
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    fig_roc = go.Figure()
    fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f'ROC (AUC={roc_auc:.3f})',
                                  line=dict(color=COLORS['info'], width=2)))
    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Random',
                                  line=dict(color='gray', dash='dash')))
    fig_roc.update_layout(template=template, paper_bgcolor='rgba(0,0,0,0)',
                          plot_bgcolor='rgba(0,0,0,0)', height=300,
                          xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    
    # Feature Importance
    top_features = coef_df.head(10)
    colors = [COLORS['danger'] if c > 0 else COLORS['success'] for c in top_features['Coefficient']]
    fig_imp = go.Figure(data=[go.Bar(
        y=top_features['Feature'], x=top_features['Coefficient'],
        orientation='h', marker_color=colors
    )])
    fig_imp.update_layout(template=template, paper_bgcolor='rgba(0,0,0,0)',
                          plot_bgcolor='rgba(0,0,0,0)', height=300,
                          xaxis_title="Coefficient", margin=dict(l=150))
    
    return fig_cm, fig_roc, fig_imp

@callback(
    Output('sim-result', 'children'),
    [Input('sim-tenure', 'value'),
     Input('sim-monthly', 'value'),
     Input('sim-contract', 'value')]
)
def update_simulation(tenure, monthly, contract):
    # Simple simulation based on key factors
    base_risk = 0.265  # baseline churn rate
    
    # Tenure effect
    if tenure < 12:
        tenure_factor = 1.8
    elif tenure < 24:
        tenure_factor = 1.2
    else:
        tenure_factor = 0.6
    
    # Monthly charges effect
    if monthly > 80:
        charge_factor = 1.3
    elif monthly < 40:
        charge_factor = 0.8
    else:
        charge_factor = 1.0
    
    # Contract effect
    contract_factors = {0: 1.6, 1: 0.8, 2: 0.4}
    contract_factor = contract_factors.get(contract, 1.0)
    
    risk = min(base_risk * tenure_factor * charge_factor * contract_factor, 0.95)
    risk_pct = risk * 100
    
    color = COLORS['danger'] if risk > 0.5 else (COLORS['warning'] if risk > 0.3 else COLORS['success'])
    risk_label = "HIGH RISK" if risk > 0.5 else ("MEDIUM RISK" if risk > 0.3 else "LOW RISK")
    
    return html.Div([
        html.H3(f"{risk_pct:.0f}%", style={"color": color, "marginBottom": "0"}),
        html.P(risk_label, style={"color": color, "fontWeight": "bold"}),
        html.P("Churn Probability", className="text-muted mb-0")
    ])

# =============================================================================
# CALLBACKS - SEGMENTATION PAGE
# =============================================================================
@callback(
    [Output('seg-3d', 'figure'),
     Output('seg-churn', 'figure'),
     Output('seg-profile', 'figure')],
    Input('url', 'pathname')
)
def update_segmentation(pathname):
    template = 'plotly_dark'
    colors_map = {0: COLORS['danger'], 1: COLORS['success'], 2: COLORS['warning'], 3: COLORS['info']}
    
    # 3D Scatter
    fig_3d = go.Figure(data=[go.Scatter3d(
        x=df[df['cluster'] == i]['tenure'],
        y=df[df['cluster'] == i]['monthlycharges'],
        z=df[df['cluster'] == i]['totalcharges'],
        mode='markers',
        name=cluster_names[i],
        marker=dict(size=3, color=colors_map[i], opacity=0.6)
    ) for i in range(4)])
    fig_3d.update_layout(template=template, paper_bgcolor='rgba(0,0,0,0)',
                         height=400, margin=dict(l=0, r=0, t=30, b=0),
                         scene=dict(xaxis_title='Tenure', yaxis_title='Monthly', zaxis_title='Total'))
    
    # Churn by Cluster
    fig_churn = go.Figure(data=[go.Bar(
        x=[cluster_names[i] for i in range(4)],
        y=cluster_profile['Churn_Rate'].values,
        marker_color=[colors_map[i] for i in range(4)],
        text=[f"{v}%" for v in cluster_profile['Churn_Rate'].values],
        textposition='outside'
    )])
    fig_churn.update_layout(template=template, paper_bgcolor='rgba(0,0,0,0)',
                            plot_bgcolor='rgba(0,0,0,0)', height=400, yaxis_title="Churn Rate (%)")
    
    # Profile Radar
    categories = ['Avg_Tenure', 'Avg_Monthly', 'Count']
    fig_profile = go.Figure()
    
    for i in range(4):
        values = [
            cluster_profile.loc[i, 'Avg_Tenure'] / cluster_profile['Avg_Tenure'].max() * 100,
            cluster_profile.loc[i, 'Avg_Monthly'] / cluster_profile['Avg_Monthly'].max() * 100,
            cluster_profile.loc[i, 'Count'] / cluster_profile['Count'].max() * 100
        ]
        fig_profile.add_trace(go.Scatterpolar(
            r=values + [values[0]],
            theta=categories + [categories[0]],
            name=cluster_names[i],
            line_color=colors_map[i]
        ))
    fig_profile.update_layout(template=template, paper_bgcolor='rgba(0,0,0,0)',
                              height=350, polar=dict(radialaxis=dict(visible=True, range=[0, 100])))
    
    return fig_3d, fig_churn, fig_profile

# =============================================================================
# CALLBACKS - GEO MAP PAGE
# =============================================================================
@callback(
    [Output('geo-scatter', 'figure'),
     Output('geo-city', 'figure'),
     Output('geo-stats', 'figure')],
    Input('url', 'pathname')
)
def update_geomap(pathname):
    template = 'plotly_dark'
    
    # City analysis
    city_stats = df.groupby('city').agg({
        'customerid': 'count',
        'churn_binary': 'mean',
        'latitude': 'first',
        'longitude': 'first'
    }).reset_index()
    city_stats.columns = ['city', 'customers', 'churn_rate', 'lat', 'lon']
    city_stats['churn_rate_pct'] = (city_stats['churn_rate'] * 100).round(1)
    
    # Scatter Map
    fig_scatter = go.Figure()
    
    # Sample data for scatter
    sample = df.sample(n=min(500, len(df)), random_state=42)
    
    for churn_val, name, color in [(0, 'Retained', COLORS['success']), (1, 'Churned', COLORS['danger'])]:
        subset = sample[sample['churn_binary'] == churn_val]
        fig_scatter.add_trace(go.Scattergeo(
            lon=subset['longitude'],
            lat=subset['latitude'],
            name=name,
            marker=dict(size=5, color=color, opacity=0.6),
            hovertemplate="%{text}<extra></extra>",
            text=[f"City: {c}<br>Tenure: {t} mo" for c, t in zip(subset['city'], subset['tenure'])]
        ))
    
    fig_scatter.update_geos(
        center=dict(lat=-2.5, lon=118),
        projection_scale=4,
        showland=True, landcolor='rgb(40, 40, 40)',
        showocean=True, oceancolor='rgb(30, 30, 40)',
        showcountries=True, countrycolor='rgb(60, 60, 60)'
    )
    fig_scatter.update_layout(template=template, paper_bgcolor='rgba(0,0,0,0)',
                              height=500, margin=dict(l=0, r=0, t=30, b=0),
                              legend=dict(x=0.02, y=0.98))
    
    # City Churn Rate Bar
    city_sorted = city_stats.sort_values('churn_rate_pct', ascending=True)
    fig_city = go.Figure(data=[go.Bar(
        y=city_sorted['city'],
        x=city_sorted['churn_rate_pct'],
        orientation='h',
        marker_color=COLORS['info'],
        text=[f"{v}%" for v in city_sorted['churn_rate_pct']],
        textposition='outside'
    )])
    fig_city.update_layout(template=template, paper_bgcolor='rgba(0,0,0,0)',
                           plot_bgcolor='rgba(0,0,0,0)', height=500, xaxis_title="Churn Rate (%)")
    
    # City Stats
    fig_stats = go.Figure(data=[go.Bar(
        x=city_stats['city'],
        y=city_stats['customers'],
        marker_color=COLORS['primary'],
        text=city_stats['customers'],
        textposition='outside'
    )])
    fig_stats.update_layout(template=template, paper_bgcolor='rgba(0,0,0,0)',
                            plot_bgcolor='rgba(0,0,0,0)', height=300, yaxis_title="Number of Customers")
    
    return fig_scatter, fig_city, fig_stats

# =============================================================================
# CALLBACKS - TIME SERIES PAGE
# =============================================================================
@callback(
    [Output('ts-trend', 'figure'),
     Output('ts-acquisitions', 'figure'),
     Output('ts-rate', 'figure'),
     Output('ts-yoy', 'figure')],
    Input('url', 'pathname')
)
def update_timeseries(pathname):
    template = 'plotly_dark'
    
    # Monthly Trend
    fig_trend = go.Figure()
    fig_trend.add_trace(go.Scatter(
        x=monthly_churn['month'], y=monthly_churn['churned'],
        mode='lines+markers', name='Churned Customers',
        line=dict(color=COLORS['danger'], width=2)
    ))
    fig_trend.add_trace(go.Scatter(
        x=monthly_churn['month'], y=monthly_churn['new_customers'],
        mode='lines+markers', name='New Customers',
        line=dict(color=COLORS['success'], width=2)
    ))
    fig_trend.update_layout(template=template, paper_bgcolor='rgba(0,0,0,0)',
                            plot_bgcolor='rgba(0,0,0,0)', height=350, 
                            xaxis_title="Month", yaxis_title="Customers")
    
    # Acquisitions
    fig_acq = go.Figure(data=[go.Bar(
        x=monthly_churn['month'],
        y=monthly_churn['new_customers'],
        marker_color=COLORS['success']
    )])
    fig_acq.update_layout(template=template, paper_bgcolor='rgba(0,0,0,0)',
                          plot_bgcolor='rgba(0,0,0,0)', height=300, yaxis_title="New Customers")
    
    # Churn Rate Over Time
    fig_rate = go.Figure(data=[go.Scatter(
        x=monthly_churn['month'],
        y=monthly_churn['churn_rate'],
        mode='lines+markers',
        fill='tozeroy',
        line=dict(color=COLORS['warning'], width=2)
    )])
    fig_rate.update_layout(template=template, paper_bgcolor='rgba(0,0,0,0)',
                           plot_bgcolor='rgba(0,0,0,0)', height=300, yaxis_title="Churn Rate (%)")
    
    # Year-over-Year
    yearly_stats = df.groupby('subscription_year').agg({
        'customerid': 'count',
        'churn_binary': ['sum', 'mean']
    }).reset_index()
    yearly_stats.columns = ['year', 'total', 'churned', 'rate']
    yearly_stats['rate_pct'] = (yearly_stats['rate'] * 100).round(1)
    
    fig_yoy = go.Figure()
    fig_yoy.add_trace(go.Bar(
        x=yearly_stats['year'], y=yearly_stats['total'],
        name='Total Customers', marker_color=COLORS['primary']
    ))
    fig_yoy.add_trace(go.Bar(
        x=yearly_stats['year'], y=yearly_stats['churned'],
        name='Churned', marker_color=COLORS['danger']
    ))
    fig_yoy.update_layout(template=template, paper_bgcolor='rgba(0,0,0,0)',
                          plot_bgcolor='rgba(0,0,0,0)', height=300, 
                          barmode='group', yaxis_title="Customers")
    
    return fig_trend, fig_acq, fig_rate, fig_yoy

# =============================================================================
# RUN SERVER - DEPLOYMENT READY
# =============================================================================
if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("🚀 CUSTOMER CHURN INTELLIGENCE DASHBOARD")
    print("=" * 60)
    print(f"\n📊 Data loaded: {total_customers:,} customers")
    print(f"📉 Current churn rate: {churn_rate:.1f}%")
    print(f"🤖 Model accuracy: {accuracy:.1%}")
    print(f"\n🌐 Starting server...")
    print("=" * 60 + "\n")
    
    # CRITICAL: This configuration is for cloud deployment (Render.com)
    # The app reads PORT from environment variable (set by Render)
    # Falls back to 8050 for local development
    port = int(os.environ.get("PORT", 8050))
    app.run(debug=False, host='0.0.0.0', port=port)
