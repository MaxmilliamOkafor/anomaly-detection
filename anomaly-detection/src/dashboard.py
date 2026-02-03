"""
Real-Time Anomaly Detection Dashboard
Streamlit-based interactive visualization for IoT sensor monitoring
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import time
from collections import deque
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.detector import HybridAnomalyDetector, generate_sample_data

# Page config
st.set_page_config(
    page_title="Anomaly Detection Dashboard",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .anomaly-alert {
        background-color: #ff4b4b;
        padding: 15px;
        border-radius: 5px;
        margin: 10px 0;
    }
    .normal-status {
        background-color: #00cc66;
        padding: 15px;
        border-radius: 5px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'detector' not in st.session_state:
    st.session_state.detector = None
    st.session_state.is_trained = False
    st.session_state.anomaly_history = deque(maxlen=100)
    st.session_state.sensor_data_history = deque(maxlen=100)

# Sidebar
with st.sidebar:
    st.title("⚙️ Configuration")
    
    st.header("Model Settings")
    contamination = st.slider(
        "Contamination Rate",
        0.01, 0.2, 0.05,
        help="Expected proportion of anomalies"
    )
    
    encoding_dim = st.select_slider(
        "Encoding Dimension",
        options=[4, 8, 16, 32],
        value=8
    )
    
    threshold_percentile = st.slider(
        "Threshold Percentile",
        90.0, 99.0, 95.0
    )
    
    st.header("Simulation")
    n_sensors = st.number_input(
        "Number of Sensors",
        10, 1000, 100
    )
    
    anomaly_rate = st.slider(
        "Anomaly Injection Rate",
        0.0, 0.5, 0.1,
        help="Proportion of simulated anomalies"
    )
    
    auto_refresh = st.checkbox("Auto Refresh", value=True)
    if auto_refresh:
        refresh_interval = st.slider(
            "Refresh Interval (seconds)",
            1, 10, 3
        )

# Main content
st.title("🔍 Real-Time Anomaly Detection Dashboard")
st.markdown("**IoT Sensor Monitoring with Hybrid ML Detection**")

# Key metrics row
col1, col2, col3, col4 = st.columns(4)

# Train model button
if st.button("🚀 Train Detection Model", type="primary"):
    with st.spinner("Training anomaly detector..."):
        # Generate training data
        X_train, _ = generate_sample_data(1000)
        
        # Initialize and train
        st.session_state.detector = HybridAnomalyDetector(
            contamination=contamination,
            encoding_dim=encoding_dim,
            threshold_percentile=threshold_percentile
        )
        st.session_state.detector.train(X_train, epochs=30)
        st.session_state.is_trained = True
        
        st.success("✅ Model trained successfully!")

if st.session_state.is_trained:
    # Generate and analyze data
    if auto_refresh or st.button("🔄 Analyze Sensors"):
        # Generate current sensor readings
        X_current, sensor_ids = generate_sample_data(n_sensors)
        
        # Inject random anomalies
        n_anomalies = int(n_sensors * anomaly_rate)
        if n_anomalies > 0:
            anomaly_indices = np.random.choice(n_sensors, n_anomalies, replace=False)
            for idx in anomaly_indices:
                feature_idx = np.random.randint(0, 8)
                X_current[idx, feature_idx] *= np.random.uniform(2, 5)
        
        # Detect anomalies
        results = st.session_state.detector.predict(X_current, sensor_ids)
        
        # Update history
        st.session_state.anomaly_history.append(results)
        st.session_state.sensor_data_history.append(X_current)
        
        # Calculate metrics
        total_anomalies = sum(1 for r in results if r.is_anomaly)
        critical_anomalies = sum(1 for r in results if r.is_anomaly and r.severity == 'critical')
        avg_score = np.mean([r.anomaly_score for r in results])
        detection_rate = (total_anomalies / len(results)) * 100
        
        # Display metrics
        with col1:
            st.metric("Total Sensors", len(results))
        with col2:
            st.metric("Anomalies Detected", total_anomalies, 
                     delta=f"{detection_rate:.1f}%")
        with col3:
            st.metric("Critical Alerts", critical_anomalies,
                     delta="🚨" if critical_anomalies > 0 else "✅")
        with col4:
            st.metric("Avg Anomaly Score", f"{avg_score:.3f}")
        
        # Anomaly alerts
        st.header("🚨 Active Alerts")
        anomalies = [r for r in results if r.is_anomaly]
        
        if anomalies:
            # Sort by severity
            severity_order = {'critical': 0, 'high': 1, 'medium': 2, 'low': 3}
            anomalies.sort(key=lambda x: severity_order[x.severity])
            
            for anomaly in anomalies[:10]:  # Show top 10
                severity_color = {
                    'critical': '🔴',
                    'high': '🟠',
                    'medium': '🟡',
                    'low': '🟢'
                }
                
                with st.expander(
                    f"{severity_color[anomaly.severity]} {anomaly.sensor_id} - "
                    f"{anomaly.severity.upper()} (Score: {anomaly.anomaly_score:.3f})",
                    expanded=(anomaly.severity in ['critical', 'high'])
                ):
                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.write("**Timestamp:**", anomaly.timestamp.strftime("%Y-%m-%d %H:%M:%S"))
                        st.write("**Severity:**", anomaly.severity.upper())
                        st.write("**Anomaly Score:**", f"{anomaly.anomaly_score:.3f}")
                    with col_b:
                        st.write("**Top Contributors:**")
                        for feature, contrib in anomaly.feature_contributions.items():
                            st.write(f"- {feature}: {contrib:.2%}")
                    
                    st.info(f"**Recommended Action:** {anomaly.recommended_action}")
        else:
            st.success("✅ All sensors operating normally")
        
        # Visualizations
        st.header("📊 Sensor Analytics")
        
        # Create tabs for different views
        tab1, tab2, tab3, tab4 = st.tabs([
            "Anomaly Timeline", 
            "Feature Distribution", 
            "Sensor Heatmap",
            "Score Distribution"
        ])
        
        with tab1:
            # Time series of anomalies
            if len(st.session_state.anomaly_history) > 1:
                timeline_data = []
                for i, batch in enumerate(st.session_state.anomaly_history):
                    n_anomalies = sum(1 for r in batch if r.is_anomaly)
                    timeline_data.append({
                        'timestamp': datetime.now() - timedelta(seconds=(len(st.session_state.anomaly_history)-i)*3),
                        'anomalies': n_anomalies,
                        'total': len(batch)
                    })
                
                timeline_df = pd.DataFrame(timeline_data)
                
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=timeline_df['timestamp'],
                    y=timeline_df['anomalies'],
                    mode='lines+markers',
                    name='Anomalies',
                    line=dict(color='red', width=2),
                    fill='tozeroy'
                ))
                
                fig.update_layout(
                    title="Anomaly Detection Over Time",
                    xaxis_title="Time",
                    yaxis_title="Number of Anomalies",
                    height=400
                )
                
                st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            # Feature distribution comparison
            feature_names = ['temperature', 'pressure', 'vibration', 'current',
                           'voltage', 'rpm', 'humidity', 'noise_level']
            
            normal_data = X_current[[not r.is_anomaly for r in results]]
            anomaly_data = X_current[[r.is_anomaly for r in results]]
            
            if len(anomaly_data) > 0:
                fig = make_subplots(
                    rows=2, cols=4,
                    subplot_titles=feature_names
                )
                
                for i, feature in enumerate(feature_names):
                    row = i // 4 + 1
                    col = i % 4 + 1
                    
                    fig.add_trace(
                        go.Histogram(
                            x=normal_data[:, i],
                            name='Normal',
                            marker_color='green',
                            opacity=0.6,
                            showlegend=(i==0)
                        ),
                        row=row, col=col
                    )
                    
                    fig.add_trace(
                        go.Histogram(
                            x=anomaly_data[:, i],
                            name='Anomaly',
                            marker_color='red',
                            opacity=0.6,
                            showlegend=(i==0)
                        ),
                        row=row, col=col
                    )
                
                fig.update_layout(
                    height=600,
                    title_text="Feature Distributions: Normal vs Anomaly",
                    showlegend=True
                )
                
                st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            # Sensor heatmap
            scores = np.array([r.anomaly_score for r in results]).reshape(-1, 1)
            
            fig = go.Figure(data=go.Heatmap(
                z=scores.T,
                colorscale='Reds',
                text=[[f"{val:.3f}" for val in row] for row in scores.T],
                texttemplate='%{text}',
                textfont={"size": 8}
            ))
            
            fig.update_layout(
                title="Anomaly Score Heatmap",
                xaxis_title="Sensor ID",
                height=300
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with tab4:
            # Score distribution
            scores = [r.anomaly_score for r in results]
            is_anomaly = [r.is_anomaly for r in results]
            
            fig = go.Figure()
            
            # Normal sensors
            normal_scores = [s for s, a in zip(scores, is_anomaly) if not a]
            if normal_scores:
                fig.add_trace(go.Histogram(
                    x=normal_scores,
                    name='Normal',
                    marker_color='green',
                    opacity=0.6
                ))
            
            # Anomalous sensors
            anomaly_scores = [s for s, a in zip(scores, is_anomaly) if a]
            if anomaly_scores:
                fig.add_trace(go.Histogram(
                    x=anomaly_scores,
                    name='Anomaly',
                    marker_color='red',
                    opacity=0.6
                ))
            
            fig.update_layout(
                title="Anomaly Score Distribution",
                xaxis_title="Anomaly Score",
                yaxis_title="Count",
                height=400,
                barmode='overlay'
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        # Auto refresh
        if auto_refresh:
            time.sleep(refresh_interval)
            st.rerun()

else:
    st.info("👆 Click 'Train Detection Model' to get started")
    
    # Show sample data
    st.header("📋 Sample Sensor Data")
    X_sample, sample_ids = generate_sample_data(10)
    feature_names = ['temperature', 'pressure', 'vibration', 'current',
                    'voltage', 'rpm', 'humidity', 'noise_level']
    
    sample_df = pd.DataFrame(X_sample, columns=feature_names)
    sample_df.insert(0, 'sensor_id', sample_ids)
    
    st.dataframe(sample_df, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("""
**Real-Time Anomaly Detection Dashboard** | 
Built with Streamlit, PyTorch, and Scikit-learn | 
[GitHub](https://github.com/MaxmilliamOkafor/anomaly-detection)
""")
