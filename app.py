"""
Student Performance Prediction System - Streamlit GUI
======================================================
A professional web application for predicting student performance
using Bayesian Belief Networks.
"""

import streamlit as st
import pandas as pd
from bbn_model import StudentPerformanceBBN
import os

# Page configuration
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional white theme
st.markdown("""
<style>
    /* Main container styling - Clean white background */
    .main {
        background-color: #ffffff;
    }
    
    .stApp {
        background-color: #f8f9fa;
    }
    
    /* Card styling */
    .prediction-card {
        background: #ffffff;
        border-radius: 12px;
        padding: 30px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
        border: 1px solid #e5e7eb;
        margin-bottom: 20px;
    }
    
    .info-card {
        background: #ffffff;
        border-radius: 10px;
        padding: 20px;
        border-left: 4px solid #3b82f6;
        box-shadow: 0 1px 4px rgba(0, 0, 0, 0.05);
        margin-bottom: 15px;
    }
    
    /* Header styling */
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f2937;
        text-align: center;
        padding: 20px 0 10px 0;
        margin-bottom: 5px;
        letter-spacing: -0.5px;
    }
    
    .sub-header {
        font-size: 1rem;
        color: #6b7280;
        text-align: center;
        margin-bottom: 30px;
        font-weight: 400;
    }
    
    /* Section headers */
    .section-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #1f2937;
        margin-bottom: 15px;
        padding-bottom: 10px;
        border-bottom: 2px solid #e5e7eb;
    }
    
    /* Probability bar styling */
    .prob-bar-pass {
        background: linear-gradient(90deg, #10b981, #059669);
        height: 45px;
        border-radius: 8px;
        transition: width 0.5s ease;
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-weight: 600;
        font-size: 1rem;
        box-shadow: 0 2px 4px rgba(16, 185, 129, 0.2);
    }
    
    .prob-bar-fail {
        background: linear-gradient(90deg, #ef4444, #dc2626);
        height: 45px;
        border-radius: 8px;
        transition: width 0.5s ease;
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-weight: 600;
        font-size: 1rem;
        box-shadow: 0 2px 4px rgba(239, 68, 68, 0.2);
    }
    
    /* Result display */
    .result-pass {
        font-size: 3rem;
        font-weight: 700;
        color: #10b981;
        text-align: center;
        margin: 20px 0;
    }
    
    .result-fail {
        font-size: 3rem;
        font-weight: 700;
        color: #ef4444;
        text-align: center;
        margin: 20px 0;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e5e7eb;
    }
    
    [data-testid="stSidebar"] > div:first-child {
        background-color: #ffffff;
    }
    
    /* Sidebar text colors */
    [data-testid="stSidebar"] h2 {
        color: #1f2937 !important;
        font-weight: 600;
    }
    
    [data-testid="stSidebar"] h3 {
        color: #374151 !important;
        font-weight: 600;
    }
    
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] .stMarkdown {
        color: #4b5563 !important;
    }
    
    /* Stats box */
    .stat-box {
        background: #f9fafb;
        border: 1px solid #e5e7eb;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        margin: 10px 0;
    }
    
    .stat-value {
        font-size: 2rem;
        font-weight: 700;
        color: #3b82f6;
    }
    
    .stat-label {
        color: #6b7280;
        font-size: 0.875rem;
        margin-top: 5px;
        font-weight: 500;
    }
    
    /* Node type badges */
    .badge-root {
        background: #3b82f6;
        color: white;
        padding: 4px 12px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
        display: inline-block;
        margin-right: 5px;
    }
    
    .badge-intermediate {
        background: #10b981;
        color: white;
        padding: 4px 12px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
        display: inline-block;
        margin-right: 5px;
    }
    
    .badge-target {
        background: #ef4444;
        color: white;
        padding: 4px 12px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
        display: inline-block;
        margin-right: 5px;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Custom divider */
    .custom-divider {
        height: 1px;
        background: #e5e7eb;
        margin: 30px 0;
    }
    
    /* Input labels */
    .input-label {
        font-weight: 600;
        color: #1f2937;
        font-size: 0.95rem;
        margin-bottom: 8px;
    }
    
    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: #f3f4f6;
        border-radius: 8px 8px 0 0;
        color: #374151;
        font-weight: 500;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #ffffff;
        color: #3b82f6;
        border-bottom: 2px solid #3b82f6;
    }
    
    /* Dataframe styling */
    .dataframe {
        border: 1px solid #e5e7eb !important;
    }
    
    /* Info box */
    .info-box {
        background: #eff6ff;
        border-left: 4px solid #3b82f6;
        padding: 15px;
        border-radius: 6px;
        color: #1e40af;
        margin: 10px 0;
    }
    
    /* Ensure all headings are visible */
    h1, h2, h3, h4, h5, h6 {
        color: #1f2937 !important;
    }
    
    /* Markdown text */
    .stMarkdown {
        color: #374151;
    }
    
    /* Probability distribution heading */
    .prediction-card h4 {
        color: #1f2937 !important;
        font-weight: 600;
        margin-bottom: 15px;
    }
    
    /* Custom metric display for example scenarios */
    .custom-metric {
        margin-top: 15px;
        padding-top: 15px;
        border-top: 1px solid #e5e7eb;
    }
    
    .custom-metric-label {
        color: #6b7280;
        font-size: 0.875rem;
        font-weight: 500;
        margin-bottom: 5px;
    }
    
    .custom-metric-value {
        color: #3b82f6;
        font-size: 1.75rem;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """Load and cache the BBN model."""
    return StudentPerformanceBBN()


def create_probability_bar(prob: float, is_pass: bool) -> str:
    """Create an HTML probability bar."""
    width = int(prob * 100)
    bar_class = "prob-bar-pass" if is_pass else "prob-bar-fail"
    label = "PASS" if is_pass else "FAIL"
    return f"""
    <div style="background: #f3f4f6; border-radius: 8px; overflow: hidden; margin: 8px 0;">
        <div class="{bar_class}" style="width: {width}%;">
            {label}: {prob*100:.1f}%
        </div>
    </div>
    """


def main():
    # Load the BBN model
    bbn = load_model()
    
    # Header
    st.markdown('<h1 class="main-header">Student Performance Predictor</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Powered by Bayesian Belief Networks for Academic Performance Analysis</p>', unsafe_allow_html=True)
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    
    # Sidebar - Input Controls
    with st.sidebar:
        st.markdown("## Input Evidence")
        st.markdown("Configure the known variables for prediction. Select 'Not Observed' to exclude a variable.")
        st.markdown("---")
        
        # Study Hours
        st.markdown('<p class="input-label">Study Hours</p>', unsafe_allow_html=True)
        study_hours = st.selectbox(
            "Weekly study time",
            options=["Not Observed", "Low", "Medium", "High"],
            help="Low: 0-5 hrs, Medium: 5-15 hrs, High: 15+ hrs per week",
            label_visibility="collapsed"
        )
        
        # Attendance
        st.markdown('<p class="input-label">Attendance</p>', unsafe_allow_html=True)
        attendance = st.selectbox(
            "Class attendance rate",
            options=["Not Observed", "Low", "Medium", "High"],
            help="Low: <60%, Medium: 60-85%, High: >85%",
            label_visibility="collapsed"
        )
        
        # Sleep Quality
        st.markdown('<p class="input-label">Sleep Quality</p>', unsafe_allow_html=True)
        sleep_quality = st.selectbox(
            "Average sleep quality",
            options=["Not Observed", "Poor", "Good"],
            help="Quality of sleep affects concentration",
            label_visibility="collapsed"
        )
        
        st.markdown("---")
        st.markdown("### Advanced Options")
        
        # Allow setting intermediate variables too
        show_advanced = st.checkbox("Show intermediate variables", value=False)
        
        concentration = "Not Observed"
        class_participation = "Not Observed"
        assignment_score = "Not Observed"
        
        if show_advanced:
            st.markdown('<p class="input-label">Concentration Level</p>', unsafe_allow_html=True)
            concentration = st.selectbox(
                "Concentration Level",
                options=["Not Observed", "Poor", "Good"],
                label_visibility="collapsed"
            )
            st.markdown('<p class="input-label">Class Participation</p>', unsafe_allow_html=True)
            class_participation = st.selectbox(
                "Class Participation",
                options=["Not Observed", "Low", "High"],
                label_visibility="collapsed"
            )
            st.markdown('<p class="input-label">Assignment Score</p>', unsafe_allow_html=True)
            assignment_score = st.selectbox(
                "Assignment Score",
                options=["Not Observed", "Low", "High"],
                label_visibility="collapsed"
            )
        
        st.markdown("---")
        st.markdown("### Network Legend")
        st.markdown('<span class="badge-root">Root</span> Evidence inputs', unsafe_allow_html=True)
        st.markdown('<span class="badge-intermediate">Intermediate</span> Derived factors', unsafe_allow_html=True)
        st.markdown('<span class="badge-target">Target</span> Prediction output', unsafe_allow_html=True)
    
    # Build evidence dictionary
    evidence = {}
    if study_hours != "Not Observed":
        evidence['StudyHours'] = study_hours
    if attendance != "Not Observed":
        evidence['Attendance'] = attendance
    if sleep_quality != "Not Observed":
        evidence['SleepQuality'] = sleep_quality
    if concentration != "Not Observed":
        evidence['Concentration'] = concentration
    if class_participation != "Not Observed":
        evidence['ClassParticipation'] = class_participation
    if assignment_score != "Not Observed":
        evidence['AssignmentScore'] = assignment_score
    
    # Main content area - Two columns
    col1, col2 = st.columns([1.2, 1])
    
    with col1:
        st.markdown('<h2 class="section-header">Prediction Result</h2>', unsafe_allow_html=True)
        
        # Make prediction
        result = bbn.predict(evidence)
        pass_prob = result['Pass']
        fail_prob = result['Fail']
        
        # Determine prediction
        prediction = "PASS" if pass_prob > fail_prob else "FAIL"
        confidence = max(pass_prob, fail_prob)
        
        # Display result card
        st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
        
        # Big result display
        if prediction == "PASS":
            st.markdown(f'<p class="result-pass">{prediction}</p>', unsafe_allow_html=True)
        else:
            st.markdown(f'<p class="result-fail">{prediction}</p>', unsafe_allow_html=True)
        
        # Probability bars
        st.markdown("#### Probability Distribution")
        st.markdown(create_probability_bar(pass_prob, True), unsafe_allow_html=True)
        st.markdown(create_probability_bar(fail_prob, False), unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Stats boxes
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.markdown(f"""
            <div class="stat-box">
                <div class="stat-value">{pass_prob*100:.1f}%</div>
                <div class="stat-label">Pass Probability</div>
            </div>
            """, unsafe_allow_html=True)
        with col_b:
            st.markdown(f"""
            <div class="stat-box">
                <div class="stat-value">{confidence*100:.1f}%</div>
                <div class="stat-label">Confidence</div>
            </div>
            """, unsafe_allow_html=True)
        with col_c:
            st.markdown(f"""
            <div class="stat-box">
                <div class="stat-value">{len(evidence)}</div>
                <div class="stat-label">Evidence Variables</div>
            </div>
            """, unsafe_allow_html=True)
        
        # Evidence summary
        if evidence:
            st.markdown("#### Current Evidence")
            evidence_df = pd.DataFrame([
                {"Variable": k, "Value": v} for k, v in evidence.items()
            ])
            st.dataframe(evidence_df, use_container_width=True, hide_index=True)
        else:
            st.markdown('<div class="info-box">No evidence set - showing prior probability (base rate)</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<h2 class="section-header">Network Visualization</h2>', unsafe_allow_html=True)
        
        # Create tabs for different visualizations
        tab1, tab2, tab3 = st.tabs(["Interactive Graph", "All Probabilities", "CPT Tables"])
        
        with tab1:
            # Generate and display interactive network
            html_path = os.path.join(os.path.dirname(__file__), "temp_network.html")
            bbn.create_interactive_network(html_path)
            
            with open(html_path, 'r', encoding='utf-8') as f:
                html_content = f.read()
            
            st.components.v1.html(html_content, height=520, scrolling=True)
            
            st.caption("Blue: Root Nodes (Evidence) | Green: Intermediate Nodes | Red: Target Node (Prediction)")
        
        with tab2:
            st.markdown("#### Inferred Probabilities for All Variables")
            
            # Get predictions for all variables
            all_probs = bbn.predict_all_variables(evidence)
            
            for var, probs in all_probs.items():
                st.markdown(f"**{var}**")
                prob_data = pd.DataFrame([
                    {"State": state, "Probability": f"{prob*100:.1f}%", "Value": prob}
                    for state, prob in probs.items()
                ])
                
                # Create a simple bar chart
                for _, row in prob_data.iterrows():
                    col_label, col_bar = st.columns([1, 3])
                    with col_label:
                        st.write(row['State'])
                    with col_bar:
                        st.progress(row['Value'])
                
                st.markdown("---")
        
        with tab3:
            st.markdown("#### Conditional Probability Tables")
            
            cpd_select = st.selectbox(
                "Select variable to view CPT",
                options=['StudyHours', 'Attendance', 'SleepQuality', 
                        'Concentration', 'ClassParticipation', 
                        'AssignmentScore', 'FinalResult']
            )
            
            cpd_text = bbn.get_cpd_table(cpd_select)
            st.code(cpd_text, language=None)
    
    # Bottom section - Example Queries
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    st.markdown('<h2 class="section-header">Example Scenarios</h2>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        st.markdown("#### Ideal Student")
        st.markdown("High study hours, high attendance, good sleep")
        ideal_result = bbn.predict({
            'StudyHours': 'High',
            'Attendance': 'High',
            'SleepQuality': 'Good'
        })
        st.markdown(f'''
        <div class="custom-metric">
            <div class="custom-metric-label">Pass Probability</div>
            <div class="custom-metric-value">{ideal_result['Pass']*100:.1f}%</div>
        </div>
        ''', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        st.markdown("#### Struggling Student")
        st.markdown("Low study hours, low attendance, poor sleep")
        struggling_result = bbn.predict({
            'StudyHours': 'Low',
            'Attendance': 'Low',
            'SleepQuality': 'Poor'
        })
        st.markdown(f'''
        <div class="custom-metric">
            <div class="custom-metric-label">Pass Probability</div>
            <div class="custom-metric-value">{struggling_result['Pass']*100:.1f}%</div>
        </div>
        ''', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        st.markdown("#### Average Student")
        st.markdown("Medium study hours, medium attendance")
        average_result = bbn.predict({
            'StudyHours': 'Medium',
            'Attendance': 'Medium'
        })
        st.markdown(f'''
        <div class="custom-metric">
            <div class="custom-metric-label">Pass Probability</div>
            <div class="custom-metric-value">{average_result['Pass']*100:.1f}%</div>
        </div>
        ''', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Footer
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="text-align: center; color: #6b7280; padding: 20px;">
        <p style="font-weight: 600; color: #374151;">Student Performance BBN System</p>
        <p style="font-size: 0.875rem;">Powered by pgmpy and Streamlit | Bayesian Belief Networks for Academic Performance Analysis</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
