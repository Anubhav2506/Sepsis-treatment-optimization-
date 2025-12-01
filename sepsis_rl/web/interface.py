"""
Web interface for Sepsis RL project.
Contains SepsisWebApp (Class 15).
"""

import streamlit as st
import numpy as np
import pandas as pd
from typing import Dict, Optional
from web.inference import ModelInferenceEngine
from src.feature_engineering import ActionSpaceWrapper


class SepsisWebApp:
    """
    Class 15: Streamlit web application for sepsis treatment recommendations.
    Provides interactive interface for model inference and visualization.
    """
    
    def __init__(self, config_path: str = "config.yaml", model_path: Optional[str] = None):
        """
        Initialize the web application.
        
        Args:
            config_path: Path to configuration file
            model_path: Path to trained model checkpoint
        """
        self.config_path = config_path
        self.model_path = model_path
        self.inference_engine: Optional[ModelInferenceEngine] = None
        self.action_wrapper = ActionSpaceWrapper()
        
        # Initialize session state
        if 'inference_engine' not in st.session_state:
            st.session_state.inference_engine = None
        if 'patient_history' not in st.session_state:
            st.session_state.patient_history = []
    
    def initialize_engine(self):
        """Initialize the inference engine."""
        if st.session_state.inference_engine is None:
            try:
                st.session_state.inference_engine = ModelInferenceEngine(
                    config_path=self.config_path,
                    model_path=self.model_path
                )
            except Exception as e:
                st.error(f"Error initializing inference engine: {e}")
                st.session_state.inference_engine = None
    
    def render_sidebar(self):
        """Render the sidebar with patient state input."""
        st.sidebar.header("Patient State Input")
        
        # Input fields for patient state
        hr = st.sidebar.slider("Heart Rate (bpm)", 30, 200, 90, 1)
        bp = st.sidebar.slider("Blood Pressure (mmHg)", 50, 200, 120, 1)
        o2 = st.sidebar.slider("O2 Saturation (%)", 70, 100, 95, 1)
        sofa = st.sidebar.slider("SOFA Score", 0, 20, 6, 1)
        age = st.sidebar.slider("Age (years)", 18, 100, 60, 1)
        weight = st.sidebar.slider("Weight (kg)", 40, 150, 70, 1)
        
        return {
            'hr': hr,
            'bp': bp,
            'o2': o2,
            'sofa': sofa,
            'age': age,
            'weight': weight
        }
    
    def render_main_content(self, patient_state: Dict[str, float]):
        """Render the main content area."""
        st.title("Sepsis Treatment Recommendation System")
        st.markdown("---")
        
        # Initialize engine if needed
        self.initialize_engine()
        
        if st.session_state.inference_engine is None:
            st.error("Inference engine not available. Please check model path.")
            return
        
        # Display current patient state
        st.subheader("Current Patient State")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Heart Rate", f"{patient_state['hr']} bpm")
        with col2:
            st.metric("Blood Pressure", f"{patient_state['bp']} mmHg")
        with col3:
            st.metric("O2 Saturation", f"{patient_state['o2']}%")
        with col4:
            st.metric("SOFA Score", f"{patient_state['sofa']}")
        
        # Get recommendation
        if st.button("Get Treatment Recommendation", type="primary"):
            try:
                action, q_values = st.session_state.inference_engine.predict_action(
                    patient_state, return_q_values=True
                )
                
                # Get action explanation
                action_info = st.session_state.inference_engine.get_action_explanation(action)
                
                # Display recommendation
                st.subheader("Recommended Treatment")
                st.success(f"**{action_info['action_name']}**")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.write(f"**Fluid:** {action_info['fluid_name']}")
                with col2:
                    st.write(f"**Vasopressor:** {action_info['vasopressor_name']}")
                
                # Display Q-value
                st.write(f"**Confidence (Q-value):** {q_values[action]:.4f}")
                
                # Store in history
                history_entry = {
                    'state': patient_state.copy(),
                    'action': action,
                    'action_name': action_info['action_name'],
                    'q_value': float(q_values[action])
                }
                st.session_state.patient_history.append(history_entry)
                
                # Show top actions
                st.subheader("Top 5 Treatment Options")
                top_actions = st.session_state.inference_engine.get_top_actions(patient_state, top_k=5)
                
                top_df = pd.DataFrame([
                    {
                        'Rank': i+1,
                        'Action': action['action_name'],
                        'Q-Value': f"{action['q_value']:.4f}"
                    }
                    for i, action in enumerate(top_actions)
                ])
                st.dataframe(top_df, use_container_width=True)
                
            except Exception as e:
                st.error(f"Error getting recommendation: {e}")
        
        # Display history
        if len(st.session_state.patient_history) > 0:
            st.subheader("Treatment History")
            
            history_df = pd.DataFrame([
                {
                    'HR': entry['state']['hr'],
                    'BP': entry['state']['bp'],
                    'O2': entry['state']['o2'],
                    'SOFA': entry['state']['sofa'],
                    'Action': entry['action_name'],
                    'Q-Value': f"{entry['q_value']:.4f}"
                }
                for entry in st.session_state.patient_history
            ])
            st.dataframe(history_df, use_container_width=True)
            
            if st.button("Clear History"):
                st.session_state.patient_history = []
                st.rerun()
    
    def render_info_section(self):
        """Render information section."""
        with st.expander("About This System"):
            st.markdown("""
            This system uses a Deep Reinforcement Learning (Double DQN) model trained on 
            sepsis patient data to recommend optimal treatment actions.
            
            **State Variables:**
            - **Heart Rate (HR):** Patient's heart rate in beats per minute
            - **Blood Pressure (BP):** Systolic blood pressure in mmHg
            - **O2 Saturation:** Oxygen saturation percentage
            - **SOFA Score:** Sequential Organ Failure Assessment score
            - **Age:** Patient age in years
            - **Weight:** Patient weight in kg
            
            **Actions:**
            The system recommends combinations of:
            - **Fluid Administration:** 5 levels (No fluid to Very large bolus)
            - **Vasopressor Administration:** 5 levels (No vasopressor to Very high dose)
            
            **Disclaimer:** This is a research tool and should not be used as the sole 
            basis for clinical decisions. Always consult with qualified medical professionals.
            """)
    
    def run(self):
        """Run the Streamlit application."""
        # Get patient state from sidebar
        patient_state = self.render_sidebar()
        
        # Render main content
        self.render_main_content(patient_state)
        
        # Render info section
        self.render_info_section()
