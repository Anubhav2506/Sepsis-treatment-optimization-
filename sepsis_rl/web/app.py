"""
Streamlit application entry point for Sepsis RL web interface.
"""

import streamlit as st
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from web.interface import SepsisWebApp

def main():
    """Main entry point for the Streamlit app."""
    # Configure page
    st.set_page_config(
        page_title="Sepsis Treatment RL",
        page_icon="🏥",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Create and run app
    app = SepsisWebApp(config_path="config.yaml")
    app.run()

if __name__ == "__main__":
    main()
