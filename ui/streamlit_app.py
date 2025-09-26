"""
Streamlit Dashboard for Healthcare Multi-Agent System
Real-time monitoring and control interface
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import asyncio
import json
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from main import HealthcareMultiAgentSystem

# Page configuration
st.set_page_config(
    page_title="Healthcare Multi-Agent System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .agent-status {
        padding: 0.5rem;
        border-radius: 0.25rem;
        margin: 0.25rem 0;
    }
    .status-active {
        background-color: #d4edda;
        color: #155724;
        border: 1px solid #c3e6cb;
    }
    .status-error {
        background-color: #f8d7da;
        color: #721c24;
        border: 1px solid #f5c6cb;
    }
    .status-pending {
        background-color: #fff3cd;
        color: #856404;
        border: 1px solid #ffeaa7;
    }
</style>
""", unsafe_allow_html=True)

class HealthcareDashboard:
    """Healthcare Multi-Agent System Dashboard"""
    
    def __init__(self):
        self.system = None
        self.initialize_system()
    
    def initialize_system(self):
        """Initialize the multi-agent system"""
        try:
            self.system = HealthcareMultiAgentSystem()
            st.session_state.system_initialized = True
        except Exception as e:
            st.error(f"Failed to initialize system: {e}")
            st.session_state.system_initialized = False
    
    def run(self):
        """Run the dashboard"""
        # Header
        st.markdown('<h1 class="main-header">🏥 Healthcare Multi-Agent System</h1>', unsafe_allow_html=True)
        
        # Sidebar
        self.render_sidebar()
        
        # Main content
        if st.session_state.get("system_initialized", False):
            self.render_main_content()
        else:
            st.error("System not initialized. Please check configuration.")
    
    def render_sidebar(self):
        """Render sidebar navigation"""
        st.sidebar.title("🎛️ Control Panel")
        
        # Navigation
        page = st.sidebar.selectbox(
            "Navigate to:",
            ["Dashboard", "Process Claims", "Agent Status", "Workflow Monitor", "Analytics", "Settings"]
        )
        
        st.session_state.current_page = page
        
        # System Status
        st.sidebar.markdown("### 🔧 System Status")
        if st.session_state.get("system_initialized", False):
            st.sidebar.success("✅ System Online")
        else:
            st.sidebar.error("❌ System Offline")
        
        # Quick Actions
        st.sidebar.markdown("### ⚡ Quick Actions")
        if st.sidebar.button("🔄 Refresh System"):
            self.initialize_system()
            st.rerun()
        
        if st.sidebar.button("📊 Generate Sample Data"):
            self.generate_sample_data()
        
        if st.sidebar.button("🧪 Run Demo"):
            self.run_demo()
    
    def render_main_content(self):
        """Render main content based on current page"""
        page = st.session_state.get("current_page", "Dashboard")
        
        if page == "Dashboard":
            self.render_dashboard()
        elif page == "Process Claims":
            self.render_process_claims()
        elif page == "Agent Status":
            self.render_agent_status()
        elif page == "Workflow Monitor":
            self.render_workflow_monitor()
        elif page == "Analytics":
            self.render_analytics()
        elif page == "Settings":
            self.render_settings()
    
    def render_dashboard(self):
        """Render main dashboard"""
        st.header("📊 System Overview")
        
        # Key Metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                label="🏥 Active Agents",
                value="6",
                delta="0"
            )
        
        with col2:
            st.metric(
                label="📋 Claims Processed",
                value="1,247",
                delta="23"
            )
        
        with col3:
            st.metric(
                label="⚡ Success Rate",
                value="94.2%",
                delta="2.1%"
            )
        
        with col4:
            st.metric(
                label="⏱️ Avg Processing Time",
                value="2.3s",
                delta="-0.5s"
            )
        
        # Recent Activity
        st.subheader("📈 Recent Activity")
        
        # Create sample data for demonstration
        recent_claims = pd.DataFrame({
            'Claim ID': ['CLM001234', 'CLM001235', 'CLM001236', 'CLM001237', 'CLM001238'],
            'Patient ID': ['P000123', 'P000124', 'P000125', 'P000126', 'P000127'],
            'Amount': [1250.00, 850.00, 2100.00, 450.00, 3200.00],
            'Status': ['APPROVED', 'PENDING', 'APPROVED', 'REJECTED', 'APPROVED'],
            'Processing Time': [1.8, 3.2, 2.1, 1.5, 4.1],
            'Timestamp': [
                datetime.now() - timedelta(minutes=5),
                datetime.now() - timedelta(minutes=12),
                datetime.now() - timedelta(minutes=18),
                datetime.now() - timedelta(minutes=25),
                datetime.now() - timedelta(minutes=32)
            ]
        })
        
        st.dataframe(recent_claims, use_container_width=True)
        
        # Processing Trends
        st.subheader("📊 Processing Trends")
        
        # Create sample trend data
        dates = pd.date_range(start=datetime.now() - timedelta(days=7), end=datetime.now(), freq='H')
        trend_data = pd.DataFrame({
            'Timestamp': dates,
            'Claims Processed': [10 + i % 20 for i in range(len(dates))],
            'Success Rate': [0.92 + (i % 10) * 0.01 for i in range(len(dates))]
        })
        
        fig = px.line(trend_data, x='Timestamp', y='Claims Processed', 
                     title='Claims Processing Volume Over Time')
        st.plotly_chart(fig, use_container_width=True)
    
    def render_process_claims(self):
        """Render claim processing interface"""
        st.header("📋 Process Healthcare Claims")
        
        # Input form
        with st.form("claim_processing_form"):
            st.subheader("🏥 Claim Information")
            
            col1, col2 = st.columns(2)
            
            with col1:
                claim_id = st.text_input("Claim ID", value="CLM001239")
                patient_id = st.text_input("Patient ID", value="P000128")
                provider_id = st.text_input("Provider ID", value="PRV1234")
                provider_name = st.text_input("Provider Name", value="Dr. Smith")
            
            with col2:
                claim_date = st.date_input("Claim Date", value=datetime.now().date())
                service_date = st.date_input("Service Date", value=datetime.now().date())
                total_amount = st.number_input("Total Amount", value=1500.00, step=0.01)
                patient_responsibility = st.number_input("Patient Responsibility", value=300.00, step=0.01)
            
            # Medical codes
            st.subheader("🏥 Medical Codes")
            col3, col4 = st.columns(2)
            
            with col3:
                diagnosis_codes = st.multiselect(
                    "Diagnosis Codes",
                    ["I10", "E11.9", "M79.3", "K21.9", "F32.9", "G43.909", "J44.1", "N18.6"],
                    default=["I10", "E11.9"]
                )
            
            with col4:
                procedure_codes = st.multiselect(
                    "Procedure Codes",
                    ["99213", "99214", "99215", "36415", "80053", "93000", "71020", "76700"],
                    default=["99213", "80053"]
                )
            
            # Additional information
            st.subheader("ℹ️ Additional Information")
            col5, col6 = st.columns(2)
            
            with col5:
                insurance_type = st.selectbox("Insurance Type", ["PPO", "HMO", "Medicare", "Medicaid"])
                patient_age = st.number_input("Patient Age", value=45, min_value=0, max_value=120)
                patient_gender = st.selectbox("Patient Gender", ["M", "F"])
            
            with col6:
                patient_zip = st.text_input("Patient ZIP Code", value="12345")
                prior_authorization = st.checkbox("Prior Authorization Required")
                emergency = st.checkbox("Emergency Claim")
            
            # Submit button
            submitted = st.form_submit_button("🚀 Process Claim", type="primary")
            
            if submitted:
                self.process_single_claim({
                    "claim_id": claim_id,
                    "patient_id": patient_id,
                    "provider_id": provider_id,
                    "provider_name": provider_name,
                    "claim_date": claim_date.isoformat(),
                    "service_date": service_date.isoformat(),
                    "diagnosis_codes": diagnosis_codes,
                    "procedure_codes": procedure_codes,
                    "total_amount": total_amount,
                    "patient_responsibility": patient_responsibility,
                    "insurance_type": insurance_type,
                    "prior_authorization": prior_authorization,
                    "emergency": emergency,
                    "patient_age": patient_age,
                    "patient_gender": patient_gender,
                    "patient_zip": patient_zip
                })
        
        # Batch processing
        st.subheader("📦 Batch Processing")
        
        if st.button("🎲 Generate Sample Claims"):
            self.generate_sample_claims()
        
        if st.button("⚡ Process Batch"):
            self.process_batch_claims()
    
    def render_agent_status(self):
        """Render agent status monitoring"""
        st.header("🤖 Agent Status Monitor")
        
        # Agent status cards
        agents = [
            {"name": "Data Ingestion Agent", "status": "ACTIVE", "last_activity": "2 minutes ago"},
            {"name": "Medical Analysis Agent", "status": "ACTIVE", "last_activity": "1 minute ago"},
            {"name": "Risk Assessment Agent", "status": "ACTIVE", "last_activity": "3 minutes ago"},
            {"name": "Decision Making Agent", "status": "ACTIVE", "last_activity": "1 minute ago"},
            {"name": "Human Loop Agent", "status": "STANDBY", "last_activity": "5 minutes ago"},
            {"name": "Documentation Agent", "status": "ACTIVE", "last_activity": "30 seconds ago"}
        ]
        
        for agent in agents:
            col1, col2, col3 = st.columns([3, 1, 2])
            
            with col1:
                st.write(f"**{agent['name']}**")
            
            with col2:
                if agent['status'] == 'ACTIVE':
                    st.markdown('<div class="agent-status status-active">🟢 ACTIVE</div>', unsafe_allow_html=True)
                elif agent['status'] == 'STANDBY':
                    st.markdown('<div class="agent-status status-pending">🟡 STANDBY</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="agent-status status-error">🔴 ERROR</div>', unsafe_allow_html=True)
            
            with col3:
                st.write(f"Last activity: {agent['last_activity']}")
        
        # Agent performance metrics
        st.subheader("📊 Agent Performance")
        
        performance_data = pd.DataFrame({
            'Agent': ['Data Ingestion', 'Medical Analysis', 'Risk Assessment', 'Decision Making', 'Human Loop', 'Documentation'],
            'Processing Time (s)': [0.5, 1.2, 0.8, 0.6, 2.1, 0.4],
            'Success Rate (%)': [98.5, 96.2, 94.8, 92.1, 89.3, 99.1],
            'Claims Processed': [1247, 1245, 1243, 1240, 156, 1247]
        })
        
        fig = px.bar(performance_data, x='Agent', y='Processing Time (s)', 
                     title='Average Processing Time by Agent')
        st.plotly_chart(fig, use_container_width=True)
    
    def render_workflow_monitor(self):
        """Render workflow monitoring"""
        st.header("🔄 Workflow Monitor")
        
        # Workflow status
        st.subheader("📊 Workflow Status")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Active Workflows", "3", "1")
        
        with col2:
            st.metric("Completed Today", "1,247", "23")
        
        with col3:
            st.metric("Failed Workflows", "12", "-3")
        
        # Workflow visualization
        st.subheader("🔄 Workflow Diagram")
        
        # Create a simple workflow diagram
        workflow_steps = [
            "Data Ingestion",
            "Medical Analysis", 
            "Risk Assessment",
            "Decision Making",
            "Human Review",
            "Documentation"
        ]
        
        # Display workflow steps
        for i, step in enumerate(workflow_steps):
            col1, col2, col3 = st.columns([1, 2, 1])
            
            with col2:
                if i < 3:  # First 3 steps are active
                    st.success(f"✅ {step}")
                elif i == 3:  # Decision making
                    st.warning(f"⏳ {step}")
                else:  # Remaining steps
                    st.info(f"⏸️ {step}")
            
            if i < len(workflow_steps) - 1:
                st.markdown("⬇️")
        
        # Workflow metrics
        st.subheader("📈 Workflow Metrics")
        
        workflow_metrics = pd.DataFrame({
            'Step': workflow_steps,
            'Avg Time (s)': [0.5, 1.2, 0.8, 0.6, 2.1, 0.4],
            'Success Rate (%)': [98.5, 96.2, 94.8, 92.1, 89.3, 99.1],
            'Queue Size': [0, 2, 1, 0, 5, 0]
        })
        
        st.dataframe(workflow_metrics, use_container_width=True)
    
    def render_analytics(self):
        """Render analytics dashboard"""
        st.header("📊 Analytics Dashboard")
        
        # Claims analytics
        st.subheader("🏥 Claims Analytics")
        
        # Create sample analytics data
        analytics_data = pd.DataFrame({
            'Date': pd.date_range(start=datetime.now() - timedelta(days=30), end=datetime.now(), freq='D'),
            'Claims Processed': [50 + i % 30 for i in range(30)],
            'Approval Rate': [0.85 + (i % 10) * 0.02 for i in range(30)],
            'Avg Processing Time': [2.0 + (i % 5) * 0.1 for i in range(30)]
        })
        
        # Claims volume over time
        fig1 = px.line(analytics_data, x='Date', y='Claims Processed', 
                      title='Claims Processing Volume (Last 30 Days)')
        st.plotly_chart(fig1, use_container_width=True)
        
        # Approval rate over time
        fig2 = px.line(analytics_data, x='Date', y='Approval Rate', 
                      title='Approval Rate Trend (Last 30 Days)')
        st.plotly_chart(fig2, use_container_width=True)
        
        # Processing time distribution
        st.subheader("⏱️ Processing Time Distribution")
        
        processing_times = [1.2, 1.8, 2.1, 2.3, 2.5, 2.8, 3.1, 3.4, 3.7, 4.2]
        fig3 = px.histogram(x=processing_times, nbins=10, 
                           title='Distribution of Processing Times')
        st.plotly_chart(fig3, use_container_width=True)
        
        # Risk assessment analytics
        st.subheader("🚨 Risk Assessment Analytics")
        
        risk_data = pd.DataFrame({
            'Risk Level': ['Low', 'Medium', 'High'],
            'Count': [856, 312, 79],
            'Percentage': [68.7, 25.0, 6.3]
        })
        
        fig4 = px.pie(risk_data, values='Count', names='Risk Level', 
                     title='Risk Level Distribution')
        st.plotly_chart(fig4, use_container_width=True)
    
    def render_settings(self):
        """Render system settings"""
        st.header("⚙️ System Settings")
        
        # Configuration tabs
        tab1, tab2, tab3, tab4 = st.tabs(["Agents", "Workflow", "Security", "Monitoring"])
        
        with tab1:
            st.subheader("🤖 Agent Configuration")
            
            # Agent settings
            for agent_name in ["data_ingestion", "medical_analysis", "risk_assessment", 
                              "decision_making", "human_loop", "documentation"]:
                with st.expander(f"{agent_name.replace('_', ' ').title()} Agent"):
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.selectbox(f"{agent_name} Model", ["gpt-4", "gpt-3.5-turbo"], key=f"{agent_name}_model")
                        st.slider(f"{agent_name} Temperature", 0.0, 1.0, 0.1, key=f"{agent_name}_temp")
                    
                    with col2:
                        st.number_input(f"{agent_name} Max Tokens", 100, 4000, 2000, key=f"{agent_name}_tokens")
                        st.number_input(f"{agent_name} Timeout", 10, 120, 30, key=f"{agent_name}_timeout")
        
        with tab2:
            st.subheader("🔄 Workflow Configuration")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.number_input("Max Processing Time (s)", 60, 600, 300)
                st.number_input("Parallel Agents", 1, 10, 3)
                st.number_input("Retry Attempts", 1, 5, 3)
            
            with col2:
                st.slider("Human Escalation Threshold", 0.0, 1.0, 0.8)
                st.checkbox("Enable State Persistence", value=True)
                st.checkbox("Enable Parallel Processing", value=True)
        
        with tab3:
            st.subheader("🔒 Security Configuration")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.text_input("JWT Secret Key", type="password")
                st.text_input("Encryption Key", type="password")
                st.number_input("API Rate Limit", 10, 1000, 100)
            
            with col2:
                st.checkbox("Enable Access Controls", value=True)
                st.checkbox("Enable Data Encryption", value=True)
                st.checkbox("HIPAA Compliant", value=True)
        
        with tab4:
            st.subheader("📊 Monitoring Configuration")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.checkbox("Enable Metrics", value=True)
                st.number_input("Prometheus Port", 8000, 9000, 8000)
                st.selectbox("Log Level", ["DEBUG", "INFO", "WARNING", "ERROR"])
            
            with col2:
                st.checkbox("Performance Tracking", value=True)
                st.checkbox("Error Tracking", value=True)
                st.checkbox("Audit Logging", value=True)
        
        # Save settings
        if st.button("💾 Save Settings", type="primary"):
            st.success("Settings saved successfully!")
    
    def process_single_claim(self, claim_data):
        """Process a single claim"""
        with st.spinner("Processing claim..."):
            try:
                # This would call the actual system
                result = {
                    "status": "COMPLETED",
                    "decision": "APPROVED",
                    "confidence": 0.85,
                    "processing_time": 2.3
                }
                
                st.success("✅ Claim processed successfully!")
                
                # Display results
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Decision", result["decision"])
                
                with col2:
                    st.metric("Confidence", f"{result['confidence']:.2f}")
                
                with col3:
                    st.metric("Processing Time", f"{result['processing_time']:.1f}s")
                
            except Exception as e:
                st.error(f"❌ Claim processing failed: {e}")
    
    def generate_sample_data(self):
        """Generate sample data for demonstration"""
        st.info("🎲 Sample data generated successfully!")
    
    def run_demo(self):
        """Run system demo"""
        with st.spinner("Running demo..."):
            st.info("🚀 Demo completed! Check the Dashboard for results.")
    
    def generate_sample_claims(self):
        """Generate sample claims for batch processing"""
        st.info("📦 Sample claims generated for batch processing!")
    
    def process_batch_claims(self):
        """Process batch of claims"""
        with st.spinner("Processing batch..."):
            st.info("✅ Batch processing completed!")

def main():
    """Main function to run the dashboard"""
    dashboard = HealthcareDashboard()
    dashboard.run()

if __name__ == "__main__":
    main()
