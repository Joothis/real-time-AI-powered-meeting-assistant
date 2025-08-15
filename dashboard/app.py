#!/usr/bin/env python3
"""
Real-Time Meeting Assistant Dashboard
Built with Streamlit for live meeting visualization
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import json
import time
import threading
import os
from typing import Dict, List
import asyncio
import websockets

from meeting_assistant_core import MeetingAssistant, MeetingDatabase

# Page configuration
st.set_page_config(
    page_title="AI Meeting Assistant",
    page_icon="🎤",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern UI
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1e3a8a;
        text-align: center;
        margin-bottom: 2rem;
        background: linear-gradient(90deg, #1e3a8a, #3b82f6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
    
    .transcript-box {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 1rem;
        height: 300px;
        overflow-y: auto;
        font-family: 'Courier New', monospace;
    }
    
    .action-item {
        background: #fef3c7;
        border-left: 4px solid #f59e0b;
        padding: 0.5rem;
        margin: 0.5rem 0;
        border-radius: 4px;
    }
    
    .decision-item {
        background: #dcfce7;
        border-left: 4px solid #22c55e;
        padding: 0.5rem;
        margin: 0.5rem 0;
        border-radius: 4px;
    }
    
    .key-point {
        background: #dbeafe;
        border-left: 4px solid #3b82f6;
        padding: 0.5rem;
        margin: 0.5rem 0;
        border-radius: 4px;
    }
    
    .status-indicator {
        width: 12px;
        height: 12px;
        border-radius: 50%;
        display: inline-block;
        margin-right: 8px;
    }
    
    .status-active { background-color: #22c55e; }
    .status-inactive { background-color: #ef4444; }
    .status-processing { background-color: #f59e0b; }
</style>
""", unsafe_allow_html=True)

class DashboardState:
    """Manages dashboard state and data"""
    
    def __init__(self):
        self.meeting_assistant = None
        self.is_meeting_active = False
        self.last_update = datetime.now()
        self.transcript_buffer = []
        self.summary_history = []
        
    def initialize_assistant(self, api_key: str):
        """Initialize the meeting assistant"""
        if not self.meeting_assistant:
            self.meeting_assistant = MeetingAssistant(api_key)
            
    def start_meeting(self, title: str):
        """Start a new meeting"""
        if self.meeting_assistant and not self.is_meeting_active:
            self.meeting_assistant.start_meeting(title)
            self.is_meeting_active = True
            st.success(f"Meeting '{title}' started!")
            
    def stop_meeting(self):
        """Stop the current meeting"""
        if self.meeting_assistant and self.is_meeting_active:
            self.meeting_assistant.stop_meeting()
            self.is_meeting_active = False
            st.success("Meeting stopped!")
            
    def get_meeting_status(self):
        """Get current meeting status"""
        if self.meeting_assistant:
            return self.meeting_assistant.get_live_status()
        return None
        
    def export_meeting(self):
        """Export the current meeting"""
        if self.meeting_assistant:
            filename = self.meeting_assistant.export_meeting("pdf")
            if filename:
                return filename
        return None

# Initialize session state
if 'dashboard_state' not in st.session_state:
    st.session_state.dashboard_state = DashboardState()

def render_header():
    """Render the main header"""
    st.markdown('<h1 class="main-header">🎤 AI-Powered Meeting Assistant</h1>', unsafe_allow_html=True)
    st.markdown("---")

def render_control_panel():
    """Render the meeting control panel"""
    st.sidebar.markdown("## 🎛️ Meeting Controls")
    
    # API Key input
    api_key = st.sidebar.text_input("OpenAI API Key", type="password", value=os.getenv("OPENAI_API_KEY", ""))
    
    if api_key:
        st.session_state.dashboard_state.initialize_assistant(api_key)
        
        # Meeting title
        meeting_title = st.sidebar.text_input("Meeting Title", value="Team Meeting")
        
        # Start/Stop buttons
        col1, col2 = st.sidebar.columns(2)
        
        with col1:
            if st.button("🚀 Start Meeting", type="primary", disabled=st.session_state.dashboard_state.is_meeting_active):
                st.session_state.dashboard_state.start_meeting(meeting_title)
                st.rerun()
        
        with col2:
            if st.button("⏹️ Stop Meeting", disabled=not st.session_state.dashboard_state.is_meeting_active):
                st.session_state.dashboard_state.stop_meeting()
                st.rerun()
        
        # Export button
        if st.sidebar.button("📄 Export Meeting", disabled=not st.session_state.dashboard_state.is_meeting_active):
            filename = st.session_state.dashboard_state.export_meeting()
            if filename:
                st.sidebar.success(f"Exported: {filename}")
            else:
                st.sidebar.error("Export failed")
    
    else:
        st.sidebar.warning("Please enter your OpenAI API Key to continue")
    
    # Meeting settings
    st.sidebar.markdown("## ⚙️ Settings")
    summarization_interval = st.sidebar.slider("Summary Interval (minutes)", 1, 10, 2)
    confidence_threshold = st.sidebar.slider("Transcription Confidence", 0.1, 1.0, 0.8)
    
    return api_key

def render_meeting_status():
    """Render the meeting status section"""
    status = st.session_state.dashboard_state.get_meeting_status()
    
    if status:
        # Status indicators
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            status_class = "status-active" if status["is_running"] else "status-inactive"
            status_text = "🟢 Active" if status["is_running"] else "🔴 Inactive"
            st.markdown(f"**Meeting Status**: {status_text}")
        
        with col2:
            meeting_id = status.get("meeting_id", "N/A")
            st.markdown(f"**Meeting ID**: {meeting_id}")
        
        with col3:
            transcript_count = status.get("transcript_segments", 0)
            st.markdown(f"**Transcript Segments**: {transcript_count}")
        
        with col4:
            duration = "00:00:00"  # TODO: Calculate actual duration
            st.markdown(f"**Duration**: {duration}")
    
    else:
        st.info("No active meeting. Start a meeting to see status.")

def render_live_transcript():
    """Render the live transcript section"""
    st.markdown("## 📝 Live Transcript")
    
    status = st.session_state.dashboard_state.get_meeting_status()
    
    if status and status.get("live_transcript"):
        transcript_html = ""
        
        for segment in status["live_transcript"]:
            timestamp = datetime.fromisoformat(segment["timestamp"]).strftime("%H:%M:%S")
            speaker = segment.get("speaker_id", "Speaker")
            text = segment["text"]
            confidence = segment["confidence"]
            
            # Color code based on confidence
            confidence_color = "#22c55e" if confidence > 0.8 else "#f59e0b" if confidence > 0.6 else "#ef4444"
            
            transcript_html += f"""
            <div style="margin-bottom: 8px; padding: 8px; background: white; border-radius: 4px; border-left: 3px solid {confidence_color};">
                <strong>[{timestamp}] {speaker}:</strong> {text}
                <small style="float: right; color: #6b7280;">({confidence:.2f})</small>
            </div>
            """
        
        st.markdown(f'<div class="transcript-box">{transcript_html}</div>', unsafe_allow_html=True)
    
    else:
        st.markdown('<div class="transcript-box">No transcript available. Start a meeting to see live transcription.</div>', unsafe_allow_html=True)

def render_summary_section():
    """Render the meeting summary section"""
    st.markdown("## 📊 Meeting Summary")
    
    status = st.session_state.dashboard_state.get_meeting_status()
    
    if status and status.get("current_summary"):
        summary = status["current_summary"]
        
        # Main summary
        st.markdown("### Quick Summary")
        st.info(summary["short_summary"])
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Key points
            st.markdown("### 🎯 Key Points")
            if summary.get("key_points"):
                for point in summary["key_points"]:
                    st.markdown(f'<div class="key-point">• {point}</div>', unsafe_allow_html=True)
            else:
                st.write("No key points identified yet.")
        
        with col2:
            # Decisions
            st.markdown("### ✅ Decisions Made")
            if summary.get("decisions"):
                for decision in summary["decisions"]:
                    st.markdown(f'<div class="decision-item">• {decision}</div>', unsafe_allow_html=True)
            else:
                st.write("No decisions recorded yet.")
        
        # Action items
        st.markdown("### 📋 Action Items")
        if summary.get("action_items"):
            for item in summary["action_items"]:
                assignee = item.get("assignee", "Unassigned")
                deadline = item.get("deadline", "No deadline")
                priority = item.get("priority", "medium")
                
                priority_color = {"high": "#ef4444", "medium": "#f59e0b", "low": "#22c55e"}.get(priority, "#f59e0b")
                
                st.markdown(f"""
                <div class="action-item">
                    <div style="display: flex; justify-content: between;">
                        <div>
                            <strong>📌 {item['text']}</strong><br>
                            <small>👤 {assignee} | 📅 {deadline} | 
                            <span style="color: {priority_color};">🔥 {priority.upper()}</span></small>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.write("No action items identified yet.")
    
    else:
        st.info("Meeting summary will appear here once the meeting starts and sufficient content is captured.")

def render_analytics():
    """Render meeting analytics and insights"""
    st.markdown("## 📈 Meeting Analytics")
    
    status = st.session_state.dashboard_state.get_meeting_status()
    
    if status and status.get("live_transcript"):
        # Create sample analytics
        col1, col2 = st.columns(2)
        
        with col1:
            # Speaking time distribution (placeholder)
            speaker_data = {"Speaker A": 60, "Speaker B": 40}
            fig_speakers = px.pie(
                values=list(speaker_data.values()),
                names=list(speaker_data.keys()),
                title="Speaking Time Distribution"
            )
            fig_speakers.update_layout(height=300)
            st.plotly_chart(fig_speakers, use_container_width=True)
        
        with col2:
            # Transcript activity over time
            transcript_segments = status["live_transcript"]
            if transcript_segments:
                timestamps = [datetime.fromisoformat(seg["timestamp"]) for seg in transcript_segments]
                
                # Count segments per minute
                segment_counts = {}
                for ts in timestamps:
                    minute_key = ts.replace(second=0, microsecond=0)
                    segment_counts[minute_key] = segment_counts.get(minute_key, 0) + 1
                
                if segment_counts:
                    df_activity = pd.DataFrame([
                        {"time": time, "segments": count} 
                        for time, count in segment_counts.items()
                    ])
                    
                    fig_activity = px.line(
                        df_activity, 
                        x="time", 
                        y="segments",
                        title="Conversation Activity",
                        labels={"segments": "Segments per Minute", "time": "Time"}
                    )
                    fig_activity.update_layout(height=300)
                    st.plotly_chart(fig_activity, use_container_width=True)
        
        # Word cloud or key topics (placeholder)
        st.markdown("### 🏷️ Key Topics")
        if transcript_segments:
            # Simple word frequency analysis
            all_text = " ".join([seg["text"] for seg in transcript_segments])
            words = all_text.lower().split()
            common_words = ["the", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by"]
            filtered_words = [word for word in words if len(word) > 3 and word not in common_words]
            
            if filtered_words:
                word_freq = {}
                for word in filtered_words:
                    word_freq[word] = word_freq.get(word, 0) + 1
                
                # Show top 10 words
                top_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:10]
                
                for word, freq in top_words:
                    st.write(f"• **{word}**: mentioned {freq} times")
    
    else:
        st.info("Analytics will be generated once the meeting starts.")

def render_historical_meetings():
    """Render historical meetings section"""
    st.markdown("## 📚 Meeting History")
    
    db = MeetingDatabase()
    
    try:
        import sqlite3
        conn = sqlite3.connect(db.db_path)
        
        # Get recent meetings
        query = """
        SELECT id, title, start_time, end_time, participants, 
               LENGTH(summary) as summary_length
        FROM meetings 
        ORDER BY start_time DESC 
        LIMIT 10
        """
        
        df_meetings = pd.read_sql_query(query, conn)
        conn.close()
        
        if not df_meetings.empty:
            # Format the dataframe
            df_meetings['start_time'] = pd.to_datetime(df_meetings['start_time']).dt.strftime('%Y-%m-%d %H:%M')
            df_meetings['end_time'] = pd.to_datetime(df_meetings['end_time']).dt.strftime('%Y-%m-%d %H:%M')
            df_meetings['duration'] = "N/A"  # Could calculate if needed
            
            st.dataframe(
                df_meetings[['id', 'title', 'start_time', 'end_time', 'participants']],
                use_container_width=True,
                column_config={
                    'id': 'Meeting ID',
                    'title': 'Title',
                    'start_time': 'Start Time',
                    'end_time': 'End Time',
                    'participants': 'Participants'
                }
            )
            
            # Meeting selection for detailed view
            selected_meeting = st.selectbox(
                "Select meeting for details:",
                options=df_meetings['id'].tolist(),
                format_func=lambda x: f"Meeting {x}: {df_meetings[df_meetings['id']==x]['title'].iloc[0]}"
            )
            
            if st.button("📄 Export Selected Meeting"):
                filename = f"meeting_{selected_meeting}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
                if MeetingExporter.export_to_pdf(selected_meeting, db, filename):
                    st.success(f"Meeting exported to {filename}")
                else:
                    st.error("Export failed")
        
        else:
            st.info("No previous meetings found.")
            
    except Exception as e:
        st.error(f"Error loading meeting history: {e}")

def main():
    """Main dashboard application"""
    render_header()
    
    # Control panel in sidebar
    api_key = render_control_panel()
    
    if api_key:
        # Main content area
        render_meeting_status()
        st.markdown("---")
        
        # Create tabs for different views
        tab1, tab2, tab3, tab4 = st.tabs(["📝 Live Transcript", "📊 Summary", "📈 Analytics", "📚 History"])
        
        with tab1:
            render_live_transcript()
        
        with tab2:
            render_summary_section()
        
        with tab3:
            render_analytics()
        
        with tab4:
            render_historical_meetings()
        
        # Auto-refresh every 5 seconds if meeting is active
        if st.session_state.dashboard_state.is_meeting_active:
            time.sleep(5)
            st.rerun()

# WebSocket server for real-time updates (optional enhancement)
class WebSocketServer:
    """WebSocket server for real-time dashboard updates"""
    
    def __init__(self, port: int = 8765):
        self.port = port
        self.clients = set()
        
    async def register_client(self, websocket, path):
        """Register a new WebSocket client"""
        self.clients.add(websocket)
        try:
            await websocket.wait_closed()
        finally:
            self.clients.remove(websocket)
    
    async def broadcast_update(self, message: Dict):
        """Broadcast update to all connected clients"""
        if self.clients:
            await asyncio.gather(
                *[client.send(json.dumps(message)) for client in self.clients],
                return_exceptions=True
            )
    
    def start_server(self):
        """Start the WebSocket server"""
        return websockets.serve(self.register_client, "localhost", self.port)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #6b7280; padding: 1rem;">
    <p>🤖 AI-Powered Meeting Assistant | Built with Streamlit, OpenAI, and ❤️</p>
    <p><small>Real-time transcription • Intelligent summarization • Automated action items</small></p>
</div>
""", unsafe_allow_html=True)

if __name__ == "__main__":
    main()