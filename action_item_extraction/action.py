#!/usr/bin/env python3
"""
Real-Time AI-Powered Meeting Assistant
Advanced features: Streaming ASR, Real-time summarization, Action item extraction
"""

import asyncio
import json
import time
import threading
import queue
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
from collections import deque
import re

import pyaudio
import openai
import streamlit as st
import websockets
import sqlite3
from reportlab.lib.pagesizes import letter
from reportlab.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class TranscriptSegment:
    """Represents a segment of transcribed speech"""
    timestamp: datetime
    speaker_id: Optional[str]
    text: str
    confidence: float
    is_final: bool = False

@dataclass
class ActionItem:
    """Represents an extracted action item"""
    text: str
    assignee: Optional[str]
    deadline: Optional[str]
    priority: str = "medium"
    timestamp: datetime = None

@dataclass
class MeetingSummary:
    """Represents a meeting summary at a point in time"""
    timestamp: datetime
    short_summary: str
    key_points: List[str]
    decisions: List[str]
    action_items: List[ActionItem]
    participant_count: int

class StreamingASR:
    """Handles streaming speech recognition using OpenAI Whisper"""
    
    def __init__(self, api_key: str):
        self.client = openai.OpenAI(api_key=api_key)
        self.audio_queue = queue.Queue()
        self.transcript_queue = queue.Queue()
        self.is_running = False
        
    def start_streaming(self):
        """Start the streaming ASR process"""
        self.is_running = True
        threading.Thread(target=self._process_audio_stream, daemon=True).start()
        
    def stop_streaming(self):
        """Stop the streaming ASR process"""
        self.is_running = False
        
    def add_audio_chunk(self, audio_data: bytes):
        """Add audio chunk to processing queue"""
        if not self.audio_queue.full():
            self.audio_queue.put(audio_data)
            
    def get_transcript(self) -> Optional[TranscriptSegment]:
        """Get the next available transcript segment"""
        try:
            return self.transcript_queue.get_nowait()
        except queue.Empty:
            return None
            
    def _process_audio_stream(self):
        """Process audio chunks and convert to text"""
        audio_buffer = b""
        last_process_time = time.time()
        
        while self.is_running:
            try:
                # Collect audio chunks for processing
                while not self.audio_queue.empty() and len(audio_buffer) < 32000:  # ~2 seconds at 16kHz
                    chunk = self.audio_queue.get_nowait()
                    audio_buffer += chunk
                
                # Process if we have enough audio or enough time has passed
                current_time = time.time()
                if len(audio_buffer) >= 16000 or (current_time - last_process_time) > 2.0:
                    if audio_buffer:
                        transcript = self._transcribe_audio(audio_buffer)
                        if transcript.strip():
                            segment = TranscriptSegment(
                                timestamp=datetime.now(),
                                speaker_id=None,  # TODO: Add speaker diarization
                                text=transcript,
                                confidence=0.9,  # Placeholder
                                is_final=True
                            )
                            self.transcript_queue.put(segment)
                        
                        audio_buffer = b""
                        last_process_time = current_time
                
                time.sleep(0.1)  # Prevent busy waiting
                
            except Exception as e:
                logger.error(f"ASR processing error: {e}")
                time.sleep(1)
                
    def _transcribe_audio(self, audio_data: bytes) -> str:
        """Transcribe audio using OpenAI Whisper API"""
        try:
            # Save audio to temporary file (Whisper API requirement)
            import tempfile
            import wave
            
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                # Create WAV file
                with wave.open(temp_file.name, 'wb') as wav_file:
                    wav_file.setnchannels(1)  # Mono
                    wav_file.setsampwidth(2)  # 16-bit
                    wav_file.setframerate(44100)  # Sample rate
                    wav_file.writeframes(audio_data)
                
                # Transcribe using Whisper
                with open(temp_file.name, "rb") as audio_file:
                    response = self.client.audio.transcriptions.create(
                        model="whisper-1",
                        file=audio_file,
                        language="en"
                    )
                    
                import os
                os.unlink(temp_file.name)  # Clean up
                return response.text
                
        except Exception as e:
            logger.error(f"Transcription error: {e}")
            return ""

class IntelligentSummarizer:
    """Handles real-time summarization and key point extraction"""
    
    def __init__(self, api_key: str, context_window: int = 4000):
        self.client = openai.OpenAI(api_key=api_key)
        self.context_window = context_window
        self.conversation_history = deque(maxlen=100)  # Keep last 100 segments
        self.last_summary_time = datetime.now()
        self.summary_interval = timedelta(minutes=2)  # Summarize every 2 minutes
        
    def add_transcript_segment(self, segment: TranscriptSegment):
        """Add a new transcript segment to the conversation"""
        self.conversation_history.append(segment)
        
    def should_summarize(self) -> bool:
        """Check if it's time to generate a new summary"""
        return datetime.now() - self.last_summary_time >= self.summary_interval
        
    def generate_summary(self) -> Optional[MeetingSummary]:
        """Generate a comprehensive meeting summary"""
        if not self.conversation_history:
            return None
            
        try:
            # Prepare conversation text
            conversation_text = self._prepare_conversation_context()
            
            # Generate summary using GPT-4
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "system",
                        "content": """You are an expert meeting assistant. Analyze the conversation and provide:
1. A concise summary (2-3 sentences)
2. Key points discussed (bullet points)
3. Decisions made (if any)
4. Action items with assignees and deadlines (if mentioned)

Return your response in JSON format with keys: summary, key_points, decisions, action_items"""
                    },
                    {
                        "role": "user", 
                        "content": f"Analyze this meeting conversation:\n\n{conversation_text}"
                    }
                ],
                temperature=0.3,
                max_tokens=1000
            )
            
            # Parse AI response
            ai_response = json.loads(response.choices[0].message.content)
            
            # Extract action items
            action_items = []
            for item in ai_response.get("action_items", []):
                if isinstance(item, str):
                    action_items.append(ActionItem(
                        text=item,
                        assignee=None,
                        deadline=None,
                        timestamp=datetime.now()
                    ))
                elif isinstance(item, dict):
                    action_items.append(ActionItem(
                        text=item.get("text", ""),
                        assignee=item.get("assignee"),
                        deadline=item.get("deadline"),
                        timestamp=datetime.now()
                    ))
            
            summary = MeetingSummary(
                timestamp=datetime.now(),
                short_summary=ai_response.get("summary", ""),
                key_points=ai_response.get("key_points", []),
                decisions=ai_response.get("decisions", []),
                action_items=action_items,
                participant_count=self._estimate_participants()
            )
            
            self.last_summary_time = datetime.now()
            return summary
            
        except Exception as e:
            logger.error(f"Summarization error: {e}")
            return None
            
    def _prepare_conversation_context(self) -> str:
        """Prepare conversation text for summarization"""
        segments = list(self.conversation_history)[-20:]  # Last 20 segments
        
        conversation_lines = []
        for segment in segments:
            timestamp_str = segment.timestamp.strftime("%H:%M:%S")
            speaker = segment.speaker_id or "Speaker"
            conversation_lines.append(f"[{timestamp_str}] {speaker}: {segment.text}")
            
        return "\n".join(conversation_lines)
        
    def _estimate_participants(self) -> int:
        """Estimate number of participants (placeholder for speaker diarization)"""
        return 2  # Placeholder - would use actual speaker diarization

class ActionItemExtractor:
    """Extracts action items, decisions, and key points using NLP"""
    
    def __init__(self):
        # Regex patterns for action item detection
        self.action_patterns = [
            r"(.*?)\s+(?:will|should|need to|must)\s+(.*?)(?:\s+by\s+(.*?))?(?:\.|$)",
            r"(?:action item|todo|task):\s*(.*?)(?:\s+assigned to\s+(.*?))?(?:\s+due\s+(.*?))?(?:\.|$)",
            r"(.*?)\s+is responsible for\s+(.*?)(?:\s+by\s+(.*?))?(?:\.|$)"
        ]
        
        # Keywords that indicate decisions
        self.decision_keywords = ["decided", "agreed", "concluded", "resolved", "determined"]
        
        # Keywords that indicate deadlines
        self.deadline_patterns = [
            r"by\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)",
            r"by\s+(january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2}",
            r"by\s+(\d{1,2}/\d{1,2})",
            r"(?:in|within)\s+(\d+)\s+(days?|weeks?|months?)"
        ]
        
    def extract_action_items(self, text: str) -> List[ActionItem]:
        """Extract action items from text using pattern matching"""
        action_items = []
        
        for pattern in self.action_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                groups = match.groups()
                assignee = groups[0] if len(groups) > 0 else None
                task = groups[1] if len(groups) > 1 else None
                deadline = groups[2] if len(groups) > 2 else None
                
                if task:
                    action_items.append(ActionItem(
                        text=task.strip(),
                        assignee=assignee.strip() if assignee else None,
                        deadline=deadline.strip() if deadline else None,
                        timestamp=datetime.now()
                    ))
        
        return action_items
        
    def extract_decisions(self, text: str) -> List[str]:
        """Extract decisions from text"""
        decisions = []
        sentences = text.split('.')
        
        for sentence in sentences:
            sentence = sentence.strip()
            for keyword in self.decision_keywords:
                if keyword in sentence.lower():
                    decisions.append(sentence)
                    break
                    
        return decisions

class MeetingDatabase:
    """Handles persistence of meeting data"""
    
    def __init__(self, db_path: str = "meetings.db"):
        self.db_path = db_path
        self._initialize_database()
        
    def _initialize_database(self):
        """Initialize SQLite database with required tables"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Meetings table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS meetings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT,
                start_time TIMESTAMP,
                end_time TIMESTAMP,
                participants INTEGER,
                summary TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Transcripts table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS transcripts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                meeting_id INTEGER,
                timestamp TIMESTAMP,
                speaker_id TEXT,
                text TEXT,
                confidence REAL,
                FOREIGN KEY (meeting_id) REFERENCES meetings (id)
            )
        """)
        
        # Action items table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS action_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                meeting_id INTEGER,
                text TEXT,
                assignee TEXT,
                deadline TEXT,
                priority TEXT DEFAULT 'medium',
                status TEXT DEFAULT 'open',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (meeting_id) REFERENCES meetings (id)
            )
        """)
        
        conn.commit()
        conn.close()
        
    def create_meeting(self, title: str, participants: int = 1) -> int:
        """Create a new meeting record"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO meetings (title, start_time, participants)
            VALUES (?, ?, ?)
        """, (title, datetime.now(), participants))
        
        meeting_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return meeting_id
        
    def save_transcript_segment(self, meeting_id: int, segment: TranscriptSegment):
        """Save a transcript segment"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO transcripts (meeting_id, timestamp, speaker_id, text, confidence)
            VALUES (?, ?, ?, ?, ?)
        """, (meeting_id, segment.timestamp, segment.speaker_id, segment.text, segment.confidence))
        
        conn.commit()
        conn.close()
        
    def save_action_items(self, meeting_id: int, action_items: List[ActionItem]):
        """Save action items for a meeting"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        for item in action_items:
            cursor.execute("""
                INSERT INTO action_items (meeting_id, text, assignee, deadline, priority)
                VALUES (?, ?, ?, ?, ?)
            """, (meeting_id, item.text, item.assignee, item.deadline, item.priority))
        
        conn.commit()
        conn.close()
        
    def end_meeting(self, meeting_id: int, summary: str):
        """Mark meeting as ended and save final summary"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            UPDATE meetings 
            SET end_time = ?, summary = ?
            WHERE id = ?
        """, (datetime.now(), summary, meeting_id))
        
        conn.commit()
        conn.close()

class MeetingExporter:
    """Exports meeting data to various formats"""
    
    @staticmethod
    def export_to_pdf(meeting_id: int, db: MeetingDatabase, filename: str):
        """Export meeting to PDF format"""
        try:
            # Get meeting data
            conn = sqlite3.connect(db.db_path)
            cursor = conn.cursor()
            
            # Get meeting info
            cursor.execute("SELECT * FROM meetings WHERE id = ?", (meeting_id,))
            meeting = cursor.fetchone()
            
            if not meeting:
                logger.error(f"Meeting {meeting_id} not found")
                return False
                
            # Get transcripts
            cursor.execute("""
                SELECT timestamp, speaker_id, text 
                FROM transcripts 
                WHERE meeting_id = ? 
                ORDER BY timestamp
            """, (meeting_id,))
            transcripts = cursor.fetchall()
            
            # Get action items
            cursor.execute("""
                SELECT text, assignee, deadline, priority 
                FROM action_items 
                WHERE meeting_id = ?
            """, (meeting_id,))
            action_items = cursor.fetchall()
            
            conn.close()
            
            # Create PDF
            doc = SimpleDocTemplate(filename, pagesize=letter)
            styles = getSampleStyleSheet()
            story = []
            
            # Title
            title = meeting[1] or f"Meeting {meeting_id}"
            story.append(Paragraph(f"<b>{title}</b>", styles['Title']))
            story.append(Spacer(1, 12))
            
            # Meeting info
            start_time = datetime.fromisoformat(meeting[2]).strftime("%Y-%m-%d %H:%M:%S")
            story.append(Paragraph(f"<b>Start Time:</b> {start_time}", styles['Normal']))
            story.append(Paragraph(f"<b>Participants:</b> {meeting[4]}", styles['Normal']))
            story.append(Spacer(1, 12))
            
            # Summary
            if meeting[5]:  # summary field
                story.append(Paragraph("<b>Summary</b>", styles['Heading2']))
                story.append(Paragraph(meeting[5], styles['Normal']))
                story.append(Spacer(1, 12))
            
            # Action Items
            if action_items:
                story.append(Paragraph("<b>Action Items</b>", styles['Heading2']))
                for item in action_items:
                    item_text = f"• {item[0]}"
                    if item[1]:  # assignee
                        item_text += f" (Assigned to: {item[1]})"
                    if item[2]:  # deadline
                        item_text += f" (Due: {item[2]})"
                    story.append(Paragraph(item_text, styles['Normal']))
                story.append(Spacer(1, 12))
            
            # Transcript
            if transcripts:
                story.append(Paragraph("<b>Full Transcript</b>", styles['Heading2']))
                for transcript in transcripts:
                    timestamp = datetime.fromisoformat(transcript[0]).strftime("%H:%M:%S")
                    speaker = transcript[1] or "Speaker"
                    text = transcript[2]
                    story.append(Paragraph(f"<b>[{timestamp}] {speaker}:</b> {text}", styles['Normal']))
            
            doc.build(story)
            return True
            
        except Exception as e:
            logger.error(f"PDF export error: {e}")
            return False

class MeetingAssistant:
    """Main orchestrator for the meeting assistant"""
    
    def __init__(self, openai_api_key: str):
        self.audio_capture = AudioCapture()
        self.asr = StreamingASR(openai_api_key)
        self.summarizer = IntelligentSummarizer(openai_api_key)
        self.action_extractor = ActionItemExtractor()
        self.database = MeetingDatabase()
        
        self.meeting_id = None
        self.is_running = False
        self.live_transcript = []
        self.current_summary = None
        
    def start_meeting(self, title: str = "New Meeting"):
        """Start a new meeting session"""
        logger.info(f"Starting meeting: {title}")
        
        # Create meeting record
        self.meeting_id = self.database.create_meeting(title)
        
        # Start audio capture
        self.audio_capture.start()
        
        # Start ASR
        self.asr.start_streaming()
        
        self.is_running = True
        
        # Start main processing loop
        threading.Thread(target=self._main_processing_loop, daemon=True).start()
        
    def stop_meeting(self):
        """Stop the current meeting"""
        logger.info("Stopping meeting...")
        
        self.is_running = False
        
        # Stop components
        self.audio_capture.stop()
        self.asr.stop_streaming()
        
        # Generate final summary
        if self.current_summary:
            self.database.end_meeting(self.meeting_id, self.current_summary.short_summary)
            
        logger.info(f"Meeting {self.meeting_id} ended and saved")
        
    def export_meeting(self, format_type: str = "pdf") -> str:
        """Export the current meeting"""
        if not self.meeting_id:
            return None
            
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"meeting_{self.meeting_id}_{timestamp}.pdf"
        
        if format_type == "pdf":
            success = MeetingExporter.export_to_pdf(self.meeting_id, self.database, filename)
            return filename if success else None
            
        return None
        
    def get_live_status(self) -> Dict:
        """Get current meeting status for dashboard"""
        return {
            "meeting_id": self.meeting_id,
            "is_running": self.is_running,
            "transcript_segments": len(self.live_transcript),
            "current_summary": asdict(self.current_summary) if self.current_summary else None,
            "live_transcript": [asdict(seg) for seg in self.live_transcript[-10:]]  # Last 10 segments
        }
        
    def _main_processing_loop(self):
        """Main processing loop that handles real-time transcription and summarization"""
        while self.is_running:
            try:
                # Get audio chunk and send to ASR
                audio_chunk = self.audio_capture.read_chunk()
                if audio_chunk:
                    self.asr.add_audio_chunk(audio_chunk)
                
                # Process transcript segments
                segment = self.asr.get_transcript()
                if segment:
                    logger.info(f"New transcript: {segment.text}")
                    
                    # Add to live transcript
                    self.live_transcript.append(segment)
                    
                    # Save to database
                    self.database.save_transcript_segment(self.meeting_id, segment)
                    
                    # Add to summarizer
                    self.summarizer.add_transcript_segment(segment)
                    
                    # Extract action items
                    action_items = self.action_extractor.extract_action_items(segment.text)
                    if action_items:
                        self.database.save_action_items(self.meeting_id, action_items)
                
                # Generate summary if needed
                if self.summarizer.should_summarize():
                    logger.info("Generating meeting summary...")
                    summary = self.summarizer.generate_summary()
                    if summary:
                        self.current_summary = summary
                        logger.info(f"Summary generated: {summary.short_summary}")
                
                time.sleep(0.1)  # Prevent busy waiting
                
            except Exception as e:
                logger.error(f"Processing loop error: {e}")
                time.sleep(1)

# Example usage
if __name__ == "__main__":
    import os
    
    # Initialize the meeting assistant
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Please set OPENAI_API_KEY environment variable")
        exit(1)
    
    assistant = MeetingAssistant(api_key)
    
    try:
        # Start a meeting
        assistant.start_meeting("Weekly Team Standup")
        
        print("Meeting started! Speak into your microphone...")
        print("Press Ctrl+C to stop the meeting")
        
        # Keep running until interrupted
        while True:
            status = assistant.get_live_status()
            if status["current_summary"]:
                print(f"\nCurrent summary: {status['current_summary']['short_summary']}")
            time.sleep(5)
            
    except KeyboardInterrupt:
        print("\nStopping meeting...")
        assistant.stop_meeting()
        
        # Export meeting
        pdf_file = assistant.export_meeting("pdf")
        if pdf_file:
            print(f"Meeting exported to: {pdf_file}")
        
        print("Meeting assistant stopped.")