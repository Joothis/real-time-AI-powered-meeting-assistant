
#!/usr/bin/env python3
from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict
import os
import asyncio
import json
from datetime import datetime

from meeting_assistant_core import MeetingAssistant, MeetingDatabase, MeetingExporter

app = FastAPI(title="AI Meeting Assistant API", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
meeting_assistant = None
current_meeting_id = None

# Pydantic models
class MeetingStart(BaseModel):
    title: str
    participants: Optional[int] = 1

class MeetingStatus(BaseModel):
    meeting_id: Optional[int]
    is_running: bool
    title: Optional[str]
    start_time: Optional[datetime]
    participants: Optional[int]

class ActionItem(BaseModel):
    text: str
    assignee: Optional[str]
    deadline: Optional[str]
    priority: str = "medium"

 @app.on_event("startup")
async def startup_event():
    global meeting_assistant
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY environment variable not set")
    
    meeting_assistant = MeetingAssistant(api_key)

 @app.get("/")
async def root():
    return {"message": "AI Meeting Assistant API", "version": "1.0.0"}

 @app.post("/meetings/start")
async def start_meeting(meeting_data: MeetingStart):
    global current_meeting_id
    
    if meeting_assistant.is_running:
        raise HTTPException(status_code=400, detail="Meeting already in progress")
    
    try:
        meeting_assistant.start_meeting(meeting_data.title)
        current_meeting_id = meeting_assistant.meeting_id
        
        return {
            "meeting_id": current_meeting_id,
            "title": meeting_data.title,
            "status": "started",
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

 @app.post("/meetings/stop")
async def stop_meeting():
    global current_meeting_id
    
    if not meeting_assistant.is_running:
        raise HTTPException(status_code=400, detail="No meeting in progress")
    
    try:
        meeting_assistant.stop_meeting()
        stopped_meeting_id = current_meeting_id
        current_meeting_id = None
        
        return {
            "meeting_id": stopped_meeting_id,
            "status": "stopped",
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

 @app.get("/meetings/status")
async def get_meeting_status():
    status = meeting_assistant.get_live_status()
    return status

 @app.get("/meetings/{meeting_id}/export")
async def export_meeting(meeting_id: int, format: str = "pdf"):
    db = MeetingDatabase()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"meeting_{meeting_id}_{timestamp}.{format}"
    
    try:
        if format == "pdf":
            success = MeetingExporter.export_to_pdf(meeting_id, db, filename)
            if success:
                return FileResponse(
                    filename,
                    media_type="application/pdf",
                    filename=filename
                )
        
        raise HTTPException(status_code=400, detail="Export failed")
