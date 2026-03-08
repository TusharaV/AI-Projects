from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
from dotenv import load_dotenv
import os
import json
import base64
# Don't import agents at module level - import lazily to avoid startup errors

# Load environment variables
load_dotenv()

app = FastAPI(title="Nightly Planner")

# CORS middleware for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PlannerRequest(BaseModel):
    role: str
    work_context: str
    wake_up_time: str
    finish_work_time: str
    meetings: str
    energy_level: str
    personal_tasks: str
    exercise_time: str
    sleep_time: str

@app.get("/health")
async def health_check():
    """Simple health check endpoint"""
    return JSONResponse(content={"status": "ok", "message": "Server is running"})

@app.get("/", response_class=HTMLResponse)
async def read_root():
    """Serve the HTML file"""
    with open("index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())

@app.get("/api/test")
async def test_endpoint():
    """Test endpoint - quick check only (no LLM calls)"""
    try:
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            return JSONResponse(content={"status": "error", "message": "API key not found"})
        
        # Only test import and graph creation (no API call)
        from agents import create_agent_system
        agent_system = create_agent_system(api_key)
        
        return JSONResponse(content={
            "status": "success",
            "message": "Server and agent graph OK. Use Generate My Plan to test full flow.",
            "api_key_present": True
        })
    except Exception as e:
        import traceback
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "message": str(e),
                "error_type": type(e).__name__,
                "traceback": traceback.format_exc()
            }
        )

@app.post("/api/generate-plan")
async def generate_plan(
    role: str = Form(...),
    work_context: str = Form(...),
    wake_up_time: str = Form(...),
    finish_work_time: str = Form(...),
    meetings: str = Form(""),
    energy_level: str = Form(...),
    personal_tasks: str = Form(""),
    exercise_time: str = Form(...),
    sleep_time: str = Form(...),
    resume: Optional[UploadFile] = File(None)
):
    """Generate the nightly plan using the multi-agent system"""
    try:
        # Validate API key
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise HTTPException(status_code=500, detail="ANTHROPIC_API_KEY not found in environment. Please check your .env file.")
        
        # Validate API key format (should start with sk-)
        if not api_key.startswith("sk-"):
            raise HTTPException(status_code=500, detail="Invalid ANTHROPIC_API_KEY format. API key should start with 'sk-'")
        
        # Handle resume file if uploaded
        resume_content = None
        resume_filename = None
        if resume:
            resume_content = await resume.read()
            resume_filename = resume.filename
            # Convert to base64 for passing to agents
            resume_base64 = base64.b64encode(resume_content).decode('utf-8')
        else:
            resume_base64 = None
        
        # Create agent system - import lazily
        try:
            from agents import create_agent_system
            agent_system = create_agent_system(api_key)
        except Exception as create_error:
            print(f"Error creating main agent system: {create_error}")
            import traceback
            traceback.print_exc()
            print("Trying simplified sequential version...")
            try:
                from agents_simple import create_agent_system_simple
                agent_system = create_agent_system_simple(api_key)
                print("Using simplified sequential agent system")
            except Exception as simple_error:
                print(f"Error creating simplified system: {simple_error}")
                traceback.print_exc()
                raise create_error  # Raise original error
        
        # Prepare input for agents - initialize all required fields including optional ones
        user_input = {
            "role": role,
            "work_context": work_context,
            "wake_up_time": wake_up_time,
            "finish_work_time": finish_work_time,
            "meetings": meetings or "",
            "energy_level": energy_level,
            "personal_tasks": personal_tasks or "",
            "exercise_time": exercise_time,
            "sleep_time": sleep_time,
            "resume_base64": resume_base64,
            "resume_filename": resume_filename,
            "intake_analysis": None,
            "learning_suggestions": None,
            "health_suggestions": None,
            "career_analysis": None,
            "learning_path": None,
            "schedule": None,
            "final_output": None,
        }
        
        # Run the agent system
        print(f"\n{'='*80}")
        print("Starting agent system execution")
        print(f"Input keys: {list(user_input.keys())}")
        print(f"{'='*80}\n")
        
        try:
            result = await agent_system.ainvoke(user_input)
            print(f"\n{'='*80}")
            print("Agent system completed successfully")
            print(f"Result keys: {list(result.keys())}")
            print(f"{'='*80}\n")
        except Exception as agent_error:
            print(f"\n{'='*80}")
            print("ERROR in agent_system.ainvoke:")
            print(f"Error type: {type(agent_error).__name__}")
            print(f"Error message: {str(agent_error)}")
            print(f"{'='*80}")
            import traceback
            print("\nFull traceback:")
            print(traceback.format_exc())
            print(f"{'='*80}\n")
            raise
        
        # Return the final output from supervisor
        final_output = result.get("final_output")
        
        # If final_output is None, try to construct from result
        if final_output is None:
            # Try to build output from individual components
            schedule_data = result.get("schedule", [])
            learning_data = result.get("learning_suggestions", [])
            health_data = result.get("health_suggestions", {})
            learning_path_str = result.get("learning_path")
            
            # Parse if strings
            if isinstance(schedule_data, str):
                try:
                    schedule_data = json.loads(schedule_data)
                except:
                    schedule_data = []
            
            if isinstance(learning_data, str):
                try:
                    learning_data = json.loads(learning_data)
                except:
                    learning_data = []
            
            if isinstance(health_data, str):
                try:
                    health_data = json.loads(health_data)
                except:
                    health_data = {}
            
            # Parse learning_path if it's a string
            learning_path_data = None
            if learning_path_str:
                try:
                    if isinstance(learning_path_str, str):
                        learning_path_data = json.loads(learning_path_str)
                    else:
                        learning_path_data = learning_path_str
                except:
                    learning_path_data = None
            
            final_output = {
                "summary": result.get("intake_analysis", "Your personalized schedule is ready!"),
                "schedule": schedule_data,
                "learning": learning_data,
                "exercise": health_data,
                "learning_path": learning_path_data,
                "notes": ""
            }
        
        # Parse schedule if it's a string
        if final_output and isinstance(final_output.get("schedule"), str):
            try:
                final_output["schedule"] = json.loads(final_output["schedule"])
            except:
                pass
        
        # Parse learning if it's a string
        if final_output and isinstance(final_output.get("learning"), str):
            try:
                final_output["learning"] = json.loads(final_output["learning"])
            except:
                pass
        
        # Parse exercise if it's a string
        if final_output and isinstance(final_output.get("exercise"), str):
            try:
                final_output["exercise"] = json.loads(final_output["exercise"])
            except:
                pass
        
        # Parse learning_path if it's a string
        if final_output and isinstance(final_output.get("learning_path"), str):
            try:
                final_output["learning_path"] = json.loads(final_output["learning_path"])
            except:
                pass
        
        if not final_output:
            raise HTTPException(status_code=500, detail="Failed to generate plan output")
        
        return JSONResponse(content=final_output)
    
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        # Print full traceback to console for debugging
        print("=" * 80)
        print("FULL ERROR TRACEBACK:")
        print("=" * 80)
        print(error_details)
        print("=" * 80)
        
        # Return detailed error message
        error_type = type(e).__name__
        error_str = str(e)
        error_message = f"{error_type}: {error_str}"
        
        # Include more details for common errors
        if "not_found_error" in error_str.lower() or "404" in error_str.lower() or "model" in error_str.lower():
            error_message += " (Model not found - check model name in agents.py)"
        elif "ANTHROPIC_API_KEY" in error_str or "api" in error_str.lower() or "authentication" in error_str.lower():
            error_message += " (Check your API key configuration)"
        elif "graph" in error_str.lower() or "node" in error_str.lower():
            error_message += " (LangGraph workflow error)"
        elif "json" in error_str.lower():
            error_message += " (JSON parsing error)"
        
        # Return error with more context
        raise HTTPException(
            status_code=500, 
            detail=f"{error_message}. Check server terminal for full traceback."
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
