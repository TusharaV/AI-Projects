from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import anthropic
import os
import io
from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv()
app = FastAPI()

# Initialize Anthropic client with timeout settings
import httpx
client = anthropic.Anthropic(
    api_key=os.getenv("ANTHROPIC_API_KEY"),
    timeout=httpx.Timeout(60.0, connect=10.0)
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    """Serve the HTML test page"""
    return FileResponse("test_resume_upload.html")

@app.get("/api")
async def api_status():
    return {"status": "Resume Analyzer API is running", "endpoint": "/api/analyze-resume"}

@app.get("/api/test-network")
async def test_network():
    """Test if we can reach the internet"""
    import httpx
    try:
        async with httpx.AsyncClient() as http_client:
            response = await http_client.get("https://www.google.com", timeout=5.0)
            return {"success": True, "status_code": response.status_code}
    except Exception as e:
        return {"error": str(e), "type": type(e).__name__}

@app.get("/api/test-key")
async def test_api_key():
    """Test if the Anthropic API key works"""
    try:
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            return {"error": "ANTHROPIC_API_KEY not found in environment"}

        print(f"Testing API key: {api_key[:20]}...")
        test_client = anthropic.Anthropic(
            api_key=api_key,
            timeout=httpx.Timeout(60.0, connect=10.0)
        )
        print("Calling Anthropic API...")
        response = test_client.messages.create(
            model="claude-sonnet-4-5-20250929",
            max_tokens=50,
            messages=[{"role": "user", "content": "Say 'API key works!'"}]
        )
        return {
            "success": True,
            "message": response.content[0].text,
            "model": "claude-sonnet-4-5-20250929"
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"error": str(e), "type": type(e).__name__}

@app.post("/api/test-upload")
async def test_upload(resume: UploadFile = File(...)):
    """Test endpoint to verify PDF upload works without calling Claude"""
    try:
        pdf_bytes = await resume.read()
        pdf_file = io.BytesIO(pdf_bytes)
        reader = PdfReader(pdf_file)
        resume_text = ""
        for page in reader.pages:
            resume_text += page.extract_text()

        return JSONResponse(content={
            "success": True,
            "filename": resume.filename,
            "size_bytes": len(pdf_bytes),
            "text_length": len(resume_text),
            "preview": resume_text[:200]
        })
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.post("/api/analyze-resume")
async def analyze_resume(resume: UploadFile = File(...)):
    try:
        print("📥 Received resume upload request")
        file_bytes = await resume.read()
        print(f"📄 File size: {len(file_bytes)} bytes")
        print(f"📄 Filename: {resume.filename}")

        resume_text = ""

        # Check file type and extract text accordingly
        if resume.filename.lower().endswith('.pdf'):
            print("📄 Detected PDF file")
            pdf_file = io.BytesIO(file_bytes)
            reader = PdfReader(pdf_file)
            for page in reader.pages:
                resume_text += page.extract_text()
        elif resume.filename.lower().endswith('.docx'):
            print("📄 Detected DOCX file")
            from docx import Document
            docx_file = io.BytesIO(file_bytes)
            doc = Document(docx_file)
            for paragraph in doc.paragraphs:
                resume_text += paragraph.text + "\n"
        else:
            raise ValueError(f"Unsupported file type: {resume.filename}. Please upload PDF or DOCX.")

        print(f"📄 Resume extracted: {len(resume_text)} characters")
        print(f"🔑 API Key present: {bool(os.getenv('ANTHROPIC_API_KEY'))}")
        print(f"🤖 Calling Claude API...")

        response = client.messages.create(
        model="claude-sonnet-4-5-20250929",
        max_tokens=2048,
        system="""You are a brutally honest but deeply supportive career coach for QA engineers navigating the AI era.

The user has uploaded their resume. Their core fear is that AI will make their QA role obsolete. Their job to be done is clear: become the undeniable AI testing expert on their team.

Respond in this exact structure:

CURRENT SUPERPOWER:
[one sentence - what they already have that is valuable in AI era]

BIGGEST THREAT:
[one sentence - the skill gap that makes them most replaceable]

30-60-90 DAY PLAN:
Day 1-30: [what to learn] | [why] | [one resource]
Day 31-60: [next step] | [why] | [one resource]
Day 61-90: [the move that signals AI expert] | [why] | [one resource]

IRREPLACEABILITY STATEMENT:
[one powerful sentence they can say in their next performance review]

Be specific to THEIR resume. No generic advice.""",
        messages=[
            {"role": "user", "content": f"Here is my resume:\n\n{resume_text}"}
        ]
    )

        result = response.content[0].text
        print(f"✅ Analysis complete: {len(result)} characters")

        return JSONResponse(content={"plan": result})

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return JSONResponse(
            content={"error": str(e)},
            status_code=500
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)