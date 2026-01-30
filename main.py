import io
import json
import uvicorn
import re
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from PyPDF2 import PdfReader

# Safety import for YouTube
try:
    from youtube_search import YoutubeSearch
    YOUTUBE_AVAILABLE = True
except ImportError:
    YOUTUBE_AVAILABLE = False
    print("Warning: youtube_search module not found. Video links will be disabled.")

app = FastAPI()

# Allow MAUI app to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Use your Gemini Key
client = genai.Client(api_key="AIzaSyD0vXGzdRdK_P0cz4rVGYgp_cIPFSoTksc")

# Global variable to store the last processed text for the session
# (In a real app, use a database)
last_processed_text = ""

@app.post("/process-pdf")
async def process_pdf(file: UploadFile = File(...)):
    global last_processed_text
    try:
        content = await file.read()
        pdf_reader = PdfReader(io.BytesIO(content))
        text = "".join([page.extract_text() or "" for page in pdf_reader.pages])
        last_processed_text = text[:15000] # Store for Quiz/Summary later

        prompt = (
            f"Act as a pro teacher. Extract 5 deep questions and answers from this text. "
            f"Provide a YouTube search keyword for each. "
            f"Return ONLY a JSON array: [{{'question': '...', 'answer': '...', 'yt_query': '...'}}]. "
            f"Text: {last_processed_text}"
        )
        
        response = client.models.generate_content(model="gemini-2.0-flash", contents=prompt)
        json_str = re.search(r'\[.*\]', response.text, re.DOTALL).group(0)
        data = json.loads(json_str)

        for item in data:
            if YOUTUBE_AVAILABLE:
                search = YoutubeSearch(item['yt_query'], max_results=1).to_dict()
                item['video_url'] = f"https://www.youtube.com/watch?v={search[0]['id']}" if search else ""
            else:
                item['video_url'] = "YouTube search unavailable"

        return {"status": "success", "ai_data": data}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.get("/ask-question")
async def ask_question(query: str):
    try:
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=f"Explain this study concept simply in 3 sentences: {query}"
        )
        return {"answer": response.text}
    except Exception as e:
        return {"answer": "AI is currently busy. Try again shortly."}

@app.get("/summarize")
async def summarize():
    if not last_processed_text:
        return {"summary": "No document uploaded yet. Faculty must upload a PDF first."}
    
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=f"Summarize this material into 5 bullet points for quick revision: {last_processed_text}"
    )
    return {"summary": response.text}

@app.get("/generate-quiz")
async def generate_quiz():
    if not last_processed_text:
        return {"quiz": "Upload a PDF first to generate a quiz."}

    prompt = (
        "Based on this text, create 3 Multiple Choice Questions. "
        "For each, give the question, 4 options, and the correct answer. "
        "Format as JSON: [{'q': '...', 'options': ['...', '...'], 'correct': '...'}]"
    )
    response = client.models.generate_content(
        model="gemini-2.0-flash", 
        contents=f"{prompt} Text: {last_processed_text}"
    )
    # Extract JSON
    json_match = re.search(r'\[.*\]', response.text, re.DOTALL)
    return {"quiz": json.loads(json_match.group(0)) if json_match else "Error generating quiz"}

if __name__ == "__main__":
    # Ensure this is the very last block
    uvicorn.run(app, host="0.0.0.0", port=8000)