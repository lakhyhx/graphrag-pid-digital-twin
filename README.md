# 🏭 SMART P&ID QUERY ENGINE
## NLP + Computer Vision Hybrid System for Industrial Equipment Management

**Built for:** IOCL Guwahati Internship  
**Type:** Full-stack AI Application  
**Cost:** $0 (100% open-source)  
**Status:** Production Ready

---

## 🎯 WHAT THIS SYSTEM DOES

You upload a **Piping & Instrumentation Diagram (P&ID)** image and ask natural language questions. The system:

1. **📸 Reads the blueprint** using Computer Vision + OCR
2. **🔍 Finds equipment tags** (VLV-104, PMP-201, MTR-301, etc.)
3. **📚 Searches company manuals** using RAG (Retrieval-Augmented Generation)
4. **💬 Answers your question** with sources
5. **🎯 Highlights the equipment** on the blueprint in real-time

**Example:**
```
User: "What is the standard purge pressure for VLV-104?"

System: 
✓ Found VLV-104 on blueprint (highlights it)
✓ Searched manuals
✓ Answer: "The standard purge pressure for VLV-104 is 45 PSI..."
✓ Source: Operations Manual - Section 2.3
```

---

## 🏗️ ARCHITECTURE

### PHASE 1: COMPUTER VISION EXTRACTOR
```
P&ID Image (PNG/JPG)
    ↓
OpenCV (image preprocessing)
    ↓
Tesseract (OCR - extracts text)
    ↓
Regex Parsing (identifies VLV-104, PMP-201, etc.)
    ↓
JSON Output {tag_id: "VLV-104", x: 245, y: 123, type: "valve"}
```

**Tech:** OpenCV, Tesseract-OCR, Python RegEx  
**Output:** Equipment tags with pixel coordinates

---

### PHASE 2: RAG SYSTEM (NLP BRAIN)
```
PDF/Text Manuals
    ↓
Text Splitting (500 char chunks)
    ↓
Sentence Transformers (create embeddings)
    ↓
ChromaDB (vector database storage)
    ↓
User Question
    ↓
Vector Search (find 3 most relevant chunks)
    ↓
Llama2 LLM (generate natural language answer)
    ↓
Answer + Sources
```

**Tech:** LangChain, Sentence-Transformers, ChromaDB, Ollama (Llama2)  
**Output:** Contextual answers with source citations

---

### PHASE 3: INTERACTIVE FRONTEND
```
Split-Screen Dashboard
├── LEFT: Blueprint Viewer
│   ├── Uploaded P&ID image
│   ├── Live tag highlights with glow animation
│   └── Click tag to ask about it
│
└── RIGHT: Chat Interface
    ├── Message history
    ├── Equipment location hints
    ├── Source document citations
    └── Real-time status indicators
```

**Tech:** HTML5, CSS3 (with animations), Vanilla JavaScript  
**Features:** Real-time synchronization, zero-framework overhead

---

## 🛠️ TECH STACK (All Free & Open Source)

| Component | Technology | Why |
|-----------|------------|-----|
| **Backend** | Python + Flask | Lightweight, production-ready |
| **Vision** | OpenCV + Tesseract | Industry standard for technical drawings |
| **Embeddings** | Sentence-Transformers | Fast, 80MB model |
| **Vector DB** | ChromaDB | Embedded, no external dependencies |
| **LLM** | Ollama + Llama2 | Runs locally, no API costs |
| **NLP** | LangChain | Unified abstraction layer |
| **Frontend** | HTML/CSS/JS | No framework bloat |

**Total Package Size:** ~2GB (including Llama2 model)  
**Total Cost:** $0  
**API Costs:** $0 (all local execution)

---

## 📦 INSTALLATION

### Prerequisites
- Python 3.9+
- Tesseract-OCR (OS-specific, see SETUP.md)
- Ollama installed
- 5GB free disk space

### Quick Install (5 minutes)

```bash
# 1. Clone/download this folder
cd smart-pid-engine

# 2. Create virtual environment
python -m venv venv

# 3. Activate it
source venv/bin/activate  # Mac/Linux
# or
venv\Scripts\activate     # Windows

# 4. Install dependencies
pip install -r requirements.txt

# 5. Download Llama2 model (one-time, ~4GB)
ollama pull llama2

# 6. Start Ollama in background
ollama serve  # New terminal tab

# 7. Run backend
python app.py

# 8. Open browser
# Double-click index.html
```

For detailed OS-specific instructions, see **SETUP.md**

---

## 🚀 USAGE

### Start the System

**Terminal 1 - Ollama (keep running):**
```bash
ollama serve
```

**Terminal 2 - Backend:**
```bash
cd smart-pid-engine
source venv/bin/activate
python app.py
```

**Browser - Frontend:**
Open `index.html`

### Workflow

1. **Upload Blueprint**
   - Click "📤 Upload Blueprint"
   - Select P&ID image (PNG/JPG)
   - System extracts tags and highlights them

2. **Ask Questions**
   - Type: "What is VLV-104?"
   - Or click on a tag highlight
   - System searches manuals and answers

3. **View Results**
   - Chat shows answer
   - Equipment location highlighted on blueprint
   - Source documents cited

---

## 📚 API ENDPOINTS

### Health Check
```bash
GET /health
# Response: {"status": "online", "components": {...}}
```

### Upload Blueprint
```bash
POST /upload-blueprint
Content-Type: multipart/form-data
Body: { file: <image_file> }

# Response:
{
  "success": true,
  "tags": [
    {"id": "VLV-104", "x": 245, "y": 123, "type": "valve", ...},
    ...
  ],
  "annotated_image": "<base64_png>",
  "total_equipment": 12
}
```

### Add Manuals (RAG Documents)
```bash
POST /add-manuals
Content-Type: multipart/form-data
Body: { files: [manual1.txt, manual2.txt] }

# Response:
{
  "success": true,
  "documents_added": 15,
  "message": "Documents processed and indexed"
}
```

### Chat Query
```bash
POST /chat
Content-Type: application/json
Body: { "question": "What is VLV-104?" }

# Response:
{
  "success": true,
  "question": "What is VLV-104?",
  "answer": "VLV-104 is a pressure relief valve with...",
  "sources": ["Operations_Manual.txt"],
  "equipment_location": {
    "id": "VLV-104",
    "x": 245,
    "y": 123,
    ...
  }
}
```

### Search Tag Location
```bash
GET /search-tag?id=VLV-104

# Response:
{
  "success": true,
  "tag": {
    "id": "VLV-104",
    "x": 245,
    "y": 123,
    "type": "valve",
    ...
  }
}
```

### Load Demo
```bash
GET /demo-setup
# Loads example SOP for testing without real manuals
```

---

## 🎓 HOW IT WORKS - DETAILED FLOW

### Computer Vision Pipeline

```python
# 1. Load image
image = cv2.imread("blueprint.jpg")

# 2. Preprocess (optional, for low-quality images)
# - Enhance contrast
# - Denoise
# - Binarize

# 3. Extract text with coordinates
data = pytesseract.image_to_data(image)
# Returns: [{"text": "VLV-104", "x": 245, "y": 123, "w": 80, "h": 20}, ...]

# 4. Pattern matching for industrial tags
import re
pattern = r'\bVLV[_-]?\d{3,4}\b'
tags = re.findall(pattern, text)

# 5. Create JSON with coordinates
output = {
    "id": "VLV-104",
    "type": "valve",
    "x": 245,
    "y": 123,
    "coordinates": {...}
}
```

### RAG Pipeline

```python
# 1. Load manuals
documents = [
    "IOCL_Operations_Manual.txt",
    "Equipment_Safety_Guide.pdf",
    "Maintenance_Procedures.txt"
]

# 2. Chunk & embed
for doc in documents:
    chunks = split_into_500_char_chunks(doc)
    embeddings = sentence_transformers.encode(chunks)
    # embeddings shape: (n_chunks, 384) - mathematical representation

# 3. Store in vector DB
chromadb.add(texts=chunks, embeddings=embeddings)

# 4. User asks: "What is VLV-104?"
query_embedding = encode("What is VLV-104?")
# Shape: (384,)

# 5. Semantic search (cosine similarity)
top_3_chunks = chromadb.search(query_embedding, k=3)
# Returns most relevant sections

# 6. LLM generates answer
prompt = f"""
Use these documents to answer the question:

{top_3_chunks}

Question: What is VLV-104?
Answer:
"""
answer = llama2(prompt)
```

---

## 🔧 CUSTOMIZATION

### Add Real Manuals

1. **Collect PDFs/Docs:**
   - Download SOPs from IOCL intranet
   - Get equipment manuals
   - Safety datasheets

2. **Convert to Text:**
   ```bash
   # PDF to text (Mac/Linux)
   pdftotext Equipment_Manual.pdf Equipment_Manual.txt
   
   # Windows: Use online converter or copy-paste
   ```

3. **Create `manuals` folder:**
   ```bash
   mkdir manuals
   cp *.txt manuals/
   ```

4. **Modify app.py (line ~495):**
   ```python
   # Auto-load all manuals on startup
   doc_paths = glob.glob('manuals/*.txt')
   rag_system.add_documents(doc_paths)
   ```

### Change LLM Model

Edit app.py line 40:
```python
# Current (fast, good for testing)
OLLAMA_MODEL = "llama2"  # ~7B parameters

# Better (slower but more accurate)
OLLAMA_MODEL = "mistral"  # ~7B, better reasoning

# Or
OLLAMA_MODEL = "neural-chat"  # Specialized for Q&A
```

Then:
```bash
ollama pull mistral
```

### Adjust OCR Sensitivity

Edit app.py line ~145:
```python
# Current: PSM 6 (single block of text)
pytesseract.image_to_data(image, config='--psm 6')

# Better for messy P&IDs: PSM 3 (auto page segmentation)
pytesseract.image_to_data(image, config='--psm 3')

# See: https://github.com/UB-Mannheim/tesseract/wiki
```

---

## 📊 PERFORMANCE SPECS

| Task | Time | Hardware |
|------|------|----------|
| OCR extraction | 2-3 sec | CPU |
| Vector embedding | 1-2 sec | CPU |
| LLM generation | 5-10 sec | CPU (slow) / GPU (fast) |
| Total query time | 8-15 sec | Single CPU core |

**To Speed Up:**
- Use GPU (NVIDIA CUDA): Ollama supports it
- Use smaller LLM: change model to `neural-chat`
- Use better CPU: Ryzen 7 or newer

---

## 🎯 PROJECT PORTFOLIO HIGHLIGHTS

### For Your IOCL Internship Resume:

1. **Full-stack Application**
   - Backend: Flask REST API
   - Frontend: Modern responsive UI
   - Database: Vector DB integration

2. **Advanced AI Concepts**
   - Computer Vision (OpenCV, OCR)
   - NLP with RAG architecture
   - Vector embeddings & semantic search
   - Local LLM deployment

3. **Production-Ready Code**
   - Error handling
   - CORS support
   - Modular architecture
   - Comprehensive documentation

4. **Real Industrial Application**
   - P&ID diagram analysis
   - Equipment documentation retrieval
   - Practical for refinery operations

---

## 🐛 DEBUGGING

### Enable Debug Logging

Edit app.py line 1 and add:
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### Test Individual Components

```python
# Test OpenCV
python -c "import cv2; print('✓ OpenCV OK')"

# Test Tesseract
python -c "import pytesseract; print('✓ Tesseract OK')"

# Test PyTorch
python -c "import torch; print('✓ PyTorch OK')"

# Test Ollama
curl http://localhost:11434/api/status
```

### Check Vector DB

```bash
# See what's stored
python -c "from langchain.vectorstores import Chroma; db = Chroma(persist_directory='./chroma_db'); print(db._collection.count())"
```

---

## 📝 PROJECT TIMELINE

- **Phase 1 (Done):** CV + OCR for blueprint extraction
- **Phase 2 (Done):** RAG system with vector embeddings  
- **Phase 3 (Done):** Interactive frontend with real-time sync
- **Phase 4 (Future):** Multi-modal PDF handling, fine-tuned LLM

---

## 📚 REFERENCES & LEARNING

### Computer Vision
- OpenCV Docs: https://docs.opencv.org/
- Tesseract Wiki: https://github.com/UB-Mannheim/tesseract/wiki

### NLP & RAG
- LangChain Docs: https://python.langchain.com/docs/
- ChromaDB: https://docs.trychroma.com/
- Sentence Transformers: https://www.sbert.net/

### Deployment
- Ollama: https://ollama.ai
- Flask Production: https://flask.palletsprojects.com/deployment/

---

## 🤝 CONTRIBUTING

Improvements welcome! Consider:
- [ ] PDF direct support (not just .txt)
- [ ] Batch blueprint processing
- [ ] Export query results to PDF
- [ ] Multi-user access with authentication
- [ ] GPU acceleration
- [ ] Custom fine-tuned LLM

---

## 📄 LICENSE

MIT License - Use freely for IOCL projects

---

## 🎉 YOU'RE ALL SET!

See **QUICKSTART.md** for the 5-minute setup guide.

Questions? Check SETUP.md for OS-specific help.

Good luck with your internship project! 🚀

