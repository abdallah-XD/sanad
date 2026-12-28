# RAG Document Assistant — Windows Setup Script
# Run: powershell -ExecutionPolicy Bypass -File scripts\setup.ps1

Write-Host ""
Write-Host "============================================" -ForegroundColor Cyan
Write-Host "  RAG Document Assistant — Setup Script"
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""

# Check Python
Write-Host "[1/6] Checking Python..." -ForegroundColor Yellow
$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) {
    Write-Host "ERROR: Python is not installed. Install Python 3.11+ from python.org" -ForegroundColor Red
    exit 1
}
python --version
Write-Host ""

# Check Node
Write-Host "[2/6] Checking Node.js..." -ForegroundColor Yellow
$node = Get-Command node -ErrorAction SilentlyContinue
if (-not $node) {
    Write-Host "ERROR: Node.js is not installed. Install Node.js 20+ from nodejs.org" -ForegroundColor Red
    exit 1
}
node --version
Write-Host ""

# Backend setup
Write-Host "[3/6] Setting up Python virtual environment..." -ForegroundColor Yellow
Set-Location backend
if (-not (Test-Path ".venv")) {
    python -m venv .venv
}
.\.venv\Scripts\Activate.ps1
Write-Host "Installing Python dependencies..." -ForegroundColor Yellow
pip install -r requirements.txt
Set-Location ..
Write-Host ""

# Frontend setup
Write-Host "[4/6] Setting up frontend..." -ForegroundColor Yellow
Set-Location frontend
npm install
Set-Location ..
Write-Host ""

# Copy env
Write-Host "[5/6] Setting up configuration..." -ForegroundColor Yellow
if (-not (Test-Path "backend\.env")) {
    Copy-Item ".env.example" "backend\.env"
    Write-Host "Created backend\.env from .env.example"
} else {
    Write-Host "backend\.env already exists"
}
Write-Host ""

# Ollama models
Write-Host "[6/6] Checking Ollama models..." -ForegroundColor Yellow
$ollama = Get-Command ollama -ErrorAction SilentlyContinue
if ($ollama) {
    Write-Host "Pulling generation model: qwen2.5:1.5b-instruct"
    ollama pull qwen2.5:1.5b-instruct
    Write-Host "Pulling embedding model: nomic-embed-text"
    ollama pull nomic-embed-text
} else {
    Write-Host "WARNING: Ollama not found. Install from https://ollama.ai and run:" -ForegroundColor Yellow
    Write-Host "  ollama pull qwen2.5:1.5b-instruct" -ForegroundColor Gray
    Write-Host "  ollama pull nomic-embed-text" -ForegroundColor Gray
}

Write-Host ""
Write-Host "============================================" -ForegroundColor Green
Write-Host "  Setup complete!" -ForegroundColor Green
Write-Host "============================================" -ForegroundColor Green
Write-Host ""
Write-Host "To start the app:" -ForegroundColor Cyan
Write-Host "  1. Start Ollama:  ollama serve"
Write-Host "  2. Backend:       cd backend; .\.venv\Scripts\Activate.ps1; uvicorn app.main:app --reload"
Write-Host "  3. Frontend:      cd frontend; npm run dev"
Write-Host ""
