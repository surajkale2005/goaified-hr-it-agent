# Setup Guide — NEXUS HR & IT (Phase 1)

Follow these step-by-step instructions to set up and run **NEXUS HR & IT** locally on macOS, Linux, or Windows.

---

## 1. Prerequisites

- **Python 3.11** installed on your system.
- **Git** installed for version control.

Verify your Python version:
```bash
python3.11 --version
```

---

## 2. Create a Virtual Environment

A virtual environment isolates project packages so they do not conflict with other Python projects on your machine.

**macOS / Linux:**
```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

---

## 3. Install Dependencies

With your virtual environment activated:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 4. Configure Environment Variables

Copy the example environment file:
```bash
cp .env.example .env
```

Default Phase 1 values in `.env.example`:
- `APP_NAME="NEXUS HR & IT"`
- `APP_TAGLINE="Intelligent Employee Support, Powered by AI."`
- `APP_VERSION="0.1.0"`
- `APP_ENV="development"`
- `LOG_LEVEL="INFO"`

> **Important:** Do **not** add real API keys unless you are testing future integrations, and **never** commit `.env` to Git. Phase 1 runs completely without an LLM API key.

---

## 5. Run the Application

```bash
streamlit run app.py
```

Open the URL displayed in your terminal (usually `http://localhost:8501`).

---

## 6. Run Automated Tests

```bash
pytest
```

All Phase 1 tests validate configuration loading, missing environment variable handling, project package imports, sample policy files, and application health checks.
