# Nightly Planner

A personal productivity app that helps you plan your next day with personalized learning, exercise, and time management.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Create a `.env` file with your Anthropic API key:
   ```
   ANTHROPIC_API_KEY=your_api_key_here
   ```

3. Run the application:
   ```bash
   python main.py
   ```
   
   Or use:
   ```bash
   python -m uvicorn main:app --reload
   ```

4. Open your browser to `http://localhost:8000`

## Troubleshooting

If you get a "Fatal error in launcher" when using `uvicorn` directly, use `python -m uvicorn` instead, or simply run `python main.py`.
