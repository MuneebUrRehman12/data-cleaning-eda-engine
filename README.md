# Intelligent Data Cleaning and Automated EDA Engine

## Requirements
- Python 3.10 or newer (on Windows, tick "Add Python to PATH" while installing)
- Internet connection for the first install

## How to run
Open a terminal in this folder. Run the commands **one at a time**.

### Windows

```
python -m pip install -r requirements.txt
```

```
python -m streamlit run app.py
```

If `python` is not recognized, type `py` instead of `python`.

### macOS / Linux

```
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app opens at http://localhost:8501. If it asks for an email, press Enter.
Upload `messy_data.csv` to try it. Press Ctrl+C in the terminal to stop.

## Files

| cleaner.py | Cleaning engine  | Muneeb Ur Rehman |
| eda.py | Statistics and charts | Adan Shoukat |
| app.py | Streamlit interface | Aleesha Shabir |
