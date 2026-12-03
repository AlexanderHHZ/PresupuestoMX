@echo off
cd /d "%~dp0"
echo Iniciando Presupuesto Inteligente MX...
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv
    if errorlevel 1 goto :error
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto :error
)
".venv\Scripts\python.exe" -m streamlit run app.py
if errorlevel 1 goto :error
goto :eof
:error
echo No fue posible iniciar. Instala Python 3.12 y revisa README.md.
pause
