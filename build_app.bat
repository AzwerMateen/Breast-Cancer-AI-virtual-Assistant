@echo off
echo Building MedAssistAI Windows App...
cd /d "E:\medical Assistant"
pyinstaller --noconfirm --windowed --name "MedAssistAI" ^
--add-data "assets;assets" ^
--add-data "models;models" ^
--add-data "data;data" ^
gui/main_gui.py
echo.
echo Build completed. Open: dist\MedAssistAI\MedAssistAI.exe
pause
