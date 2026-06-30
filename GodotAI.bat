@echo off
title Asistente de IA de Unity
color 0B

cd /d C:\proyectos\GodotAssistant

tasklist /FI "IMAGENAME eq ollama.exe" | find /I "ollama.exe" >nul || start "" ollama serve

echo Iniciando Godot AI...

python godot_rag.py

pause