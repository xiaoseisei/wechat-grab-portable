@echo off
title WeChat Grab v4
cd /d "%~dp0"
echo Starting WeChat Grab in background...
start "" ".\python-env\pythonw.exe" main.py
