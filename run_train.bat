@echo off
cd /d "%~dp0"
set "YOLO_CONFIG_DIR=%~dp0.ultralytics_config"
set "PYTHONIOENCODING=utf-8"
python train_visdrone.py > train.log 2>&1
