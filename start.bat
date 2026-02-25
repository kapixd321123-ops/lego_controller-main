@echo on
cd /d C:\Users\KacperKro\lego_controller-main
call .venv\Scripts\activate.bat
python src\yolo_tracker.py
pause