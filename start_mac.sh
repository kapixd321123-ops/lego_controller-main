#!/bin/bash
# Skrypt uruchamiający projekt YOLO Tracker na macOS

set -e  # zatrzymaj przy błędzie

echo "=== Uruchamianie projektu YOLO Tracker na macOS ==="

# Sprawdź, czy jesteśmy w głównym katalogu projektu
if [ ! -f "src/yolo_tracker.py" ]; then
    echo "❌ Błąd: Nie znaleziono pliku src/yolo_tracker.py."
    echo "Upewnij się, że skrypt jest uruchamiany w katalogu głównym projektu."
    exit 1
fi

# Sprawdź dostępność Python 3
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 nie jest zainstalowany. Zainstaluj go i spróbuj ponownie."
    exit 1
fi

# Tworzenie środowiska wirtualnego (jeśli nie istnieje)
if [ ! -d ".venv" ]; then
    echo "🔧 Tworzenie środowiska wirtualnego..."
    python3 -m venv .venv
else
    echo "✅ Środowisko wirtualne już istnieje."
fi

# Aktywacja środowiska
echo "🔧 Aktywacja środowiska..."
source .venv/bin/activate

# Aktualizacja pip
echo "🔧 Aktualizacja pip..."
pip install --upgrade pip

# Instalacja zależności
if [ -f "requirements.txt" ]; then
    echo "📦 Instalacja zależności z requirements.txt..."
    pip install -r requirements.txt
else
    echo "📦 Brak requirements.txt – instaluję podstawowe pakiety..."
    # Uwaga: używamy pynput zamiast keyboard (bo keyboard na macOS wymaga uprawnień i często nie działa)
    pip install ultralytics opencv-python bleak pynput coremltools
fi

# Sprawdź, czy model Core ML już istnieje
if [ ! -d "yolo11n_coreml_model" ]; then
    echo "📥 Eksportowanie modelu YOLO do formatu Core ML..."
    python -c "from ultralytics import YOLO; YOLO('yolo11n.pt').export(format='coreml')"
else
    echo "✅ Model Core ML już istnieje."
fi

# Jeśli w pliku yolo_tracker.py jest ustawione OpenVINO, podmieniamy na Core ML
if grep -q "YOLO_MODEL.*openvino" src/yolo_tracker.py; then
    echo "🔄 Dostosowuję plik yolo_tracker.py do korzystania z Core ML..."
    # Tworzymy kopię zapasową przed zmianą
    cp src/yolo_tracker.py src/yolo_tracker.py.backup
    sed -i '' 's/YOLO_MODEL = "yolo11n_openvino_model"/YOLO_MODEL = "yolo11n_coreml_model"/' src/yolo_tracker.py
    echo "✓ Zmieniono na Core ML (kopia zapasowa: src/yolo_tracker.py.backup)"
fi

# Uruchomienie programu
echo ""
echo "🎬 Uruchamianie yolo_tracker.py..."
python src/yolo_tracker.py

# Po zakończeniu (opcjonalnie dezaktywacja)
deactivate