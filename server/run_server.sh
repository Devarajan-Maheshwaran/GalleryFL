#!/bin/bash
cd "$(dirname "$0")"
echo "========================================="
echo "FGT - Federated Gallery Tags Server"
echo "========================================="

if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv || { echo "ERROR: Could not create the Python environment." >&2; exit 1; }
fi
source venv/bin/activate || { echo "ERROR: Could not activate the Python environment." >&2; exit 1; }

echo "Installing requirements..."
if ! python -m pip install --disable-pip-version-check -r requirements.txt; then
    echo "ERROR: Dependency installation failed; the server was not started." >&2
    exit 1
fi

echo ""
echo "Server will be available on LAN IP:"
hostname -I 2>/dev/null || ip route get 1 2>/dev/null | awk '{print $7}' || python3 -c "import socket; s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(('8.8.8.8', 80)); print(s.getsockname()[0]); s.close()"

echo ""
echo "Starting Dashboard in browser..."
if command -v xdg-open > /dev/null; then
  xdg-open http://localhost:8000/dashboard/ &
elif command -v open > /dev/null; then
  open http://localhost:8000/dashboard/ &
fi

echo "Starting Uvicorn..."
export FGT_PERSIST_CONFIG=1
python run_server.py
