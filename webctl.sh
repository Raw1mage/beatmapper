#!/bin/bash

# Configuration
PROJECT_DIR="/home/pkcs12/projects/beatmapper"
PID_FILE="$PROJECT_DIR/server.pid"
LOG_FILE="$PROJECT_DIR/server.log"
PYTHON="$PROJECT_DIR/venv/bin/python"
SCRIPT="$PROJECT_DIR/beatmapper_server.py"

cd "$PROJECT_DIR" || exit 1

running() {
    if [ -f "$PID_FILE" ]; then
        pid=$(cat "$PID_FILE")
        if ps -p "$pid" > /dev/null 2>&1; then
            return 0
        fi
    fi
    return 1
}

start() {
    if running; then
        echo "Server is already running (PID: $(cat "$PID_FILE"))"
        exit 1
    fi

    echo "Starting The Smart Beat Mapper server..."
    nohup "$PYTHON" -u "$SCRIPT" > "$LOG_FILE" 2>&1 &
    echo $! > "$PID_FILE"
    echo "Server started with PID $(cat "$PID_FILE")"
    echo "Logs are being written to $LOG_FILE"
}

stop() {
    if ! running; then
        echo "Server is not running"
        [ -f "$PID_FILE" ] && rm "$PID_FILE"
        return
    fi

    pid=$(cat "$PID_FILE")
    echo "Stopping server (PID: $pid)..."
    kill "$pid"
    
    # Wait for process to exit
    while ps -p "$pid" > /dev/null 2>&1; do
        sleep 0.5
    done
    
    rm "$PID_FILE"
    echo "Server stopped"
}

status() {
    if running; then
        echo "Server is running (PID: $(cat "$PID_FILE"))"
        echo "Port: 1226"
    else
        echo "Server is not running"
    fi
}

logs() {
    echo "Tailing log file: $LOG_FILE"
    tail -f "$LOG_FILE"
}

case "$1" in
    start)
        start
        ;;
    stop)
        stop
        ;;
    restart)
        stop
        start
        ;;
    status)
        status
        ;;
    logs)
        logs
        ;;
    *)
        echo "Usage: $0 {start|stop|restart|status|logs}"
        exit 1
        ;;
esac
