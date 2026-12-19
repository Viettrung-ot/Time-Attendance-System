# Face attendance system - task runner for the Raspberry Pi.
# Usage: make <target> [VAR=value]   (make help lists everything)

SHELL   := /bin/bash
PYTHON  ?= python3.11
VENV    := .venv
PY      := $(VENV)/bin/python
SERVICE := face-attendance
DB      := data/attendance.sqlite3
TODAY   := $(shell date +%Y%m%d)

# monitor / analyze / export parameters
LABEL    ?= run
INTERVAL ?= 2
DURATION ?= 0
LOG      ?=
CSV      ?=
FROM     ?=
TO       ?=
PERSON   ?=
EVENTS   ?=
OUT      ?=

.DEFAULT_GOAL := help
.PHONY: help setup test run install-service start stop restart status logs \
        monitor analyze export archive-logs check-db clean

help: ## List targets
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*## "}; {printf "  \033[1m%-16s\033[0m %s\n", $$1, $$2}'

# ---------------------------------------------------------------- setup / dev
setup: ## Create .venv, install requirements, patch picamera2, fetch landmark model
	test -d $(VENV) || $(PYTHON) -m venv $(VENV)
	$(PY) -m pip install -r requirements.txt
	$(PY) tools/patch_picamera2_headless.py
	$(PY) tools/download_face_landmarker.py

test: ## Run the unit test suite
	$(PY) -m unittest discover -s tests

run: ## Run the app in the foreground (refuses while the service holds the camera)
	@if systemctl is-active --quiet $(SERVICE); then \
		echo "Service $(SERVICE) is running and owns the camera/port: 'make stop' first."; exit 1; fi
	$(PY) app.py

# ---------------------------------------------------------------- systemd service
install-service: ## Install + enable the systemd unit and the journald size cap (sudo)
	sudo cp deploy/face-attendance.service /etc/systemd/system/
	sudo mkdir -p /etc/systemd/journald.conf.d
	sudo cp deploy/journald-face-attendance.conf /etc/systemd/journald.conf.d/50-face-attendance.conf
	sudo systemctl daemon-reload
	sudo systemctl restart systemd-journald
	sudo systemctl enable --now $(SERVICE)

start: ## Start the service
	sudo systemctl start $(SERVICE)

stop: ## Stop the service
	sudo systemctl stop $(SERVICE)

restart: ## Restart the service (e.g. after git pull)
	sudo systemctl restart $(SERVICE)

status: ## Service state, start time and restart count
	@systemctl show $(SERVICE) -p ActiveState -p ActiveEnterTimestamp -p NRestarts -p MainPID

logs: ## Follow the service journal
	journalctl -u $(SERVICE) -f

# ---------------------------------------------------------------- measurement (Plan 8.4)
monitor: ## Sample CPU/RAM/temperature to CSV: LABEL=.. INTERVAL=2 DURATION=0 (0 = until Ctrl+C)
	$(PY) tools/resource_monitor.py --label $(LABEL) --interval $(INTERVAL) --duration $(DURATION)

analyze: ## Summarize a biometric JSONL log: LOG=path (default latest), CSV=dir (optional tables)
	$(PY) tools/analyze_biometric_log.py $(LOG) $(if $(CSV),--csv $(CSV))

archive-logs: ## Copy JSONL/CSV logs to logs/measurements/<today>/ (the pruner never deletes them there)
	mkdir -p logs/measurements/$(TODAY)
	shopt -s nullglob; files=(logs/biometric_*.jsonl logs/resources_*.csv logs/esp32_time_*.csv); \
		if [ $${#files[@]} -eq 0 ]; then echo "nothing to archive"; \
		else cp -p -u "$${files[@]}" logs/measurements/$(TODAY)/ && echo "copied $${#files[@]} file(s) -> logs/measurements/$(TODAY)/"; fi

# ---------------------------------------------------------------- data
export: ## Attendance report to Excel: FROM=YYYY-MM-DD TO=YYYY-MM-DD PERSON=.. EVENTS=1 OUT=file.xlsx
	$(PY) tools/export_excel.py $(if $(FROM),--from $(FROM)) $(if $(TO),--to $(TO)) \
		$(if $(PERSON),--person $(PERSON)) $(if $(EVENTS),--events) $(if $(OUT),--out $(OUT))

check-db: ## Read-only SQLite integrity check and row counts
	@$(PY) -c "import sqlite3; c = sqlite3.connect('file:$(DB)?mode=ro', uri=True); \
print('integrity:', c.execute('pragma integrity_check').fetchone()[0]); \
[print(f'{t}: {c.execute(f\"select count(*) from {t}\").fetchone()[0]} rows') \
 for t in ('persons', 'fingerprint_mappings', 'attendance_records', 'fingerprint_events')]"

clean: ## Remove Python bytecode caches
	find . -path ./$(VENV) -prune -o -name __pycache__ -type d -print -exec rm -rf {} +
