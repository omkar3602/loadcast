#!/bin/bash
# Daily forecast, off unless you turn it on. Once a day macOS starts one Airflow run, which ends when the work is done,
# so nothing stays in memory in between.
#   schedule.sh on [HH:MM]   start daily forecasts (default 17:30)     schedule.sh off      stop them
#   schedule.sh status       is it on, and how did the last run go   schedule.sh run      run once, now
#   schedule.sh show [HH:MM] print what "on" would install
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=com.loadcast.daily; PLIST="$HOME/Library/LaunchAgents/$NAME.plist"; LOG="$PWD/.local/daily.log"

plist() {
  local at=${1:-17:30}
  [[ $at =~ ^([01][0-9]|2[0-3]):[0-5][0-9]$ ]] || { echo "time must look like 17:30" >&2; exit 1; }
  cat <<XML
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$NAME</string>
  <key>ProgramArguments</key><array><string>/bin/bash</string><string>$PWD/scripts/schedule.sh</string><string>run</string></array>
  <key>StartCalendarInterval</key><dict><key>Hour</key><integer>$((10#${at%:*}))</integer><key>Minute</key><integer>$((10#${at#*:}))</integer></dict>
  <key>StandardOutPath</key><string>$LOG</string><key>StandardErrorPath</key><string>$LOG</string>
</dict></plist>
XML
}

case "${1:-}" in
  run)
    echo "$(date '+%F %T') started"
    WAS_UP=1; ../gridwatch/scripts/db.sh psql -d gridwatch -c 'select 1' >/dev/null 2>&1 || { WAS_UP=0; ../gridwatch/scripts/db.sh start >/dev/null; }
    DAG=loadcast_daily
    RESULT=ok; ./orchestration/airflow.sh dags test "$DAG" >"$PWD/.local/last_run.log" 2>&1 || RESULT=failed
    # "dags test" can exit 0 after a failed task, so ask the log too
    grep -qE "new_state=failed|Marking run .* failed" .local/last_run.log && RESULT=failed
    [ $WAS_UP = 1 ] || ../gridwatch/scripts/db.sh stop >/dev/null
    echo "$(date '+%F %T') $DAG $RESULT" | tee -a .local/runs.txt
    [ $RESULT = ok ] ;;
  show) plist "${2:-}" ;;
  on)   mkdir -p .local "$(dirname "$PLIST")"; plist "${2:-}" > "$PLIST"
        launchctl bootout "gui/$(id -u)/$NAME" 2>/dev/null || true
        launchctl bootstrap "gui/$(id -u)" "$PLIST"; echo "on, daily at ${2:-17:30}" ;;
  off)  launchctl bootout "gui/$(id -u)/$NAME" 2>/dev/null || true; rm -f "$PLIST"; echo off ;;
  status) [ -f "$PLIST" ] && echo on || echo off; tail -1 .local/runs.txt 2>/dev/null || echo "no runs yet" ;;
  *) sed -n 2,7p "$0"; exit 1 ;;
esac
