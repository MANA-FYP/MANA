#!/bin/bash
# The game page's Restart button: game_node leaves RESTART in ~/sim/game_out/game (its /ws/out);
# this restarts the live game with the same scripts as a manual restart. Run in tmux mana_restart.
F=~/sim/game_out/game/RESTART
while true; do
  if [ -f "$F" ]; then
    rm -f "$F"
    echo "$(date '+%F %T') restart asked from the page"
    bash ~/sim/scripts/b15g_stop.sh
    bash ~/sim/scripts/b15g_start.sh
    sleep 30  # one restart at a time: a second click while it comes up is dropped
    rm -f "$F"
  fi
  sleep 2
done
