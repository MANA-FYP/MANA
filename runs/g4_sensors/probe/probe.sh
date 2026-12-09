#!/bin/bash
source /opt/ros/jazzy/setup.bash
gz sim -s -r --headless-rendering /p/probe.sdf > /p/out/gz.log 2>&1 &
sleep 15
python3 /p/probe.py
kill %1
