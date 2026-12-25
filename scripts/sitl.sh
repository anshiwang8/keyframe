#!/bin/bash
# ArduPilot's own simulator with a camera gimbal, for drone_sim.py. Linux or WSL; stop with Ctrl-C.
#
#     bash scripts/sitl.sh [wind, m/s] [turbulence, 0 to 1]
#
# Downloads the official build of ArduCopter (GPLv3) and its default parameters once.
# Port 5760 is for the tool, 5762 for the pilot.
set -e
VERSION=Copter-4.7.3
D="${SITL_DIR:-$HOME/keyframe-sitl}"
mkdir -p "$D/run"
cd "$D/run"
if [ ! -x ../arducopter ]; then
  curl -sSfL -o ../arducopter https://firmware.ardupilot.org/Copter/stable/SITL_x86_64_linux_gnu/arducopter
  chmod +x ../arducopter
fi
if [ ! -f ../copter.parm ]; then
  curl -sSfL -o ../copter.parm "https://raw.githubusercontent.com/ArduPilot/ardupilot/$VERSION/Tools/autotest/default_params/copter.parm"
fi
cat > ../gimbal.parm <<EOF
MNT1_TYPE 1
MNT1_PITCH_MIN -90
MNT1_PITCH_MAX 20
MNT1_DEFLT_MODE 2
SERVO10_FUNCTION 7
SIM_WIND_SPD ${1:-0}
SIM_WIND_DIR 60
SIM_WIND_TURB ${2:-0}
FS_GCS_ENABLE 0
EOF
rm -f eeprom.bin
# Not with exec: it restarts itself once and would end the shell's session.
"$D/arducopter" --model + --speedup 1 --defaults "$D/copter.parm,$D/gimbal.parm" \
  --home 47.0,8.0,400,0 -I0 --serial0 tcp:0 < /dev/null
