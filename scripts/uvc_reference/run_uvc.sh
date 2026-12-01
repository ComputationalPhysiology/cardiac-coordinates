#!/usr/bin/env bash
# Run Cobiveco's @uvc (Octave, container cardiac-octave) on the inputs of export_inputs.py.
#
#   run_uvc.sh OUT
#
# OUT holds heart.vtu and heart_for_UVC.vtp; the result is OUT/result/result.vtu (point data tv,
# tm, ab, rt, rtSin, rtCos) and the Octave output OUT/octave.log. OUT must be a folder both this
# container and cardiac-octave see (under /home/paper). The inputs are first rewritten
# uncompressed (VTK 9.1 in the Octave image cannot read compressed files): in place, so they are
# the files that were run. UNCOMPRESS_VTK is the path of environment/octave/uncompress_vtk.py of
# the paper repository (default: its place in the paper container).
set -euo pipefail

out=$(realpath "${1:?usage: run_uvc.sh OUT}")
uncompress=${UNCOMPRESS_VTK:-/home/paper/environment/octave/uncompress_vtk.py}
container=${OCTAVE_CONTAINER:-cardiac-octave}

mkdir -p "$out/result"
(cd "$out" && python3 -I "$uncompress" heart.vtu heart_for_UVC.vtp)
docker exec -w "$out" "$container" octave-cli --eval \
  "run('/opt/uvc-octave/setup_paths.m'); c = uvc(struct('inPrefix','heart_for_UVC','outPrefix','result/','exportLevel',1,'verbose',false)); c.computeAll;" \
  2>&1 | tee "$out/octave.log"
test -s "$out/result/result.vtu"
