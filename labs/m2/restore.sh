#!/bin/sh
# Restore point for module 2: puts the finished tiny model in place so module 3 can start.
# Run from the labs folder:  sh m2/restore.sh
# Your own files are copied to m2/mine/ first, so nothing is lost.
set -e
mkdir -p m2/mine
cp inferlab/tinymodel.py m2/mine/tinymodel.py
cp m2/worksheet.json m2/mine/worksheet.json
echo "saved your current files to m2/mine/"
cp m2/solution/tinymodel.py inferlab/tinymodel.py
cp m2/solution/worksheet.solved.json m2/worksheet.json
echo "restored: inferlab/tinymodel.py and m2/worksheet.json are the finished module 2 files"
