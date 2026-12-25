#!/bin/sh
# Restore point for module 7: puts the finished roofline file in place so module 8 can start.
# Run from the labs folder:  sh m7/restore.sh
# Your own file is copied to m7/mine/ first, so nothing is lost.
set -e
mkdir -p m7/mine
cp inferlab/roofline.py m7/mine/roofline.py
echo "saved your current file to m7/mine/"
cp m7/solution/roofline.py inferlab/roofline.py
echo "restored: inferlab/roofline.py is the finished module 7 file"
