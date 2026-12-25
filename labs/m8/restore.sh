#!/bin/sh
# Restore point for module 8: puts the finished capacity worksheet file in place.
# Run from the labs folder:  sh m8/restore.sh
# Your own file is copied to m8/mine/ first, so nothing is lost.
set -e
mkdir -p m8/mine
cp inferlab/capacity.py m8/mine/capacity.py
echo "saved your current file to m8/mine/"
cp m8/solution/capacity.py inferlab/capacity.py
echo "restored: inferlab/capacity.py is the finished module 8 file"
