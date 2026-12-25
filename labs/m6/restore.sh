#!/bin/sh
# Restore point for module 6: puts the finished variants file in place so module 7 can start.
# Run from the labs folder:  sh m6/restore.sh
# Your own file is copied to m6/mine/ first, so nothing is lost.
set -e
mkdir -p m6/mine
cp inferlab/variants.py m6/mine/variants.py
echo "saved your current file to m6/mine/"
cp m6/solution/variants.py inferlab/variants.py
echo "restored: inferlab/variants.py is the finished module 6 file"
