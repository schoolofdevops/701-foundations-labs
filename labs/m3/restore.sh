#!/bin/sh
# Restore point for module 3: puts the finished attention in place so module 4 can start.
# Run from the labs folder:  sh m3/restore.sh
# Your own files are copied to m3/mine/ first, so nothing is lost.
set -e
mkdir -p m3/mine
cp inferlab/attention.py m3/mine/attention.py
cp m3/optional_block.py m3/mine/optional_block.py
echo "saved your current files to m3/mine/"
cp m3/solution/attention.py inferlab/attention.py
cp m3/solution/optional_block.py m3/optional_block.py
echo "restored: inferlab/attention.py and m3/optional_block.py are the finished module 3 files"
