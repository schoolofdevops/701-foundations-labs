#!/bin/sh
# Restore point for module 5: puts the finished cache in place so module 6 can start.
# Run from the labs folder:  sh m5/restore.sh
# Your own file is copied to m5/mine/ first, so nothing is lost.
# Module 5 also uses your attention (module 3) and your loop (module 4). If those are not finished, run  sh m3/restore.sh  and  sh m4/restore.sh  first.
set -e
mkdir -p m5/mine
cp inferlab/kvcache.py m5/mine/kvcache.py
echo "saved your current file to m5/mine/"
cp m5/solution/kvcache.py inferlab/kvcache.py
echo "restored: inferlab/kvcache.py is the finished module 5 file"
