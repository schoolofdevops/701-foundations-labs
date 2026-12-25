#!/bin/sh
# Restore point for module 4: puts the finished loop and top-p in place so module 5 can start.
# Run from the labs folder:  sh m4/restore.sh
# Your own files are copied to m4/mine/ first, so nothing is lost.
# Module 4 also uses your attention from module 3. If that is not finished, run  sh m3/restore.sh  first.
set -e
mkdir -p m4/mine
cp inferlab/loop.py m4/mine/loop.py
cp inferlab/sampling.py m4/mine/sampling.py
cp m4/optional.py m4/mine/optional.py
echo "saved your current files to m4/mine/"
cp m4/solution/loop.py inferlab/loop.py
cp m4/solution/sampling.py inferlab/sampling.py
cp m4/solution/optional.py m4/optional.py
echo "restored: inferlab/loop.py, inferlab/sampling.py and m4/optional.py are the finished module 4 files"
