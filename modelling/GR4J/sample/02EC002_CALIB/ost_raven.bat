@echo off

copy 02EC002.rvh model\02EC002.rvh
copy 02EC002.rvp model\02EC002.rvp

cd model

Raven3.8.exe 02EC002 -o output\

cd ..