@echo off
@TITLE SAVE BEST SOLUTION
echo saving input files for the best solution found...

IF NOT EXIST best mkdir best

robocopy model\input best\input /E
copy model\Raven3.8.exe  best\Raven3.8.exe
copy model\02EC002.bat  best\02EC002.bat
copy model\02EC002.rvi  best\02EC002.rvi
copy model\02EC002.rvh  best\02EC002.rvh
copy model\02EC002.rvt  best\02EC002.rvt
copy model\02EC002.rvc  best\02EC002.rvc
copy model\02EC002.rvp  best\02EC002.rvp
copy model\output\02EC002_Diagnostics.csv best\02EC002_Diagnostics.csv
REM copy model\output\02EC002_Hydrographs.csv best\02EC002_Hydrographs.csv