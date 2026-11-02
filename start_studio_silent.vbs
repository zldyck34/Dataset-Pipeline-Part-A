Set WshShell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
currentDir = fso.GetParentFolderName(WScript.ScriptFullName)
WshShell.CurrentDirectory = currentDir
WshShell.Run "cmd /c .venv\Scripts\python.exe scripts\serve_studio.py", 0, False
WScript.Sleep 4000
WshShell.Run "http://127.0.0.1:8765/player.html"
