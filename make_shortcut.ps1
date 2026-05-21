$WshShell = New-Object -ComObject WScript.Shell
$DesktopPath = [System.Environment]::GetFolderPath('Desktop')
$ShortcutPath = [System.IO.Path]::Combine($DesktopPath, 'STT 위스퍼.lnk')

$Shortcut = $WshShell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = 'C:\Users\user\AppData\Local\Programs\Python\Python311\pythonw.exe'
$Shortcut.Arguments = '"c:\Users\user\Desktop\개인\stt 위스퍼\main.py"'
$Shortcut.WorkingDirectory = 'c:\Users\user\Desktop\개인\stt 위스퍼'

$IconPath = 'C:\Users\user\AppData\Local\Programs\Python\Python311\DLLs\py.ico'
if (Test-Path $IconPath) {
    $Shortcut.IconLocation = $IconPath
}

$Shortcut.Save()
Write-Host "바탕화면에 'STT 위스퍼' 바로가기가 생성되었습니다!"
