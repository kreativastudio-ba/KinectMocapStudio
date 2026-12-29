; Inno Setup 6 Script for Kinect Mocap Studio (Windows x64)
; Bundles native KinectMocapStudio.exe launcher + precompiled kinect_bridge.dll + Studio Python app + Blender 5.3+ add-on.
; End users do NOT need Visual Studio, CMake, Git, or system Python.

#ifndef MyAppVersion
  #define MyAppVersion "3.1.2"
#endif

#define MyAppName "Kinect Mocap Studio"
#define MyAppPublisher "Kreativa Studio"
#define MyAppURL "https://github.com/kreativastudio-ba/KinectMocapStudio"
#define MyAppExeName "KinectMocapStudio.exe"

[Setup]
AppId={{8E9F4A2B-74C1-4D88-9F3B-4A6D2E8F1C50}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}/issues
AppUpdatesURL={#MyAppURL}/releases
DefaultDirName={autopf}\KinectMocapStudio
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist
OutputBaseFilename=KinectMocapStudio-Setup-v{#MyAppVersion}-win64
SetupIconFile=..\assets\kinect_mocap.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
UninstallDisplayName={#MyAppName}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes
ChangesEnvironment=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "blenderaddon"; Description: "Install Blender 5.3+ RAGE / GTA 6 Retargeting Add-on automatically"; GroupDescription: "Integrations:"

[Dirs]
Name: "{app}\takes"; Permissions: users-modify
Name: "{app}\models"; Permissions: users-modify
Name: "{app}\third_party"; Permissions: users-modify
Name: "{app}\native\bin"

[Files]
; Native Win64 Launcher EXE & Precompiled Kinect v2 C++ Bridge DLL
Source: "..\native\bin\KinectMocapStudio.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\native\bin\kinect_bridge.dll"; DestDir: "{app}\native\bin"; Flags: ignoreversion

; Studio Python Application & Compiled W3C DTCG Design Tokens
Source: "..\app\*.py"; DestDir: "{app}\app"; Flags: ignoreversion
Source: "..\app\ui\*.py"; DestDir: "{app}\app\ui"; Flags: ignoreversion
Source: "..\build\tokens.flat.json"; DestDir: "{app}\build"; Flags: ignoreversion
Source: "..\tokens\*.json"; DestDir: "{app}\tokens"; Flags: ignoreversion

; Blender 5.3+ Add-on
Source: "..\blender_addon\kinect_mocap_studio_blender.py"; DestDir: "{app}\blender_addon"; Flags: ignoreversion

; Assets & Icons (App icon + Official Lucide SVG Icon Pack)
Source: "..\assets\kinect_mocap.ico"; DestDir: "{app}\assets"; Flags: ignoreversion
Source: "..\assets\kinect_mocap.png"; DestDir: "{app}\assets"; Flags: ignoreversion
Source: "..\assets\icons\*.svg"; DestDir: "{app}\assets\icons"; Flags: ignoreversion
Source: "..\assets\icons\LICENSE-lucide.txt"; DestDir: "{app}\assets\icons"; Flags: ignoreversion

; Automated Runtime Bootstrapper & Docs
Source: "..\installer\install_runtime.ps1"; DestDir: "{app}\installer"; Flags: ignoreversion
Source: "..\launch_studio.bat"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\setup.ps1"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; IconFilename: "{app}\assets\kinect_mocap.ico"
Name: "{group}\{#MyAppName} (Debug Console)"; Filename: "{app}\{#MyAppExeName}"; Parameters: "--console"; WorkingDir: "{app}"; IconFilename: "{app}\assets\kinect_mocap.ico"
Name: "{group}\Repair or Update AI Runtime"; Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\installer\install_runtime.ps1"""; WorkingDir: "{app}"; IconFilename: "{app}\assets\kinect_mocap.ico"
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; IconFilename: "{app}\assets\kinect_mocap.ico"; Tasks: desktopicon

[Run]
; Copy Blender 5.3+ add-on silently if selected
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -Command ""$d = Join-Path $env:APPDATA 'Blender Foundation\Blender\5.3\scripts\addons'; New-Item -ItemType Directory -Force -Path $d | Out-Null; Copy-Item '{app}\blender_addon\kinect_mocap_studio_blender.py' (Join-Path $d 'kinect_mocap_studio_blender.py') -Force"""; Flags: runhidden waituntilterminated; Tasks: blenderaddon

; Run first-time Python 3.12 + RTX CUDA 13 AI runtime bootstrap (skipped automatically if /SILENT)
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\installer\install_runtime.ps1"""; WorkingDir: "{app}"; Description: "Install Python 3.12 + RTX CUDA 13 AI Runtime now (recommended on first install)"; Flags: postinstall waituntilterminated skipifsilent

; Launch Kinect Mocap Studio after setup
Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; Description: "Launch {#MyAppName}"; Flags: nowait postinstall skipifsilent

[Code]
function InitializeSetup(): Boolean;
begin
  Result := True;
end;
