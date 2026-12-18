#ifndef AppVersion
  #define AppVersion "0.4.1-r3"
#endif
#ifndef StageDir
  #define StageDir "stage"
#endif
#ifndef OutputDir
  #define OutputDir "dist"
#endif
#ifndef OutputBaseFilename
  #define OutputBaseFilename "Strata-DeepSeek-V4.1-Flash-" + AppVersion + "-win64-setup"
#endif

[Setup]
AppId={{8D4F6A2E-9C1B-4E7A-B53D-1214F41A9001}
AppName=Strata DeepSeek V4.1 Flash
AppVersion={#AppVersion}
AppPublisher=Strata DeepSeek Contributors
AppPublisherURL=https://github.com/yhfgyyf/strata-deepseek-v4.1-flash
AppSupportURL=https://github.com/yhfgyyf/strata-deepseek-v4.1-flash/issues
DefaultDirName={autopf}\Strata-DeepSeek-V4.1-Flash
DefaultGroupName=Strata DeepSeek V4.1 Flash
AllowNoIcons=yes
LicenseFile={#StageDir}\LICENSE
OutputDir={#OutputDir}
OutputBaseFilename={#OutputBaseFilename}
SetupIconFile={#StageDir}\strata.ico
UninstallDisplayIcon={app}\strata.ico
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
DisableProgramGroupPage=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "{#StageDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Strata DeepSeek V4.1 Flash"; Filename: "{app}\python\pythonw.exe"; Parameters: """{app}\packaging\windows\launch_gui.py"" gui"; WorkingDir: "{app}"; IconFilename: "{app}\strata.ico"; Comment: "Launch Strata GUI to manage DeepSeek-V4.1-Flash and auto-download models"
Name: "{group}\Strata DeepSeek CLI"; Filename: "{app}\Strata-GUI.bat"; WorkingDir: "{app}"; IconFilename: "{app}\strata.ico"
Name: "{group}\{cm:UninstallProgram,Strata DeepSeek V4.1 Flash}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Strata DeepSeek V4.1 Flash"; Filename: "{app}\python\pythonw.exe"; Parameters: """{app}\packaging\windows\launch_gui.py"" gui"; WorkingDir: "{app}"; IconFilename: "{app}\strata.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\python\pythonw.exe"; Parameters: """{app}\packaging\windows\launch_gui.py"" gui"; WorkingDir: "{app}"; Description: "Launch Strata DeepSeek Manager GUI"; Flags: nowait postinstall skipifsilent
