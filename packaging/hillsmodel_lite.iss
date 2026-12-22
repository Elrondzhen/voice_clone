; Hillsmodel 安装包脚本 —— 原生小窗口 Lite 版（Tkinter，无浏览器）
; 编译：ISCC.exe hillsmodel_lite.iss

[Setup]
AppName=Hillsmodel
AppId=HillsmodelNative
AppVersion=1.3
AppPublisher=Hillsmodel
DefaultDirName={localappdata}\HillsmodelNative
DefaultGroupName=Hillsmodel
UninstallDisplayIcon={app}\HillsmodelNative.exe
UninstallDisplayName=Hillsmodel 实时变声器（小窗口 Lite 版）
OutputDir=..\installer
OutputBaseFilename=HillsmodelSetup-1.3-Lite
SetupIconFile=..\assets\hillsmodel.ico
Compression=lzma2/fast
SolidCompression=yes
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
WizardStyle=modern
DisableProgramGroupPage=yes
DisableWelcomePage=no
CloseApplications=no

[Languages]
Name: "chs"; MessagesFile: "compiler:Languages\ChineseSimplified.isl"

[Files]
Source: "..\dist-lite\HillsmodelNative\*"; DestDir: "{app}"; Excludes: "voice_library\*,output_app\*,voice\*,*.log,*.wav,*.mp3,*.npy"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autodesktop}\Hillsmodel"; Filename: "{app}\HillsmodelNative.exe"; WorkingDir: "{app}"; IconFilename: "{app}\assets\hillsmodel.ico"; Comment: "Hillsmodel 实时变声器（小窗口 Lite 版）"
Name: "{group}\Hillsmodel"; Filename: "{app}\HillsmodelNative.exe"; WorkingDir: "{app}"; IconFilename: "{app}\assets\hillsmodel.ico"
Name: "{group}\卸载 Hillsmodel"; Filename: "{uninstallexe}"

[Run]
Filename: "{app}\HillsmodelNative.exe"; WorkingDir: "{app}"; Description: "立即启动 Hillsmodel"; Flags: postinstall nowait skipifsilent

[UninstallDelete]
; 只清理运行时临时转换结果；音色库 voice_library 不在安装日志里，卸载后保留
Type: filesandordirs; Name: "{app}\output_app"
