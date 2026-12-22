; Hillsmodel 安装包脚本（Inno Setup 7）
; 编译：ISCC.exe hillsmodel_web.iss
; 默认装到用户目录（免 UAC，且 app 需在自身目录写音色库/临时文件）

[Setup]
AppName=Hillsmodel
AppVersion=1.2
AppPublisher=Hillsmodel
DefaultDirName={localappdata}\Hillsmodel
DefaultGroupName=Hillsmodel Web
UninstallDisplayIcon={app}\Hillsmodel.exe
UninstallDisplayName=Hillsmodel 实时变声器
OutputDir=..\installer
OutputBaseFilename=HillsmodelSetup-1.2-Web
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
Source: "..\dist\Hillsmodel\*"; DestDir: "{app}"; Excludes: "voice_library\*,output_app\*,voice\*,*.log,*.wav,*.mp3,*.npy"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autodesktop}\Hillsmodel Web"; Filename: "{app}\Hillsmodel.exe"; WorkingDir: "{app}"; IconFilename: "{app}\assets\hillsmodel.ico"; Comment: "Hillsmodel 实时变声器"
Name: "{group}\Hillsmodel Web"; Filename: "{app}\Hillsmodel.exe"; WorkingDir: "{app}"; IconFilename: "{app}\assets\hillsmodel.ico"
Name: "{group}\卸载 Hillsmodel"; Filename: "{uninstallexe}"

[Run]
Filename: "{app}\Hillsmodel.exe"; WorkingDir: "{app}"; Description: "立即启动 Hillsmodel"; Flags: postinstall nowait skipifsilent

[UninstallDelete]
; 只清理运行时临时转换结果；音色库 voice_library 不在安装日志里，卸载后保留
Type: filesandordirs; Name: "{app}\output_app"
