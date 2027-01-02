using System;
using System.IO;
using System.Diagnostics;
using System.Drawing;
using System.Windows.Forms;
using System.Text;
class PilotStart {
 static string root=AppDomain.CurrentDomain.BaseDirectory;
 static string cpu=Path.Combine(root,"runtime","cpu"),gpu=Path.Combine(root,"runtime","gpu");
 static string support=Path.Combine(root,"support");
 static string preference=Path.Combine(root,"launcher-mode.txt");
 static string Q(string s){return "\""+s.Replace("\"","\\\"")+"\"";}
 static ProcessStartInfo Python(string rt,string mode,string args,bool console,bool redirect){
  var p=new ProcessStartInfo(Path.Combine(rt,console?"python.exe":"pythonw.exe"),args);
  p.WorkingDirectory=Path.Combine(root,"app");
  p.UseShellExecute=false;p.CreateNoWindow=redirect;p.RedirectStandardError=redirect;p.RedirectStandardOutput=redirect;
  p.EnvironmentVariables["PYTHONHOME"]=rt;p.EnvironmentVariables["PYTHONNOUSERSITE"]="1";p.EnvironmentVariables["PYTHONDONTWRITEBYTECODE"]="1";p.EnvironmentVariables.Remove("PYTHONPATH");
  p.EnvironmentVariables["HOK_COMPUTE_MODE"]=mode;
  p.EnvironmentVariables["YOLO_CONFIG_DIR"]=Path.Combine(root,"app","runtime-config","ultralytics");
  if(mode=="cpu")p.EnvironmentVariables["CUDA_VISIBLE_DEVICES"]="-1";
  return p;
 }
 static bool PrepareVc(string rt,string systemDir,out string message){
  const string doc="https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist";
  message="";
  // Do not distribute Microsoft runtime DLLs. A compatible official Microsoft
  // redistributable installed on this computer supplies the binaries.
  foreach(string name in new string[]{"vcruntime140.dll","vcruntime140_1.dll","msvcp140.dll"}){
   string dll=Path.Combine(systemDir,name);
   if(!File.Exists(dll)){message="需要微软 Visual C++ x64 运行库。请从微软官网安装或更新后重试：\n"+doc;return false;}
   var ver=FileVersionInfo.GetVersionInfo(dll);
   if(ver.FileMajorPart!=14 || ver.FileMinorPart<51 || !(ver.CompanyName??"").Contains("Microsoft")){
    message="微软 Visual C++ x64 运行库版本过低或来源无法确认。请从微软官网更新后重试：\n"+doc;return false;
   }
  }
  try{
   // Delvewheel-linked extensions reference exact filenames; create only the
   // aliases that this package requires from the user's official system copy.
   foreach(string lib in new string[]{"numpy.libs","onnx.libs","ml_dtypes.libs"}){
    string folder=Path.Combine(rt,"Lib","site-packages",lib);
    if(!Directory.Exists(folder))continue;
    string target=Path.Combine(folder,"msvcp140-a4c2229bdc2a2a630acdc095b4d86008.dll");
    if(!File.Exists(target))File.Copy(Path.Combine(systemDir,"msvcp140.dll"),target,false);
   }
   return true;
  }catch(Exception e){message="无法准备本目录中的运行库兼容文件。请在可写的位置解压完整软件包："+e.Message;return false;}
 }
 static bool Probe(string rt,string mode,out string message){
  message="";
  if(!File.Exists(Path.Combine(rt,"python.exe"))){message=mode=="gpu"?"此便携包的 GPU 增强组件未安装（不代表电脑没有 NVIDIA 显卡）。":"此便携包的 CPU 运行组件缺失。";return false;}
  if(!PrepareVc(rt,Environment.SystemDirectory,out message))return false;
  try{
   using(var p=Process.Start(Python(rt,mode,"-B "+Q(Path.Combine(support,"probe_runtime.py"))+" "+mode,true,true))){
    var stdout=p.StandardOutput.ReadToEndAsync();var stderr=p.StandardError.ReadToEndAsync();
    if(!p.WaitForExit(60000)){p.Kill();message="运行组件检验超时。";return false;}
    message=(stdout.Result+"\n"+stderr.Result).Trim();
    return p.ExitCode==0 && stdout.Result.Contains("OK mode="+mode);
   }
  }catch(Exception e){message=e.Message;return false;}
 }
 static bool Resolve(string requested,out string mode,out string rt,out string info){
  mode="cpu";rt=cpu;info="";
  if(requested=="auto" || requested=="gpu"){
   string g;
   if(Probe(gpu,"gpu",out g)){mode="gpu";rt=gpu;info=g;return true;}
   if(requested=="gpu"){mode="gpu";rt=gpu;info=g;return false;}
   info="便携包的可选 GPU 组件未安装或不可用，Auto 自动使用 CPU（推荐）。\n";
  }
  string c;
  bool ok=Probe(cpu,"cpu",out c);info+=c;return ok;
 }
 [STAThread]
 static void Main(string[] args){
  if(args.Length==1 && args[0]=="--probe-vc-missing"){
   string detail;bool ok=PrepareVc(cpu,Path.Combine(root,"support","nonexistent-system-test"),out detail);
   File.WriteAllText(Path.Combine(root,"probe-vc-missing.txt"),"ok="+ok+"\n"+detail,new UTF8Encoding(false));Environment.ExitCode=ok?1:0;return;
  }
  if(args.Length==2 && args[0]=="--probe"){
   string mode,rt,detail;bool ok=Resolve(args[1],out mode,out rt,out detail);
   File.WriteAllText(Path.Combine(root,"probe-"+args[1]+".txt"),"ok="+ok+"\nselected="+mode+"\n"+detail,new UTF8Encoding(false));
   Environment.ExitCode=ok?0:1;return;
  }
  Application.EnableVisualStyles();Application.SetCompatibleTextRenderingDefault(false);
  var f=new Form();f.Text="HOK-DouDizhuPilot | 计算模式";f.StartPosition=FormStartPosition.CenterScreen;f.ClientSize=new Size(560,350);f.FormBorderStyle=FormBorderStyle.FixedDialog;f.MaximizeBox=false;
  var title=new Label();title.Text="选择 AI 运行模式";title.Font=new Font("Microsoft YaHei UI",14,FontStyle.Bold);title.SetBounds(20,16,520,35);f.Controls.Add(title);
  var label=new Label();label.Text="推荐：无需安装 GPU 组件，直接使用 Auto 或 CPU。\n常规 WP 出牌和残局搜索无需 CUDA。GPU 可加速神经网络推理、模型训练及 ADP 前瞻计算，有需要再安装。";label.SetBounds(20,58,520,78);f.Controls.Add(label);
  var combo=new ComboBox();combo.DropDownStyle=ComboBoxStyle.DropDownList;combo.SetBounds(20,143,260,25);combo.Items.AddRange(new object[]{"Auto（自动 · 推荐）","CPU（无需 CUDA）","GPU（可选增强 · NVIDIA）"});combo.SelectedIndex=0;
  try{if(File.Exists(preference)){var s=File.ReadAllText(preference).Trim();combo.SelectedIndex=s=="cpu"?1:s=="gpu"?2:0;}}catch{} f.Controls.Add(combo);
  var status=new Label();status.AutoEllipsis=false;status.SetBounds(20,187,520,65);status.Text=Directory.Exists(gpu)?"本便携包已安装 GPU 组件；启动前会检查可用性。":"本便携包尚未安装 GPU 增强组件（不代表电脑没有显卡）。\nAuto 会直接使用已内置的 CPU 运行环境。";f.Controls.Add(status);
  var vcLink=new LinkLabel();vcLink.Text="缺少 VC 运行库？打开微软官方下载说明";vcLink.SetBounds(20,251,520,22);vcLink.LinkClicked+=(sender,e)=>{Process.Start("https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist");};f.Controls.Add(vcLink);
  var install=new Button();install.Text="可选：安装 GPU 增强组件";install.SetBounds(20,277,225,42);f.Controls.Add(install);
  install.Click+=(sender,e)=>{
   if(Directory.Exists(gpu)){MessageBox.Show("GPU 组件目录已存在，不会覆盖。");return;}
   string vc; if(!PrepareVc(cpu,Environment.SystemDirectory,out vc)){MessageBox.Show(vc);return;}
   if(MessageBox.Show("建议先使用 CPU；常规 WP 与残局搜索不需要 GPU。\nGPU 增强为可选项：从 PyTorch 官方源下载约 2.63 GB，安装后运行环境额外占用约 4–5 GB（下载缓存与临时安装会额外占空间，需至少 12 GiB 可用磁盘）。仅兼容 NVIDIA 显卡及驱动。\n是否仍要下载安装？","可选 GPU 增强组件",MessageBoxButtons.YesNo,MessageBoxIcon.Question,MessageBoxDefaultButton.Button2)!=DialogResult.Yes)return;
   try{Process.Start(Python(cpu,"cpu","-B "+Q(Path.Combine(support,"install_gpu.py"))+" --confirmed --interactive",true,false));status.Text="GPU 安装已启动；成功后重新打开启动器。";}catch(Exception exc){MessageBox.Show(exc.Message);}
  };
  var start=new Button();start.Text="启动控制台";start.SetBounds(355,277,185,42);f.Controls.Add(start);f.AcceptButton=start;
  start.Click+=(sender,e)=>{
   string requested=combo.SelectedIndex==1?"cpu":combo.SelectedIndex==2?"gpu":"auto";
   string mode,rt,info;start.Enabled=false;status.Text="正在检查所选运行组件…";f.Refresh();
   if(!Resolve(requested,out mode,out rt,out info)){
    start.Enabled=true;
    if(requested=="gpu" && MessageBox.Show("此便携包的 GPU 组件不可用："+info+"\n建议本次直接使用 CPU（不会下载 GPU 组件）。","GPU 增强组件",MessageBoxButtons.YesNo,MessageBoxIcon.Warning)==DialogResult.Yes){
     if(!Resolve("cpu",out mode,out rt,out info)){MessageBox.Show(info);return;}
    }else{MessageBox.Show(info);return;}
   }
   try{
    File.WriteAllText(preference,requested,new UTF8Encoding(false));
    Process.Start(Python(rt,mode,"-B "+Q(Path.Combine(root,"app","hok_ddz_gui.pyw")),false,false));
    f.Close();
   }catch(Exception exc){start.Enabled=true;MessageBox.Show(exc.Message);}
  };
  Application.Run(f);
 }
}
