#!/usr/bin/env python3
"""
Hillsmodel 实时变声器 —— 原生小窗口版（Tkinter，无浏览器/无 web 服务）

复用 app.py 的后端（克隆/音色库/转换/实时/硬件推荐），界面为本地小窗口。
运行：python app_native.py
"""

from __future__ import annotations

import os
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

ROOT = os.path.dirname(sys.executable if getattr(sys, "frozen", False) else os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import app  # noqa: E402  后端（gradio 已惰性化，此处不会加载 gradio）

BUSY = {"flag": False}


class NativeUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Hillsmodel")
        root.geometry("560x660")
        root.minsize(480, 560)
        ico = os.path.join(ROOT, "assets", "hillsmodel.ico")
        if os.path.exists(ico):
            try:
                root.iconbitmap(ico)
            except Exception:
                pass

        self.nb = ttk.Notebook(root)
        self.nb.pack(fill="both", expand=True, padx=6, pady=6)
        self._build_clone_tab()
        self._build_convert_tab()
        self._build_realtime_tab()
        self._build_settings_tab()
        self._build_models_tab()

        self._poll_rt()
        root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ---------------- 工具 ----------------
    def _status(self, widget, text):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.configure(state="disabled")

    def _run_bg(self, fn, on_done):
        if BUSY["flag"]:
            messagebox.showwarning("Hillsmodel", "已有任务在运行，请等待完成。")
            return
        BUSY["flag"] = True

        def worker():
            try:
                result = fn()
            except Exception as e:
                result = e
            self.root.after(0, lambda: self._finish(result, on_done))

        threading.Thread(target=worker, daemon=True).start()

    def _finish(self, result, on_done):
        BUSY["flag"] = False
        on_done(result)

    def _build_models_tab(self):
        import model_manager as models
        import webbrowser
        tab = ttk.Frame(self.nb, padding=10)
        self.nb.add(tab, text='模型管理')
        ttk.Label(tab, text='已有旧版？选择包含 ckpts 和 preprocess 的安装目录即可导入。\n首次使用可下载 5 个公开模型，音色权重需从上游另行获取。', wraplength=460).pack(anchor='w')
        summary = tk.Text(tab, height=10, wrap='word', state='disabled')
        summary.pack(fill='x', pady=8)
        self._status(summary, models.report())
        if '缺失' in summary.get('1.0', 'end') or '异常' in summary.get('1.0', 'end'):
            self.nb.select(tab)
        progress = tk.StringVar(value='启动时仅检查文件大小。可手动校验 SHA256。')
        ttk.Label(tab, textvariable=progress, wraplength=450).pack(anchor='w', pady=6)

        def run(action):
            if BUSY['flag']:
                return
            source = None
            if action == 'folder':
                source = filedialog.askdirectory(title='选择旧安装目录')
            elif action == 'file':
                source = filedialog.askopenfilename(filetypes=[('模型文件', '*.zip *.pth *.pt *.safetensors')])
            if source == '':
                return
            if action != 'verify' and not messagebox.askokcancel('模型管理', '将补齐缺失文件并替换与官方适配版本不一致的同名文件。自定义权重请先备份。继续？'):
                return
            progress.set('正在检查…')

            @app.exclusive(app.BUSY_MSG)
            def work():
                if action == 'verify':
                    return models.report(verify=True), '校验完成'
                result = models.install(source, progress=lambda text: self.root.after(0, progress.set, text))
                return models.report(), result + ' 如已加载过模型，请重启。'

            def finish(result):
                if isinstance(result, tuple):
                    info, msg = result
                else:
                    info, msg = models.report(), str(result)
                self._status(summary, info)
                progress.set(msg)

            self._run_bg(work, finish)

        for title, action in [('校验所有文件', 'verify'), ('下载 / 继续下载公开模型', 'download'),
                              ('导入旧版目录', 'folder'), ('导入 ZIP 或单个权重', 'file')]:
            ttk.Button(tab, text=title, command=lambda a=action: run(a)).pack(fill='x', pady=3)
        ttk.Button(tab, text='打开上游 WavLM 微调权重下载页', command=lambda: webbrowser.open(models.DRIVE)).pack(fill='x', pady=3)

    def _browse(self, var):
        p = filedialog.askopenfilename(
            title="选择音频",
            filetypes=[("音频", "*.wav *.mp3 *.flac *.m4a *.ogg *.aac"), ("所有文件", "*.*")])
        if p:
            var.set(p)

    # ---------------- ① 克隆音色 ----------------
    def _build_clone_tab(self):
        f = ttk.Frame(self.nb)
        self.nb.add(f, text="① 克隆音色")
        self.ref_path = tk.StringVar()
        ttk.Button(f, text="选择参考音频…", command=lambda: self._browse(self.ref_path)).pack(anchor="w", padx=8, pady=(8, 2))
        ttk.Label(f, textvariable=self.ref_path, wraplength=500, foreground="#555").pack(anchor="w", padx=8)
        ttk.Label(f, text="音色名称（可选）：").pack(anchor="w", padx=8, pady=(6, 0))
        self.name_var = tk.StringVar()
        ttk.Entry(f, textvariable=self.name_var).pack(fill="x", padx=8)
        ttk.Label(f, text="提示：10 秒以上、无背景音乐/混响的干净人声效果最好。",
                  foreground="#a60").pack(anchor="w", padx=8, pady=(4, 2))
        self.blend = tk.BooleanVar(value=False)
        ttk.Checkbutton(f,text='多片段融合（同一人，建议 10 秒以上）',variable=self.blend).pack(anchor='w',padx=8)
        ttk.Button(f, text="提取音色", command=self._clone).pack(anchor="w", padx=8, pady=4)
        self.clone_status = tk.Text(f, height=3, state="disabled", wrap="word")
        self.clone_status.pack(fill="x", padx=8)

        ttk.Separator(f).pack(fill="x", pady=6)
        ttk.Label(f, text="音色库（历史克隆，可复用/删除）：").pack(anchor="w", padx=8)
        self.hist_list = tk.Listbox(f, height=6)
        self.hist_list.pack(fill="both", expand=True, padx=8)
        row = ttk.Frame(f)
        row.pack(fill="x", padx=8, pady=4)
        ttk.Button(row, text="使用此音色", command=self._use_voice).pack(side="left")
        ttk.Button(row, text="删除此音色", command=self._del_voice).pack(side="left", padx=6)
        self.lib_status = tk.Text(f, height=2, state="disabled", wrap="word")
        self.lib_status.pack(fill="x", padx=8, pady=(0, 8))
        self._refresh_hist()

    def _refresh_hist(self):
        self.hist_choices = app.history_choices()
        self.hist_list.delete(0, "end")
        for label, _vid in self.hist_choices:
            self.hist_list.insert("end", label)

    def _selected_vid(self):
        sel = self.hist_list.curselection()
        if not sel:
            return None
        return self.hist_choices[sel[0]][1]

    def _clone(self):
        path = self.ref_path.get().strip()
        if not path:
            messagebox.showwarning("Hillsmodel", "请先选择参考音频。")
            return
        name = self.name_var.get()

        def done(res):
            if isinstance(res, Exception):
                self._status(self.clone_status, f"❌ 提取失败：{res}")
            else:
                self._status(self.clone_status, res[0])
            self._refresh_hist()

        blend = self.blend.get()
        self._run_bg(lambda: app.clone_voice(path, name, blend), done)

    def _use_voice(self):
        vid = self._selected_vid()
        if not vid:
            messagebox.showwarning("Hillsmodel", "请先在列表中选择一个音色。")
            return
        self._status(self.lib_status, app.use_voice(vid))

    def _del_voice(self):
        vid = self._selected_vid()
        if not vid:
            messagebox.showwarning("Hillsmodel", "请先在列表中选择要删除的音色。")
            return
        if not messagebox.askyesno("Hillsmodel", "确认删除该音色？"):
            return
        msg, _ = app.delete_voice(vid)
        self._status(self.lib_status, msg)
        self._refresh_hist()

    # ---------------- ② 文件转换 ----------------
    def _build_convert_tab(self):
        f = ttk.Frame(self.nb)
        self.nb.add(f, text="② 文件转换")
        self.src_path = tk.StringVar()
        ttk.Button(f, text="选择待转换音频…", command=lambda: self._browse(self.src_path)).pack(anchor="w", padx=8, pady=(8, 2))
        ttk.Label(f, textvariable=self.src_path, wraplength=500, foreground="#555").pack(anchor="w", padx=8)
        row = ttk.Frame(f)
        row.pack(fill='x', padx=8, pady=8)
        ttk.Label(row,text='离线模型').pack(side='left')
        self.file_model = ttk.Combobox(row,values=['120ms','40ms'],state='readonly',width=8)
        self.file_model.set(app.FILE_DEFAULT)
        self.file_model.pack(side='left',padx=8)
        ttk.Label(row,text='推理步数').pack(side='left')
        self.file_steps = ttk.Combobox(row,values=['1','2','3','4'],state='readonly',width=4)
        self.file_steps.set('2')
        self.file_steps.pack(side='left',padx=8)
        ttk.Label(f,text='120ms 优先音质，40ms 便于对比。此处设置不影响实时变声。',wraplength=450).pack(anchor='w',padx=8)
        ttk.Button(f, text="开始转换", command=self._convert).pack(anchor="w", padx=8, pady=6)
        self.conv_status = tk.Text(f, height=4, state="disabled", wrap="word")
        self.conv_status.pack(fill="x", padx=8)
        self.out_path = None
        ttk.Button(f, text="打开输出目录", command=self._open_out).pack(anchor="w", padx=8, pady=4)

    def _convert(self):
        path = self.src_path.get().strip()
        if not path:
            messagebox.showwarning("Hillsmodel", "请先选择待转换音频。")
            return

        def done(res):
            if isinstance(res, Exception):
                self._status(self.conv_status, f"❌ 转换失败：{res}")
                return
            out, msg = res
            self.out_path = out
            self._status(self.conv_status, f"{msg}\n输出：{out or '无'}")

        model, steps = self.file_model.get(), self.file_steps.get()
        if not BUSY['flag']:
            self._status(self.conv_status, '正在离线转换…')
        self._run_bg(lambda: app.convert_file(path, model, steps), done)

    def _open_out(self):
        d = os.path.dirname(self.out_path) if self.out_path else app.TEMP_DIR
        os.startfile(d)

    # ---------------- ③ 实时变声 ----------------
    def _build_realtime_tab(self):
        f = ttk.Frame(self.nb)
        self.nb.add(f, text="③ 实时变声")
        ttk.Label(f, text="输入设备（麦克风）：").pack(anchor="w", padx=8, pady=(8, 0))
        self.in_cb = ttk.Combobox(f, state="readonly")
        self.in_cb.pack(fill="x", padx=8)
        ttk.Label(f, text="输出设备（耳机/音箱 或 CABLE Input）：").pack(anchor="w", padx=8, pady=(6, 0))
        self.out_cb = ttk.Combobox(f, state="readonly")
        self.out_cb.pack(fill="x", padx=8)
        row = ttk.Frame(f)
        row.pack(fill="x", padx=8, pady=6)
        ttk.Button(row, text="重新识别设备", command=self._refresh_devs).pack(side="left")
        ttk.Button(row, text="▶ 启动", command=self._start_rt).pack(side="left", padx=6)
        ttk.Button(row, text="⏹ 停止", command=self._stop_rt).pack(side="left")
        self.rt_label = ttk.Label(f, text="已停止。", wraplength=500)
        self.rt_label.pack(anchor="w", padx=8, pady=4)
        ttk.Label(f, text="想让会议/游戏用上变声：装 VB-CABLE，输出选 CABLE Input，\n对方软件麦克风设为 CABLE Output。",
                  foreground="#555").pack(anchor="w", padx=8, pady=4)
        self._refresh_devs()

    def _refresh_devs(self):
        import sounddevice as sd
        devs = sd.query_devices()
        d_in, d_out = sd.default.device
        self.in_vals = [(f"{d['name']} (#{i})", i) for i, d in enumerate(devs) if d["max_input_channels"] > 0]
        self.out_vals = [(f"{d['name']} (#{i})", i) for i, d in enumerate(devs) if d["max_output_channels"] > 0]
        self.in_cb["values"] = [l for l, _ in self.in_vals]
        self.out_cb["values"] = [l for l, _ in self.out_vals]
        for cb, vals, default in ((self.in_cb, self.in_vals, d_in), (self.out_cb, self.out_vals, d_out)):
            for idx, (_, i) in enumerate(vals):
                if i == default:
                    cb.current(idx)
                    break

    def _dev_index(self, cb, vals):
        i = cb.current()
        return vals[i][1] if i >= 0 else None

    def _start_rt(self):
        devices = self._dev_index(self.in_cb,self.in_vals), self._dev_index(self.out_cb,self.out_vals)
        self._run_bg(lambda: app.start_realtime(*devices), lambda msg: self.rt_label.configure(text=str(msg)))

    def _stop_rt(self):
        self.rt_label.configure(text=app.stop_realtime())

    def _poll_rt(self):
        try:
            rt = app.STATE.get("rt")
            if rt is not None and (rt.is_alive() or rt.error):
                self.rt_label.configure(text=app.rt_status_poll())
        except Exception:
            pass
        self.root.after(1000, self._poll_rt)

    # ---------------- ④ 设置 ----------------
    def _build_settings_tab(self):
        f = ttk.Frame(self.nb)
        self.nb.add(f, text="⚙️ 设置")
        hw = app.detect_hardware()
        rec = app.recommend_config(hw)
        gpu = f"{hw['gpu']}（{hw['vram']:.1f}GB 显存）" if hw["cuda"] else "无可用 CUDA GPU"
        ram = f"{hw['ram']:.1f}GB 内存" if hw["ram"] else "内存未知"
        ttk.Label(f, text=f"本机：{hw['cpu']} 核 CPU / {ram} / {gpu}", wraplength=500).pack(anchor="w", padx=8, pady=(8, 2))
        ttk.Label(f, text=f"推荐：{rec['model']} · 管线 {rec['device']} · 克隆 {rec['spk_device']} · {rec['steps']} 步\n{rec['reason']}",
                  wraplength=500, foreground="#06c").pack(anchor="w", padx=8)
        ttk.Button(f, text="⚡ 一键应用推荐配置", command=self._apply_rec).pack(anchor="w", padx=8, pady=6)
        ttk.Separator(f).pack(fill="x", pady=4)
        row = ttk.Frame(f)
        row.pack(fill="x", padx=8)
        ttk.Label(row, text="实时模型：").grid(row=0, column=0, sticky="w")
        self.model_cb = ttk.Combobox(row, values=["120ms", "40ms"], state="readonly", width=8)
        self.model_cb.set(app.STATE["model"])
        self.model_cb.grid(row=0, column=1, padx=4)
        ttk.Label(row, text="实时步数：").grid(row=0, column=2, sticky="w")
        self.steps_cb = ttk.Combobox(row, values=["1", "2"], state="readonly", width=4)
        self.steps_cb.set(str(app.STATE["rt_steps"]))
        self.steps_cb.grid(row=0, column=3, padx=4)
        ttk.Label(row, text="设备：").grid(row=1, column=0, sticky="w", pady=4)
        self.dev_cb = ttk.Combobox(row, values=(["cpu", "cuda"] if hw["cuda"] else ["cpu"]), state="readonly", width=8)
        self.dev_cb.set(app.STATE["device"])
        self.dev_cb.grid(row=1, column=1, padx=4)
        ttk.Button(f, text="应用设置", command=self._apply_settings).pack(anchor="w", padx=8, pady=6)
        ttk.Button(f, text='本机实时测速（单步，不开麦）', command=self._benchmark).pack(anchor='w', padx=8, pady=4)
        self.set_status = tk.Text(f, height=8, state="disabled", wrap="word")
        self.set_status.pack(fill="x", padx=8, pady=(0, 8))

    def _benchmark(self):
        if not BUSY['flag']:
            self._status(self.set_status, '正在预热并测量各模型，请稍候…')
        self._run_bg(app.benchmark_realtime, lambda result: self._status(self.set_status, str(result)))

    def _apply_rec(self):
        res = app.apply_recommendation()
        self._status(self.set_status, res[0])
        self.model_cb.set(app.STATE["model"])
        self.steps_cb.set(str(app.STATE["rt_steps"]))
        self.dev_cb.set(app.STATE["device"])

    def _apply_settings(self):
        msg = app.apply_settings(self.model_cb.get(), self.steps_cb.get(), self.dev_cb.get())
        self._status(self.set_status, msg)

    # ---------------- 关闭 ----------------
    def _on_close(self):
        try:
            rt = app.STATE.get("rt")
            if rt is not None and rt.is_alive():
                app.stop_realtime()
        except Exception:
            pass
        self.root.destroy()


def main():
    root = tk.Tk()
    NativeUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
