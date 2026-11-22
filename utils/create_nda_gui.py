import glob
import os
import random
import shutil
import sys
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import numpy as np

# Add project root to sys.path to import from utils/
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

try:
    from utils.helpers import compute_energies
except ImportError:
    def compute_energies(coeffs, L):
        ch = np.arange(L)
        return coeffs[0] + coeffs[1] * ch + coeffs[2] * (ch ** 2) + coeffs[3] * (ch ** 3)


# ==============================================================================
# Helper Functions & Parsers
# ==============================================================================
def load_coeff_txt(file_path):
    """Parses calibration coefficients. Returns None if invalid or missing."""
    if not file_path or not os.path.exists(file_path):
        return None
    coeffs = []
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            for part in parts:
                clean_part = part.split(":")[-1]
                try:
                    coeffs.append(float(clean_part))
                except ValueError:
                    continue
    if len(coeffs) != 4:
        return None
    # Check if dummy fallback
    if coeffs == [0.0, 1.0, 0.0, 0.0]:
        return None
    return np.array(coeffs, dtype=np.float32)


def load_spectrum_txt(file_path):
    """Parses pure .txt spectrum file (Channel \t Counts)."""
    counts = []
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            # Skip non-numeric header lines
            if parts[0].startswith("Channel") or not parts[-1].replace(".", "", 1).replace("-", "", 1).isdigit():
                continue
            try:
                counts.append(float(parts[-1]))
            except ValueError:
                continue
    return np.array(counts, dtype=np.float32)


def resample_spectrum(spectrum, target_len):
    if len(spectrum) == target_len or len(spectrum) == 0:
        return spectrum
    x_old = np.linspace(0, 1, len(spectrum))
    x_new = np.linspace(0, 1, target_len)
    return np.interp(x_new, x_old, spectrum).astype(np.float32)


def save_spectrum_txt_with_header(file_path, spectrum):
    channels = np.arange(len(spectrum))
    data = np.column_stack((channels, spectrum))
    np.savetxt(
        file_path,
        data,
        fmt=["%d", "%.4f"],
        delimiter="\t",
        header="Channel\tCounts",
        comments="",
    )


# ==============================================================================
# Environment-Aware Peak Injection Logic
# ==============================================================================
def get_local_environment(spectrum, idx, window_bins=25):
    L = len(spectrum)
    start = max(0, idx - window_bins)
    end = min(L, idx + window_bins + 1)
    window = spectrum[start:end]
    positive_bins = window[window > 0]

    if len(positive_bins) >= 3:
        return float(np.median(positive_bins))

    all_positive = spectrum[spectrum > 0]
    if len(all_positive) > 0:
        return float(np.percentile(all_positive, 5))
    return 1.0


def add_peak_to_signal(spectrum, idx, multiplier, peak_shape="Delta Spike", fwhm_bins=5):
    L = len(spectrum)
    idx = int(np.clip(idx, 0, L - 1))
    local_bg = get_local_environment(spectrum, idx)
    added_amplitude = max(local_bg * multiplier, 1.0)

    if peak_shape == "Gaussian" and fwhm_bins > 1:
        sigma = fwhm_bins / 2.355
        span = int(max(3, 3 * sigma))
        low = max(0, idx - span)
        high = min(L, idx + span + 1)
        chans = np.arange(low, high)
        kernel = added_amplitude * np.exp(-0.5 * ((chans - idx) / sigma) ** 2)
        spectrum[low:high] += kernel
    else:
        spectrum[idx] += added_amplitude


# ==============================================================================
# Interactive GUI Application
# ==============================================================================
class InteractiveNDAGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Environment-Aware NDA Spectrum Workbench")
        self.geometry("1450x900")

        self.source_dirs = ["data/Baq", "data/IAEA"]
        self.target_len = 16384

        self.current_spec_path = None
        self.coeffs = None
        self.real_spectrum = None
        self.mutated_spectrum = None
        self.x_axis = None
        self.x_label = "Channel"
        self.x_max_val = 16384.0

        self.full_path_var = tk.StringVar(value="No file loaded")
        self.peak_shape_var = tk.StringVar(value="Delta Spike")
        self.gaussian_fwhm_var = tk.IntVar(value=6)

        # End Peaks Controls
        self.enable_end_peaks = tk.BooleanVar(value=False)
        self.end_peak_count = tk.IntVar(value=4)
        self.end_peak_min_pos = tk.DoubleVar(value=14000.0)
        self.end_peak_mult = tk.DoubleVar(value=5.0)
        self.end_peaks_seed = random.randint(1, 99999)

        # Baseline Distortions
        self.enable_gap = tk.BooleanVar(value=False)
        self.gap_start = tk.DoubleVar(value=3000.0)
        self.gap_width = tk.DoubleVar(value=1000.0)

        self.enable_slope = tk.BooleanVar(value=False)
        self.slope_start = tk.DoubleVar(value=8000.0)
        self.slope_factor = tk.DoubleVar(value=1.5)

        # 20 Peaks Bank
        self.peak_controls = []
        for i in range(20):
            self.peak_controls.append({
                "id": i + 1,
                "enabled": tk.BooleanVar(value=False),
                "pos": tk.DoubleVar(value=500.0 + (i * 700.0)),
                "mult": tk.DoubleVar(value=3.5),
                "scale_widget": None,
                "lbl_widget": None,
            })

        self.init_layout()

    def init_layout(self):
        main_pane = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True)

        left_container = ttk.Frame(main_pane)
        main_pane.add(left_container, weight=1)

        canvas = tk.Canvas(left_container, borderwidth=0, highlightthickness=0)
        scrollbar = ttk.Scrollbar(left_container, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas, padding=8)

        scrollable_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas_window = canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        def _on_frame_configure(event):
            canvas.itemconfig(canvas_window, width=event.width)

        canvas.bind("<Configure>", _on_frame_configure)

        def _on_mousewheel(event):
            if event.num == 4 or event.delta > 0:
                canvas.yview_scroll(-1, "units")
            elif event.num == 5 or event.delta < 0:
                canvas.yview_scroll(1, "units")

        canvas.bind_all("<Button-4>", _on_mousewheel)
        canvas.bind_all("<Button-5>", _on_mousewheel)
        canvas.bind_all("<MouseWheel>", _on_mousewheel)

        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # 1. Dataset Selection
        src_box = ttk.LabelFrame(scrollable_frame, text="1. Dataset & Base Signal (spectra_txt/*.txt only)", padding=6)
        src_box.pack(fill=tk.X, pady=(0, 6))

        ttk.Button(src_box, text="?? Pick Random Base Signal", command=self.load_random_signal).pack(fill=tk.X, pady=2)
        ttk.Button(src_box, text="?? Configure Source Folders", command=self.open_source_manager).pack(fill=tk.X,
                                                                                                       pady=2)

        ttk.Label(src_box, text="Source Full Path:", font=("Helvetica", 8, "bold")).pack(anchor=tk.W, pady=(4, 0))
        path_entry = ttk.Entry(src_box, textvariable=self.full_path_var, state="readonly", font=("Courier", 8))
        path_entry.pack(fill=tk.X, pady=(1, 4))

        # 2. Peak Model Configuration
        model_box = ttk.LabelFrame(scrollable_frame, text="2. Injected Peak Model", padding=6)
        model_box.pack(fill=tk.X, pady=(0, 6))

        shape_f = ttk.Frame(model_box)
        shape_f.pack(fill=tk.X, pady=2)
        ttk.Label(shape_f, text="Peak Type:").pack(side=tk.LEFT)
        shape_cb = ttk.Combobox(shape_f, textvariable=self.peak_shape_var, values=["Delta Spike", "Gaussian"],
                                state="readonly", width=12)
        shape_cb.pack(side=tk.RIGHT)
        shape_cb.bind("<<ComboboxSelected>>", lambda e: self.update_plot())

        self._build_slider(model_box, "Gaussian FWHM (bins):", self.gaussian_fwhm_var, 2, 25, is_int=True)

        # 3. End-of-Spectrum Peaks Injector
        self.end_box = ttk.LabelFrame(scrollable_frame, text="3. End Peaks (High Tail)", padding=6)
        self.end_box.pack(fill=tk.X, pady=(0, 6))

        top_end_f = ttk.Frame(self.end_box)
        top_end_f.pack(fill=tk.X)
        ttk.Checkbutton(top_end_f, text="Enable End Peaks", variable=self.enable_end_peaks,
                        command=self.update_plot).pack(side=tk.LEFT)
        ttk.Button(top_end_f, text="?? Jitter", command=self.jitter_end_peaks).pack(side=tk.RIGHT)

        self._build_slider(self.end_box, "Peak Count:", self.end_peak_count, 1, 10, is_int=True)
        self.scale_end_min, self.lbl_end_min = self._build_slider(self.end_box, "Start Pos:", self.end_peak_min_pos,
                                                                  0.0, self.x_max_val)
        self._build_slider(self.end_box, "Height (× Local Tail):", self.end_peak_mult, 1.2, 25.0)

        # 4. Baseline Distortions
        base_box = ttk.LabelFrame(scrollable_frame, text="4. Compton Gap & Slope Modifiers", padding=6)
        base_box.pack(fill=tk.X, pady=(0, 6))

        ttk.Checkbutton(base_box, text="Enable Compton Gap", variable=self.enable_gap, command=self.update_plot).pack(
            anchor=tk.W)
        self.scale_gap_start, self.lbl_gap_start = self._build_slider(base_box, "Gap Start:", self.gap_start, 0.0,
                                                                      self.x_max_val)
        self.scale_gap_w, self.lbl_gap_w = self._build_slider(base_box, "Gap Width:", self.gap_width, 10.0,
                                                              self.x_max_val / 2.0)

        ttk.Separator(base_box, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=4)
        ttk.Checkbutton(base_box, text="Enable Slope", variable=self.enable_slope, command=self.update_plot).pack(
            anchor=tk.W)
        self.scale_slp_start, self.lbl_slp_start = self._build_slider(base_box, "Slope Start:", self.slope_start, 0.0,
                                                                      self.x_max_val)
        self._build_slider(base_box, "Slope Multiplier:", self.slope_factor, 0.2, 4.0)

        # 5. Peak Bank (1 to 20)
        self.peaks_box = ttk.LabelFrame(scrollable_frame, text="5. Peak Bank (1 to 20)", padding=6)
        self.peaks_box.pack(fill=tk.X, pady=(0, 6))

        preset_f1 = ttk.Frame(self.peaks_box)
        preset_f1.pack(fill=tk.X, pady=2)
        ttk.Button(preset_f1, text="Activate 10 Peaks", command=lambda: self.set_active_peaks(10)).pack(side=tk.LEFT,
                                                                                                        expand=True,
                                                                                                        fill=tk.X,
                                                                                                        padx=1)
        ttk.Button(preset_f1, text="Activate 20 Peaks", command=lambda: self.set_active_peaks(20)).pack(side=tk.LEFT,
                                                                                                        expand=True,
                                                                                                        fill=tk.X,
                                                                                                        padx=1)

        preset_f2 = ttk.Frame(self.peaks_box)
        preset_f2.pack(fill=tk.X, pady=2)
        ttk.Button(preset_f2, text="Clear All Peaks", command=lambda: self.set_active_peaks(0)).pack(side=tk.LEFT,
                                                                                                     expand=True,
                                                                                                     fill=tk.X, padx=1)
        ttk.Button(preset_f2, text="Randomize 20 Peaks", command=self.randomize_all_peaks).pack(side=tk.LEFT,
                                                                                                expand=True, fill=tk.X,
                                                                                                padx=1)

        for p in self.peak_controls:
            f = ttk.LabelFrame(self.peaks_box, text=f"Peak #{p['id']:02d}", padding=4)
            f.pack(fill=tk.X, pady=2)
            ttk.Checkbutton(f, text="Enable", variable=p["enabled"], command=self.update_plot).pack(anchor=tk.W)
            p["scale_widget"], p["lbl_widget"] = self._build_slider(f, "Pos:", p["pos"], 0.0, self.x_max_val)
            self._build_slider(f, "Height (× Local BG):", p["mult"], 1.1, 20.0)

        ttk.Button(scrollable_frame, text="?? Save Overlaid Spectrum (.txt + .png)", command=self.save_current).pack(
            fill=tk.X, pady=8)

        # Right Panel
        right_frame = ttk.Frame(main_pane)
        main_pane.add(right_frame, weight=3)

        self.fig, self.ax = plt.subplots(figsize=(8, 6), dpi=100)
        self.canvas_plot = FigureCanvasTkAgg(self.fig, master=right_frame)
        self.canvas_plot.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        toolbar = NavigationToolbar2Tk(self.canvas_plot, right_frame)
        toolbar.update()

        self.ax.text(0.5, 0.5, "Click '?? Pick Random Base Signal' to start", horizontalalignment="center",
                     verticalalignment="center", transform=self.ax.transAxes, fontsize=12, color="gray")
        self.canvas_plot.draw()

    def _build_slider(self, parent, label_text, variable, from_, to, is_int=False):
        f = ttk.Frame(parent)
        f.pack(fill=tk.X, pady=1)

        fmt = "{:.0f}" if is_int else "{:.1f}"
        lbl = ttk.Label(f, text=f"{label_text} {fmt.format(variable.get())}", width=23, anchor=tk.W)
        lbl.pack(side=tk.LEFT)

        def on_change(val):
            v = int(float(val)) if is_int else float(val)
            variable.set(v)
            lbl.config(text=f"{label_text} {fmt.format(v)}")
            self.update_plot()

        slider = ttk.Scale(f, from_=from_, to=to, variable=variable, command=on_change)
        slider.pack(side=tk.RIGHT, fill=tk.X, expand=True)
        return slider, lbl

    def update_slider_limits(self):
        """Updates slider ranges based on whether x-axis is Channel or Energy."""
        unit = "keV" if self.x_label == "Energy (keV)" else "Ch"
        self.scale_end_min.config(from_=self.x_max_val * 0.7, to=self.x_max_val * 0.98)
        self.end_peak_min_pos.set(self.x_max_val * 0.85)

        self.scale_gap_start.config(from_=0.0, to=self.x_max_val)
        self.scale_gap_w.config(from_=10.0, to=self.x_max_val * 0.3)
        self.scale_slp_start.config(from_=0.0, to=self.x_max_val)

        for p in self.peak_controls:
            p["scale_widget"].config(from_=0.0, to=self.x_max_val)

    def set_active_peaks(self, count):
        for i, p in enumerate(self.peak_controls):
            if i < count:
                p["enabled"].set(True)
                p["pos"].set(float(np.round((i + 1) * (self.x_max_val / (count + 2)), 1)))
            else:
                p["enabled"].set(False)
        self.update_plot()

    def randomize_all_peaks(self):
        for p in self.peak_controls:
            p["pos"].set(round(random.uniform(self.x_max_val * 0.05, self.x_max_val * 0.95), 1))
            p["mult"].set(round(random.uniform(1.5, 12.0), 1))
        self.update_plot()

    def jitter_end_peaks(self):
        self.end_peaks_seed = random.randint(1, 99999)
        self.update_plot()

    def load_random_signal(self):
        source_files = []
        for src_dir in self.source_dirs:
            if not os.path.isdir(src_dir):
                continue
            # Search ONLY for .txt files strictly inside spectra_txt folders
            patterns = [
                os.path.join(src_dir, "spectra_txt", "*.txt"),
                os.path.join(src_dir, "**", "spectra_txt", "*.txt"),
            ]
            for pat in patterns:
                for f in glob.glob(pat, recursive=True):
                    if os.path.isfile(f) and f.endswith(".txt"):
                        source_files.append((os.path.abspath(f), os.path.abspath(src_dir)))

        # Deduplicate
        source_files = list(set(source_files))

        if not source_files:
            messagebox.showerror(
                "No Files Found",
                f"No .txt files found strictly inside 'spectra_txt/' under:\n{self.source_dirs}\n\n"
                "Please verify that your datasets contain a 'spectra_txt' folder with '.txt' files."
            )
            return

        spec_path, src_dir = random.choice(source_files)
        self.current_spec_path = spec_path
        self.full_path_var.set(self.current_spec_path)

        base_name = os.path.splitext(os.path.basename(spec_path))[0]
        spec_dir = os.path.dirname(spec_path)
        parent_dir = os.path.dirname(spec_dir)

        # Look for calibration coefficient .txt in coeff_txt
        coeff_path = os.path.join(parent_dir, "coeff_txt", f"{base_name}.txt")
        self.coeffs = load_coeff_txt(coeff_path)

        self.real_spectrum = load_spectrum_txt(self.current_spec_path)
        self.real_spectrum = resample_spectrum(self.real_spectrum, self.target_len)
        L = len(self.real_spectrum)

        # Check if valid calibration exists
        if self.coeffs is not None:
            self.x_axis = compute_energies(self.coeffs, L)
            self.x_label = "Energy (keV)"
            self.x_max_val = float(np.max(self.x_axis))
        else:
            # Fallback directly to Channel index
            self.x_axis = np.arange(L, dtype=np.float32)
            self.x_label = "Channel"
            self.x_max_val = float(L)

        self.update_slider_limits()
        self.update_plot()

    def update_plot(self):
        if self.real_spectrum is None:
            return

        L = len(self.real_spectrum)
        y = self.real_spectrum.copy()
        active_peaks_info = []

        shape = self.peak_shape_var.get()
        fwhm = self.gaussian_fwhm_var.get()

        def pos_to_idx(pos):
            # Map position to channel index [0, L-1]
            return int(np.clip((pos / self.x_max_val) * L, 0, L - 1))

        # 1. Apply Bank Peaks
        for p in self.peak_controls:
            if p["enabled"].get():
                pos = p["pos"].get()
                idx = pos_to_idx(pos)
                add_peak_to_signal(y, idx, multiplier=p["mult"].get(), peak_shape=shape, fwhm_bins=fwhm)
                active_peaks_info.append((pos, "bank"))

        # 2. Apply End-of-Spectrum Peaks
        if self.enable_end_peaks.get():
            np.random.seed(self.end_peaks_seed)
            min_pos = min(self.end_peak_min_pos.get(), self.x_max_val * 0.95)
            end_positions = np.linspace(min_pos, self.x_max_val * 0.99, self.end_peak_count.get())
            jitter = (end_positions[1] - end_positions[0]) * 0.3 if len(end_positions) > 1 else 10.0

            for pos in end_positions:
                pos_j = float(np.clip(pos + np.random.uniform(-jitter, jitter), min_pos, self.x_max_val))
                idx = pos_to_idx(pos_j)
                add_peak_to_signal(y, idx, multiplier=self.end_peak_mult.get(), peak_shape=shape, fwhm_bins=fwhm)
                active_peaks_info.append((pos_j, "end"))

        # 3. Apply Compton Gap
        if self.enable_gap.get():
            idx_start = pos_to_idx(self.gap_start.get())
            idx_end = pos_to_idx(self.gap_start.get() + self.gap_width.get())
            y[idx_start:idx_end] *= 0.01

        # 4. Apply Slope
        if self.enable_slope.get():
            idx_slope = pos_to_idx(self.slope_start.get())
            ramp = np.linspace(1.0, 1.0 + self.slope_factor.get(), max(1, L - idx_slope))
            y[idx_slope:] *= ramp

        self.mutated_spectrum = y

        # Plotting
        self.fig.clear()
        self.ax = self.fig.add_subplot(111)

        valid_real = self.real_spectrum[self.real_spectrum > 0]
        floor = (np.min(valid_real) * 0.5) if len(valid_real) > 0 else 0.05

        real_plot = np.where(self.real_spectrum <= 0, floor, self.real_spectrum)
        mutated_plot = np.where(self.mutated_spectrum <= 0, floor, self.mutated_spectrum)

        # Plot Original (Green dashed) & Mutated (Solid blue)
        self.ax.plot(self.x_axis, real_plot, color="#2ca02c", linestyle="--", linewidth=1.6, alpha=0.85, zorder=4,
                     label="Original Spectrum")
        self.ax.plot(self.x_axis, mutated_plot, color="#1f77b4", linewidth=1.1, zorder=5,
                     label=f"Mutated (+{len(active_peaks_info)} Peaks)")

        bank_marked = False
        end_marked = False
        for pos, ptype in active_peaks_info:
            if ptype == "end":
                lbl = "End Peaks" if not end_marked else None
                self.ax.axvline(pos, color="#d62728", linestyle=":", alpha=0.7, zorder=6, label=lbl)
                end_marked = True
            else:
                lbl = "Bank Peaks" if not bank_marked else None
                self.ax.axvline(pos, color="#9467bd", linestyle="--", alpha=0.35, zorder=6, label=lbl)
                bank_marked = True

        self.ax.set_yscale("log")
        self.ax.set_xlabel(self.x_label)
        self.ax.set_ylabel("Counts (Log Scale)")

        file_name = os.path.basename(self.current_spec_path)
        cal_status = "Calibrated" if self.coeffs is not None else "Uncalibrated (Channel Index)"
        self.ax.set_title(f"Overlay: {file_name}  [{cal_status}]", fontsize=11, fontweight="bold")
        self.ax.grid(True, which="both", ls="--", alpha=0.4)
        self.ax.set_xlim(0, self.x_max_val)

        comb = np.concatenate([real_plot, mutated_plot])
        self.ax.set_ylim(bottom=max(1e-4, floor), top=float(np.max(comb)) * 2.5)
        self.ax.legend(loc="upper right", fontsize=8)

        self.fig.text(
            0.5,
            0.015,
            f"Full Path: {self.current_spec_path}",
            horizontalalignment="center",
            verticalalignment="bottom",
            fontsize=7.5,
            color="#555555",
            family="monospace",
        )

        self.fig.tight_layout(rect=[0, 0.05, 1, 1])
        self.canvas_plot.draw_idle()

    def save_current(self):
        if self.mutated_spectrum is None:
            messagebox.showwarning("Warning", "No spectrum has been generated yet.")
            return

        save_dir = filedialog.askdirectory(title="Select Folder to Save Overlaid Spectrum")
        if not save_dir:
            return

        base_name = os.path.splitext(os.path.basename(self.current_spec_path))[0]
        out_spec_path = os.path.join(save_dir, f"{base_name}_custom_nda.txt")
        out_plot_path = os.path.join(save_dir, f"{base_name}_custom_nda.png")

        save_spectrum_txt_with_header(out_spec_path, self.mutated_spectrum)
        self.fig.savefig(out_plot_path, dpi=300)
        messagebox.showinfo("Saved", f"Exported spectrum and plot to:\n{save_dir}")

    def open_source_manager(self):
        win = tk.Toplevel(self)
        win.title("Source Directories")
        win.geometry("500x320")

        listbox = tk.Listbox(win)
        listbox.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        for d in self.source_dirs:
            listbox.insert(tk.END, d)

        def add_dir():
            d = filedialog.askdirectory()
            if d:
                abs_d = os.path.abspath(d)
                if abs_d not in self.source_dirs:
                    self.source_dirs.append(abs_d)
                    listbox.insert(tk.END, abs_d)

        def remove_dir():
            sel = listbox.curselection()
            if sel:
                idx = sel[0]
                self.source_dirs.pop(idx)
                listbox.delete(idx)

        btn_bar = ttk.Frame(win)
        btn_bar.pack(fill=tk.X, padx=10, pady=(0, 10))
        ttk.Button(btn_bar, text="Add Folder", command=add_dir).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_bar, text="Remove Selected", command=remove_dir).pack(side=tk.LEFT, padx=5)


if __name__ == "__main__":
    app = InteractiveNDAGUI()
    app.mainloop()