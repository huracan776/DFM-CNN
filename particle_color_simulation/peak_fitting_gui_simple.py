import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import json
from datetime import datetime
from scattering_spectrum_rgb import gaussian_to_rgb, gaussian

class PeakFittingGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("300nm Particle Double Peak Fitting Tool")
        self.root.geometry("1200x800")
        
        # Load 300nm spectrum data
        self.load_spectrum_data()
        
        # Initial peak parameters
        self.peak1_center = tk.DoubleVar(value=445.0)
        self.peak1_fwhm = tk.DoubleVar(value=280.0)
        self.peak1_amplitude = tk.DoubleVar(value=1.0)
        
        self.peak2_center = tk.DoubleVar(value=549.7)
        self.peak2_fwhm = tk.DoubleVar(value=220.0)
        self.peak2_amplitude = tk.DoubleVar(value=0.8)
        
        # Create interface
        self.create_widgets()
        
        # Initial plot
        self.update_plot()
        
    def load_spectrum_data(self):
        """Load 300nm spectrum data"""
        try:
            # Use delimiter=',' to handle comma-separated data
            data = np.loadtxt('spectrum_data/300.txt', delimiter=',')
            self.wl_data = data[:, 0]
            self.int_data = data[:, 1]
            
            # Only take visible light range
            visible_mask = (self.wl_data >= 380) & (self.wl_data <= 780)
            self.wl_visible = self.wl_data[visible_mask]
            self.int_visible = self.int_data[visible_mask]
            
            print(f"Successfully loaded 300nm spectrum data: {len(self.wl_visible)} data points")
            print(f"Wavelength range: {self.wl_visible[0]:.1f} - {self.wl_visible[-1]:.1f} nm")
            
        except Exception as e:
            messagebox.showerror("Error", f"Cannot load spectrum data: {e}")
            print(f"Data loading error: {e}")
            # Create default data as backup
            self.wl_visible = np.linspace(380, 780, 400)
            self.int_visible = np.ones_like(self.wl_visible) * 1e-13
    
    def create_widgets(self):
        """Create GUI components"""
        # Main frame
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left control panel
        control_frame = ttk.LabelFrame(main_frame, text="Peak Parameter Adjustment", padding=10)
        control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        
        # Peak 1 controls
        ttk.Label(control_frame, text="Peak 1 Parameters", font=("Arial", 12, "bold")).pack(pady=(0, 10))
        
        # Peak 1 center wavelength
        ttk.Label(control_frame, text="Center Wavelength (nm):").pack(anchor=tk.W)
        peak1_center_scale = ttk.Scale(control_frame, from_=400, to=500, 
                                     variable=self.peak1_center, orient=tk.HORIZONTAL,
                                     command=self.on_parameter_change)
        peak1_center_scale.pack(fill=tk.X, pady=(0, 5))
        
        peak1_center_entry = ttk.Entry(control_frame, textvariable=self.peak1_center, width=10)
        peak1_center_entry.pack(pady=(0, 10))
        peak1_center_entry.bind('<Return>', self.on_parameter_change)
        
        # Peak 1 FWHM
        ttk.Label(control_frame, text="FWHM (nm):").pack(anchor=tk.W)
        peak1_fwhm_scale = ttk.Scale(control_frame, from_=50, to=400, 
                                   variable=self.peak1_fwhm, orient=tk.HORIZONTAL,
                                   command=self.on_parameter_change)
        peak1_fwhm_scale.pack(fill=tk.X, pady=(0, 5))
        
        peak1_fwhm_entry = ttk.Entry(control_frame, textvariable=self.peak1_fwhm, width=10)
        peak1_fwhm_entry.pack(pady=(0, 10))
        peak1_fwhm_entry.bind('<Return>', self.on_parameter_change)
        
        # Peak 1 amplitude
        ttk.Label(control_frame, text="Relative Amplitude:").pack(anchor=tk.W)
        peak1_amp_scale = ttk.Scale(control_frame, from_=0.1, to=3.0, 
                                  variable=self.peak1_amplitude, orient=tk.HORIZONTAL,
                                  command=self.on_parameter_change)
        peak1_amp_scale.pack(fill=tk.X, pady=(0, 5))
        
        peak1_amp_entry = ttk.Entry(control_frame, textvariable=self.peak1_amplitude, width=10)
        peak1_amp_entry.pack(pady=(0, 20))
        peak1_amp_entry.bind('<Return>', self.on_parameter_change)
        
        # Peak 2 controls
        ttk.Label(control_frame, text="Peak 2 Parameters", font=("Arial", 12, "bold")).pack(pady=(0, 10))
        
        # Peak 2 center wavelength
        ttk.Label(control_frame, text="Center Wavelength (nm):").pack(anchor=tk.W)
        peak2_center_scale = ttk.Scale(control_frame, from_=500, to=600, 
                                     variable=self.peak2_center, orient=tk.HORIZONTAL,
                                     command=self.on_parameter_change)
        peak2_center_scale.pack(fill=tk.X, pady=(0, 5))
        
        peak2_center_entry = ttk.Entry(control_frame, textvariable=self.peak2_center, width=10)
        peak2_center_entry.pack(pady=(0, 10))
        peak2_center_entry.bind('<Return>', self.on_parameter_change)
        
        # Peak 2 FWHM
        ttk.Label(control_frame, text="FWHM (nm):").pack(anchor=tk.W)
        peak2_fwhm_scale = ttk.Scale(control_frame, from_=50, to=400, 
                                   variable=self.peak2_fwhm, orient=tk.HORIZONTAL,
                                   command=self.on_parameter_change)
        peak2_fwhm_scale.pack(fill=tk.X, pady=(0, 5))
        
        peak2_fwhm_entry = ttk.Entry(control_frame, textvariable=self.peak2_fwhm, width=10)
        peak2_fwhm_entry.pack(pady=(0, 10))
        peak2_fwhm_entry.bind('<Return>', self.on_parameter_change)
        
        # Peak 2 amplitude
        ttk.Label(control_frame, text="Relative Amplitude:").pack(anchor=tk.W)
        peak2_amp_scale = ttk.Scale(control_frame, from_=0.1, to=3.0, 
                                  variable=self.peak2_amplitude, orient=tk.HORIZONTAL,
                                  command=self.on_parameter_change)
        peak2_amp_scale.pack(fill=tk.X, pady=(0, 5))
        
        peak2_amp_entry = ttk.Entry(control_frame, textvariable=self.peak2_amplitude, width=10)
        peak2_amp_entry.pack(pady=(0, 20))
        peak2_amp_entry.bind('<Return>', self.on_parameter_change)
        
        # Buttons
        button_frame = ttk.Frame(control_frame)
        button_frame.pack(fill=tk.X, pady=10)
        
        ttk.Button(button_frame, text="Save Fitting Results", command=self.save_fitting_results).pack(fill=tk.X, pady=2)
        ttk.Button(button_frame, text="Reset Parameters", command=self.reset_parameters).pack(fill=tk.X, pady=2)
        ttk.Button(button_frame, text="Apply to Script", command=self.apply_to_script).pack(fill=tk.X, pady=2)
        
        # Right plot area
        plot_frame = ttk.LabelFrame(main_frame, text="Spectrum Fitting Preview", padding=10)
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # Create matplotlib figure
        self.fig = Figure(figsize=(8, 6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        
        self.canvas = FigureCanvasTkAgg(self.fig, plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Information display area
        info_frame = ttk.LabelFrame(plot_frame, text="Fitting Information", padding=5)
        info_frame.pack(fill=tk.X, pady=(10, 0))
        
        self.info_text = tk.Text(info_frame, height=6, width=50)
        self.info_text.pack(fill=tk.X)
        
    def on_parameter_change(self, event=None):
        """Update plot when parameters change"""
        self.update_plot()
        
    def calculate_fitted_spectrum(self):
        """Calculate fitted spectrum"""
        # Get base amplitude (estimated from original spectrum)
        idx1 = np.argmin(np.abs(self.wl_visible - self.peak1_center.get()))
        idx2 = np.argmin(np.abs(self.wl_visible - self.peak2_center.get()))
        
        base_amp1 = self.int_visible[idx1] * 0.6  # Use current base scaling
        base_amp2 = self.int_visible[idx2] * 0.6
        
        # Apply user-adjusted relative amplitude
        amp1 = base_amp1 * self.peak1_amplitude.get()
        amp2 = base_amp2 * self.peak2_amplitude.get()
        
        # Convert FWHM to sigma
        sigma1 = self.peak1_fwhm.get() / 2.355
        sigma2 = self.peak2_fwhm.get() / 2.355
        
        # Calculate Gaussian peaks
        peak1_spectrum = gaussian(self.wl_visible, amp1, self.peak1_center.get(), sigma1)
        peak2_spectrum = gaussian(self.wl_visible, amp2, self.peak2_center.get(), sigma2)
        
        return peak1_spectrum, peak2_spectrum, amp1, amp2, sigma1, sigma2
        
    def update_plot(self):
        """Update plot display"""
        self.ax.clear()
        
        # Plot original spectrum
        self.ax.plot(self.wl_visible, self.int_visible, 'k-', alpha=0.7, label='Original Spectrum')
        
        # Calculate and plot fitted peaks
        peak1_spectrum, peak2_spectrum, amp1, amp2, sigma1, sigma2 = self.calculate_fitted_spectrum()
        
        self.ax.plot(self.wl_visible, peak1_spectrum, 'b-', linewidth=2, label='Peak 1')
        self.ax.plot(self.wl_visible, peak2_spectrum, 'r-', linewidth=2, label='Peak 2')
        self.ax.plot(self.wl_visible, peak1_spectrum + peak2_spectrum, 'g--', linewidth=2, label='Fitted Sum')
        
        # Calculate RGB colors
        peak1_colour, peak1_brightness = gaussian_to_rgb(amp1, self.peak1_center.get(), sigma1)
        peak2_colour, peak2_brightness = gaussian_to_rgb(amp2, self.peak2_center.get(), sigma2)
        
        self.ax.set_xlabel('Wavelength (nm)')
        self.ax.set_ylabel('Intensity')
        self.ax.set_title('300nm Particle Double Peak Fitting')
        self.ax.legend()
        self.ax.grid(True, alpha=0.3)
        
        self.canvas.draw()
        
        # Update information display
        peak_ratio = peak1_brightness/peak2_brightness if peak2_brightness != 0 else float('inf')
        info_text = f"""Fitting Parameters:
Peak 1: {self.peak1_center.get():.1f} nm, FWHM: {self.peak1_fwhm.get():.1f} nm
        Amplitude: {amp1:.2e}, RGB: {peak1_colour}, Brightness: {peak1_brightness:.2e}

Peak 2: {self.peak2_center.get():.1f} nm, FWHM: {self.peak2_fwhm.get():.1f} nm
        Amplitude: {amp2:.2e}, RGB: {peak2_colour}, Brightness: {peak2_brightness:.2e}

Total Brightness: {peak1_brightness + peak2_brightness:.2e}
Peak Ratio (Peak1/Peak2): {peak_ratio:.3f}
"""
        
        self.info_text.delete(1.0, tk.END)
        self.info_text.insert(1.0, info_text)
        
    def save_fitting_results(self):
        """Save fitting results to JSON file"""
        peak1_spectrum, peak2_spectrum, amp1, amp2, sigma1, sigma2 = self.calculate_fitted_spectrum()
        
        # Calculate RGB colors
        peak1_colour, peak1_brightness = gaussian_to_rgb(amp1, self.peak1_center.get(), sigma1)
        peak2_colour, peak2_brightness = gaussian_to_rgb(amp2, self.peak2_center.get(), sigma2)
        
        results = {
            "timestamp": datetime.now().isoformat(),
            "peak1": {
                "center": self.peak1_center.get(),
                "fwhm": self.peak1_fwhm.get(),
                "amplitude": amp1,  # 使用绝对振幅进行同步
                "relative_amplitude": self.peak1_amplitude.get(),  # 保留用于GUI显示
                "rgb_color": peak1_colour,
                "brightness": peak1_brightness
            },
            "peak2": {
                "center": self.peak2_center.get(),
                "fwhm": self.peak2_fwhm.get(),
                "amplitude": amp2,  # 使用绝对振幅进行同步
                "relative_amplitude": self.peak2_amplitude.get(),  # 保留用于GUI显示
                "rgb_color": peak2_colour,
                "brightness": peak2_brightness
            },
            "total_brightness": peak1_brightness + peak2_brightness,
            "peak_ratio": peak1_brightness / peak2_brightness if peak2_brightness != 0 else float('inf')
        }
        
        filename = f"peak_fitting_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            messagebox.showinfo("Success", f"Fitting results saved to {filename}")
        except Exception as e:
            messagebox.showerror("Error", f"Save failed: {e}")
            
    def reset_parameters(self):
        """Reset parameters to initial values"""
        self.peak1_center.set(445.0)
        self.peak1_fwhm.set(280.0)
        self.peak1_amplitude.set(1.0)
        
        self.peak2_center.set(549.7)
        self.peak2_fwhm.set(220.0)
        self.peak2_amplitude.set(0.8)
        
        self.update_plot()
        
    def apply_to_script(self):
        """Apply current parameters to analysis script"""
        try:
            # Read current script
            with open('analyze_particle_spectra.py', 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Replace parameters
            lines = content.split('\n')
            for i, line in enumerate(lines):
                if 'peak1_center =' in line and '# nm' in line:
                    lines[i] = f'    peak1_center = {self.peak1_center.get():.1f}  # nm - adjusted via GUI'
                elif 'peak1_fwhm =' in line and '# nm' in line:
                    lines[i] = f'    peak1_fwhm = {self.peak1_fwhm.get():.1f}    # nm - adjusted via GUI'
                elif 'peak2_center =' in line and '# nm' in line:
                    lines[i] = f'    peak2_center = {self.peak2_center.get():.1f}  # nm'
                elif 'peak2_fwhm =' in line and '# nm' in line:
                    lines[i] = f'    peak2_fwhm = {self.peak2_fwhm.get():.1f}    # nm'
                elif 'amp1 = base_amp1 *' in line:
                    lines[i] = f'    amp1 = base_amp1 * {self.peak1_amplitude.get():.2f}  # Adjusted via GUI'
                elif 'amp2 = base_amp2 *' in line:
                    lines[i] = f'    amp2 = base_amp2 * {self.peak2_amplitude.get():.2f}  # Adjusted via GUI'
            
            # Write back to file
            with open('analyze_particle_spectra.py', 'w', encoding='utf-8') as f:
                f.write('\n'.join(lines))
                
            messagebox.showinfo("Success", "Parameters applied to analyze_particle_spectra.py")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to apply parameters: {e}")

def main():
    root = tk.Tk()
    app = PeakFittingGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()