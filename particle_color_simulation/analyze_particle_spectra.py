"""
analyze_particle_spectra.py
============================

This script analyzes scattering spectra for different particle sizes,
fits Gaussian peaks, and converts them to RGB colors for visualization.
It processes the five particle size datasets (150, 200, 300, 400, 600 nm)
from the spectrum_data folder.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import os
import json
from pathlib import Path
from scattering_spectrum_rgb import (
    fit_gaussian_peaks, 
    gaussian_to_rgb, 
    spectrum_to_peaks_and_colours,
    gaussian
)

def load_spectrum_data(file_path):
    """Load spectrum data from a text file.
    
    Parameters
    ----------
    file_path : str or Path
        Path to the spectrum data file
        
    Returns
    -------
    wavelengths : ndarray
        Array of wavelengths in nm
    intensities : ndarray
        Array of intensity values
    """
    data = np.loadtxt(file_path, delimiter=',')
    wavelengths = data[:, 0]
    intensities = data[:, 1]
    return wavelengths, intensities

def load_gui_parameters():
    """Load parameters from GUI-saved JSON file."""
    import glob
    
    # Find the most recent peak fitting results file
    json_files = glob.glob('peak_fitting_results_*.json')
    if json_files:
        # Sort by modification time and get the most recent
        latest_file = max(json_files, key=os.path.getmtime)
        try:
            with open(latest_file, 'r') as f:
                params = json.load(f)
            print(f"Loaded GUI parameters from: {latest_file}")
            return params
        except Exception as e:
            print(f"Error loading GUI parameters: {e}")
            return None
    else:
        print("No GUI parameter file found, using default values")
        return None

def analyze_300nm_double_peak(wl_visible, int_visible):
    """Special analysis for 300nm particle using user-specified double peaks."""
    
    # Try to load parameters from GUI
    gui_params = load_gui_parameters()
    
    if gui_params:
        # Use parameters from GUI - 直接使用绝对振幅
        peak1_center = gui_params['peak1']['center']
        peak1_fwhm = gui_params['peak1']['fwhm']
        amp1 = gui_params['peak1']['amplitude']  # 直接使用绝对振幅
        
        peak2_center = gui_params['peak2']['center']
        peak2_fwhm = gui_params['peak2']['fwhm']
        amp2 = gui_params['peak2']['amplitude']  # 直接使用绝对振幅
        
        print(f"Using GUI parameters (absolute amplitudes):")
        print(f"  Peak 1: center={peak1_center:.1f}nm, FWHM={peak1_fwhm:.1f}nm, amp={amp1:.2e}")
        print(f"  Peak 2: center={peak2_center:.1f}nm, FWHM={peak2_fwhm:.1f}nm, amp={amp2:.2e}")
    else:
        # Fallback to default parameters - estimate from spectrum data
        peak1_center = 400.0  # nm - adjusted via GUI
        peak1_fwhm = 280.0    # nm - adjusted via GUI
        
        peak2_center = 500.0  # nm
        peak2_fwhm = 220.0    # nm
        
        # Estimate amplitudes from spectrum data at peak positions
        idx1 = np.argmin(np.abs(wl_visible - peak1_center))
        idx2 = np.argmin(np.abs(wl_visible - peak2_center))
        amp1 = int_visible[idx1] * 0.6  # Rough estimate
        amp2 = int_visible[idx2] * 0.6  # Rough estimate
        
        print("Using default parameters (GUI file not found - estimating from spectrum data)")
        print(f"  Peak 1: center={peak1_center:.1f}nm, FWHM={peak1_fwhm:.1f}nm, amp={amp1:.2e}")
        print(f"  Peak 2: center={peak2_center:.1f}nm, FWHM={peak2_fwhm:.1f}nm, amp={amp2:.2e}")
    
    # Convert FWHM to sigma (for Gaussian: FWHM = 2.355 * sigma)
    peak1_sigma = peak1_fwhm / 2.355
    peak2_sigma = peak2_fwhm / 2.355
    
    # 当使用GUI参数时，不需要重新计算振幅
    # 只有在使用默认参数时才需要计算
    
    # Calculate RGB colors and brightness for each peak
    peak1_colour, peak1_brightness = gaussian_to_rgb(amp1, peak1_center, peak1_sigma)
    peak2_colour, peak2_brightness = gaussian_to_rgb(amp2, peak2_center, peak2_sigma)
    
    # Return results in the expected format
    results = [
        {
            'center': peak1_center,
            'fwhm': peak1_fwhm,
            'sigma': peak1_sigma,
            'amplitude': amp1,
            'colour': peak1_colour,
            'brightness': peak1_brightness
        },
        {
            'center': peak2_center,
            'fwhm': peak2_fwhm,
            'sigma': peak2_sigma,
            'amplitude': amp2,
            'colour': peak2_colour,
            'brightness': peak2_brightness
        }
    ]
    
    return results

def analyze_particle_size(size, data_folder='spectrum_data'):
    """Analyze scattering spectrum for a specific particle size.
    
    Parameters
    ----------
    size : int
        Particle size in nm
    data_folder : str
        Folder containing spectrum data files
        
    Returns
    -------
    dict
        Analysis results including peaks, colors, and brightness
    """
    file_path = Path(data_folder) / f"{size}.txt"
    
    if not file_path.exists():
        raise FileNotFoundError(f"Data file not found: {file_path}")
    
    # Load data
    wavelengths, intensities = load_spectrum_data(file_path)
    
    # Filter to extended range (300-780 nm) to capture peaks at 400nm
    visible_mask = (wavelengths >= 300) & (wavelengths <= 780)
    wl_visible = wavelengths[visible_mask]
    int_visible = intensities[visible_mask]
    
    # Adjust parameters based on particle size
    if size == 150:
        # For 150nm, use more sensitive parameters to detect the 400nm peak
        results = spectrum_to_peaks_and_colours(
            wl_visible, 
            int_visible,
            n_peaks=2,  # Look for up to 2 peaks
            prominence=np.max(int_visible) * 0.05,  # Lower threshold for 150nm
            distance=30,  # Minimum distance between peaks
            window=20   # Larger fitting window
        )
    elif size == 300:
         # For 300nm, use special double peak analysis with user-specified parameters
         peak_results = analyze_300nm_double_peak(wl_visible, int_visible)
         
         # Convert to expected format
         results = []
         total_brightness = 0
         weighted_rgb = [0, 0, 0]
         
         for peak in peak_results:
             peak_dict = {
                 'center': peak['center'],
                 'fwhm': peak['fwhm'],
                 'amplitude': peak['amplitude'],  # 保留振幅信息用于绘图
                 'sigma': peak['sigma'],          # 保留sigma信息用于绘图
                 'colour': peak['colour'],
                 'brightness': peak['brightness']
             }
             results.append(peak_dict)
             total_brightness += peak['brightness']
             # Weight RGB by brightness
             for i in range(3):
                 weighted_rgb[i] += peak['colour'][i] * peak['brightness']
         
         # Calculate overall RGB
         if total_brightness > 0:
             overall_color = tuple(int(weighted_rgb[i] / total_brightness) for i in range(3))
         else:
             overall_color = (0, 0, 0)
    else:
        # Default parameters for other sizes
        results = spectrum_to_peaks_and_colours(
            wl_visible, 
            int_visible,
            n_peaks=3,  # Look for up to 3 main peaks
            prominence=np.max(int_visible) * 0.1,  # 10% of max intensity
            distance=20,  # Minimum 20 points between peaks
            window=15   # Fitting window
        )
    
    # Calculate overall color by weighted averaging
    if results:
        total_brightness = sum(res['brightness'] for res in results)
        if total_brightness > 0:
            r_weighted = sum(res['colour'][0] * res['brightness'] for res in results) / total_brightness
            g_weighted = sum(res['colour'][1] * res['brightness'] for res in results) / total_brightness
            b_weighted = sum(res['colour'][2] * res['brightness'] for res in results) / total_brightness
            overall_color = (int(r_weighted), int(g_weighted), int(b_weighted))
        else:
            overall_color = (0, 0, 0)
    else:
        overall_color = (0, 0, 0)
        total_brightness = 0
    
    return {
        'size': size,
        'wavelengths': wl_visible,
        'intensities': int_visible,
        'peaks': results,
        'overall_color': overall_color,
        'total_brightness': total_brightness,
        'n_peaks': len(results)
    }

def plot_spectrum_analysis(analysis_results):
    """Plot the spectrum analysis results for all particle sizes.
    
    Parameters
    ----------
    analysis_results : list
        List of analysis results for each particle size
    """
    # ==================== 格式参数配置 ====================
    # 从 bland_altman_plot_formatter.py 应用的格式设置
    
    # 字体设置
    FONT_SIZE = 16  # 主要字体大小
    TITLE_FONT_SIZE = 16  # 标题字体大小
    LABEL_FONT_SIZE = 16  # 轴标签字体大小
    TICK_FONT_SIZE = 16  # 刻度标签字体大小
    FONT_WEIGHT = 'bold'  # 全局字体粗细
    
    # 线条设置
    LINE_WIDTH = 3  # 线条粗细（磅）
    ALPHA = 0.7  # 透明度
    
    # 颜色设置
    GRID_COLOR = 'lightgray'
    GRID_ALPHA = 0.3
    
    # 图表尺寸设置
    FIGURE_WIDTH = 18
    FIGURE_HEIGHT = 12
    DPI = 150  # 降低DPI以避免图像过大
    
    # 子图间距设置
    SUBPLOT_HSPACE = 0.3
    SUBPLOT_WSPACE = 0.25
    
    # 设置matplotlib参数
    plt.rcParams['font.size'] = FONT_SIZE
    plt.rcParams['font.weight'] = FONT_WEIGHT
    plt.rcParams['axes.titleweight'] = FONT_WEIGHT
    plt.rcParams['axes.labelweight'] = FONT_WEIGHT
    plt.rcParams['axes.linewidth'] = 3.0  # 加粗边框到4磅
    plt.rcParams['grid.alpha'] = GRID_ALPHA
    
    # 创建图形和子图
    fig, axes = plt.subplots(2, 3, figsize=(FIGURE_WIDTH, FIGURE_HEIGHT), dpi=DPI)
    axes = axes.flatten()
    
    # 调整子图间距
    plt.subplots_adjust(hspace=SUBPLOT_HSPACE, wspace=SUBPLOT_WSPACE)
    
    # Plot individual spectra
    for i, result in enumerate(analysis_results):
        ax = axes[i]
        size = result['size']
        wl = result['wavelengths']
        intensity = result['intensities']
        peaks = result['peaks']
        
        # Plot original spectrum
        ax.plot(wl, intensity, 'k-', alpha=ALPHA, linewidth=LINE_WIDTH, label='Original')
        
        # Plot fitted peaks
        fitted_spectrum = np.zeros_like(wl)
        for j, peak in enumerate(peaks):
            # Handle different peak data formats
            if 'amplitude' in peak and 'sigma' in peak:
                # Standard format from spectrum_to_peaks_and_colours
                peak_curve = gaussian(wl, peak['amplitude'], peak['center'], peak['sigma'])
            else:
                # For 300nm double peaks, create Gaussian from FWHM
                sigma = peak['fwhm'] / 2.355 if 'fwhm' in peak else 50  # Default sigma
                # Estimate amplitude from brightness and sigma
                amplitude = peak.get('brightness', 1e-12) / (sigma * np.sqrt(2 * np.pi))
                peak_curve = gaussian(wl, amplitude, peak['center'], sigma)
            
            fitted_spectrum += peak_curve
            color_rgb = np.array(peak['colour']) / 255.0
            ax.plot(wl, peak_curve, '--', color=color_rgb, linewidth=LINE_WIDTH,
                   label=f'Peak {j+1}: {peak["center"]:.0f}nm')
        
        # Plot total fit
        ax.plot(wl, fitted_spectrum, 'r-', alpha=0.8, linewidth=LINE_WIDTH, label='Total fit')
        
        ax.set_title(f'{size} nm Peak Fit', 
                    fontsize=TITLE_FONT_SIZE, fontweight=FONT_WEIGHT,pad=10)
        ax.set_xlabel('Wavelength (nm)', fontsize=LABEL_FONT_SIZE, fontweight=FONT_WEIGHT)
        ax.set_ylabel('Intensity', fontsize=LABEL_FONT_SIZE, fontweight=FONT_WEIGHT)
        
        # 为300nm设置不透明的legend，其他保持默认
        if size == 300:
            ax.legend(fontsize=10, prop={'weight': FONT_WEIGHT}, framealpha=1.0, 
                     loc='lower center', bbox_to_anchor=(0.5, 0))
        else:
            ax.legend(fontsize=10, prop={'weight': FONT_WEIGHT})
        
        ax.grid(True, alpha=GRID_ALPHA, color=GRID_COLOR)
        
        # 设置科学计数法格式
        from matplotlib.ticker import ScalarFormatter
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_scientific(True)
        formatter.set_powerlimits((-3, 3))
        ax.yaxis.set_major_formatter(formatter)
        
        # 加粗刻度标签
        for tick in ax.get_xticklabels():
            tick.set_fontweight(FONT_WEIGHT)
            tick.set_fontsize(TICK_FONT_SIZE)
        for tick in ax.get_yticklabels():
            tick.set_fontweight(FONT_WEIGHT)
            tick.set_fontsize(TICK_FONT_SIZE)
    
    # Color comparison plot
    ax = axes[5]
    sizes = [r['size'] for r in analysis_results]
    brightnesses = [r['total_brightness'] for r in analysis_results]
    colors = [np.array(r['overall_color']) / 255.0 for r in analysis_results]
    
    # Use equally spaced x positions instead of actual sizes
    x_positions = range(len(sizes))
    
    for i, (size, brightness, color) in enumerate(zip(sizes, brightnesses, colors)):
        ax.scatter([x_positions[i]], [brightness], color=color, s=800, 
                  edgecolor='black', linewidth=3, alpha=1.0)  # 加粗边缘描线
    
    # Set x-axis ticks and labels to show particle sizes at equal intervals
    ax.set_xticks(x_positions)
    ax.set_xticklabels([f'{size}' for size in sizes])
    
    # 设置坐标轴范围
    ax.set_xlim(-0.5, len(sizes)-0.5)  # x轴范围：留出边距
    
    # 动态设置y轴范围，为最小值留出显示空间
    min_brightness = min(brightnesses)
    max_brightness = max(brightnesses)
    y_margin = (max_brightness - min_brightness) * 0.1  # 10%的边距
    ax.set_ylim(min_brightness - y_margin, max_brightness + y_margin)
    
    ax.set_xlabel('Particle Diameter (nm)')
    ax.set_ylabel('Total Brightness')
    ax.set_title('Color and Brightness', fontsize=TITLE_FONT_SIZE, fontweight=FONT_WEIGHT,pad=10)
    ax.grid(True, alpha=0)
    
    # 设置科学计数法格式
    from matplotlib.ticker import ScalarFormatter
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_scientific(True)
    formatter.set_powerlimits((-3, 3))
    ax.yaxis.set_major_formatter(formatter)
    
    plt.tight_layout()
    plt.savefig('1particle_spectrum_analysis.png', dpi=DPI, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    
    # 保存SVG版本
    plt.savefig('1particle_spectrum_analysis.svg', format='svg', dpi=DPI, 
                bbox_inches='tight')
    
    print("Plot saved to '1particle_spectrum_analysis.png'")
    print("SVG version saved to '1particle_spectrum_analysis.svg'")
    # plt.show()  # Commented out to avoid display issues

def create_color_summary_table(analysis_results):
    """Create a summary table of colors and peak information.
    
    Parameters
    ----------
    analysis_results : list
        List of analysis results for each particle size
    """
    print("\n" + "="*80)
    print("PARTICLE SCATTERING SPECTRUM ANALYSIS SUMMARY")
    print("="*80)
    
    for result in analysis_results:
        size = result['size']
        color = result['overall_color']
        brightness = result['total_brightness']
        n_peaks = result['n_peaks']
        
        print(f"\nParticle Size: {size} nm")
        print(f"Overall RGB Color: {color}")
        print(f"Total Brightness: {brightness:.2e}")
        print(f"Number of peaks detected: {n_peaks}")
        
        if result['peaks']:
            print("Peak details:")
            for i, peak in enumerate(result['peaks']):
                print(f"  Peak {i+1}: {peak['center']:.1f} nm, "
                      f"FWHM: {peak['fwhm']:.1f} nm, "
                      f"Color: {peak['colour']}, "
                      f"Brightness: {peak['brightness']:.2e}")
        print("-" * 40)

def main():
    """Main analysis function."""
    # Particle sizes to analyze
    particle_sizes = [150, 200, 300, 400, 600]
    
    # Analyze each particle size
    analysis_results = []
    
    print("Analyzing particle scattering spectra...")
    
    for size in particle_sizes:
        try:
            result = analyze_particle_size(size)
            analysis_results.append(result)
            print(f"✓ Analyzed {size} nm particles")
        except Exception as e:
            print(f"✗ Error analyzing {size} nm particles: {e}")
    
    if not analysis_results:
        print("No data could be analyzed!")
        return
    
    # Create visualizations
    plot_spectrum_analysis(analysis_results)
    
    # Print summary table
    create_color_summary_table(analysis_results)
    
    # Save results to file
    with open('1spectrum_analysis_results.txt', 'w') as f:
        f.write("Particle Scattering Spectrum Analysis Results\n")
        f.write("=" * 50 + "\n\n")
        
        for result in analysis_results:
            f.write(f"Particle Size: {result['size']} nm\n")
            f.write(f"RGB Color: {result['overall_color']}\n")
            f.write(f"Brightness: {result['total_brightness']:.2e}\n")
            f.write(f"Peaks detected: {result['n_peaks']}\n")
            
            for i, peak in enumerate(result['peaks']):
                f.write(f"  Peak {i+1}: {peak['center']:.1f} nm, "
                       f"FWHM: {peak['fwhm']:.1f} nm, "
                       f"RGB: {peak['colour']}\n")
            f.write("\n")
    
    print(f"\nResults saved to '1spectrum_analysis_results.txt'")
    print(f"Plot saved to '1particle_spectrum_analysis.png'")

if __name__ == '__main__':
    main()