import time
import subprocess
import functools
from typing import Callable, Dict, Any, List, Tuple
import json
import pandas as pd
from train_mace import train_mace
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List, Tuple
from mace.evaluate import eval_mace


def time_function(func: Callable, *args, **kwargs) -> Tuple[float, Any]:
    """
    Time a function call.
    
    Args:
        func: Function to time
        *args, **kwargs: Arguments to pass to the function
    
    Returns:
        Tuple of (execution_time_in_seconds, function_result)
    """
    start = time.perf_counter()
    result = func(*args, **kwargs)
    end = time.perf_counter()
    return end - start, result

def time_command(command: str, shell: bool = True) -> Tuple[float, subprocess.CompletedProcess]:
    """
    Time a command line execution.
    
    Args:
        command: Command string to execute
        shell: Whether to use shell (default True)
    
    Returns:
        Tuple of (execution_time_in_seconds, process_result)
    """
    start = time.perf_counter()
    result = subprocess.run(command, shell=shell, capture_output=True, text=True)
    end = time.perf_counter()
    return end - start, result

class ModelTimer:
    """Compare execution times of multiple models."""
    
    def __init__(self):
        self.results = {}
    
    def add_function(self, name: str, func: Callable, *args, **kwargs):
        """Add a function to benchmark."""
        self.results[name] = {
            'type': 'function',
            'func': func,
            'args': args,
            'kwargs': kwargs
        }
    def plot_results(self, timing_stats: Dict[str, Dict[str, float]], 
                     title: str = "Model Benchmark Results"):
        """
        Plot benchmark results directly from the timer.
        """
        # Extract data
        models = list(timing_stats.keys())
        avg_times = [timing_stats[m]['avg'] for m in models]
        min_times = [timing_stats[m]['min'] for m in models]
        max_times = [timing_stats[m]['max'] for m in models]
        
        # Sort by average time (fastest first)
        sorted_indices = np.argsort(avg_times)
        models = [models[i] for i in sorted_indices]
        avg_times = [avg_times[i] for i in sorted_indices]
        min_times = [min_times[i] for i in sorted_indices]
        max_times = [max_times[i] for i in sorted_indices]
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 7))
        
        # Color scheme
        colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(models)))
        
        # Create bars
        bars = ax.bar(models, avg_times, color=colors, edgecolor='black', 
                      linewidth=1.2, alpha=0.85, zorder=2)
        
        # Add error bars (min to max)
        errors = [[avg - min_t for avg, min_t in zip(avg_times, min_times)],
                  [max_t - avg for avg, max_t in zip(avg_times, max_times)]]
        ax.errorbar(models, avg_times, yerr=errors, fmt='none', 
                   ecolor='black', capsize=5, capthick=1.5, elinewidth=1.5, zorder=3)
        
        # Add value labels
        fastest_time = min(avg_times)
        for bar, avg, min_t, max_t in zip(bars, avg_times, min_times, max_times):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + (max(avg_times) * 0.01),
                    f'{avg:.3f}s', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        # Highlight fastest bar
        fastest_idx = np.argmin(avg_times)
        bars[fastest_idx].set_color('#2ecc71')
        bars[fastest_idx].set_edgecolor('darkgreen')
        bars[fastest_idx].set_linewidth(2)
        
        # Customize
        ax.set_xlabel('Model', fontsize=13, fontweight='bold')
        ax.set_ylabel('Time (seconds)', fontsize=13, fontweight='bold')
        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        
        plt.xticks(rotation=45, ha='right', fontsize=11)
        ax.grid(axis='y', alpha=0.3, linestyle='--', zorder=0)
        ax.set_axisbelow(True)
        ax.set_facecolor('#f8f9fa')
        
        # Add fastest model annotation
        """ax.annotate(f'★ Fastest: {fastest_time:.3f}s', 
                   xy=(0.98, 0.97), xycoords='axes fraction',
                   fontsize=11, fontweight='bold', ha='right', va='top',
                   bbox=dict(boxstyle='round', facecolor='#2ecc71', alpha=0.2))"""
        
        plt.tight_layout()
        plt.show()
        
        return fig, ax
    
    def add_command(self, name: str, command: str, shell: bool = True):
        """Add a command to benchmark."""
        self.results[name] = {
            'type': 'command',
            'command': command,
            'shell': shell
        }
    
    def run(self, num_runs: int = 1) -> Dict[str, Dict[str, float]]:
        """
        Run all benchmarks multiple times.
        
        Args:
            num_runs: Number of times to run each model for averaging
        
        Returns:
            Dictionary with timing statistics for each model
        """
        timing_stats = {}
        
        for name, config in self.results.items():
            print(f"\nBenchmarking: {name}")
            times = []
            
            for run in range(num_runs):
                print(f"  Run {run + 1}/{num_runs}...", end=" ", flush=True)
                
                if config['type'] == 'function':
                    elapsed, result = time_function(
                        config['func'], 
                        *config['args'], 
                        **config['kwargs']
                    )
                else:  # command
                    elapsed, result = time_command(
                        config['command'],
                        config['shell']
                    )
                
                times.append(elapsed)
                print(f"done in {elapsed:.4f} seconds")
            
            # Calculate statistics
            avg_time = sum(times) / len(times)
            min_time = min(times)
            max_time = max(times)
            
            timing_stats[name] = {
                'avg': avg_time,
                'min': min_time,
                'max': max_time,
                'times': times
            }
            
            print(f"  Average: {avg_time:.4f}s, Min: {min_time:.4f}s, Max: {max_time:.4f}s")
        
        return timing_stats
    
    def compare(self, num_runs: int = 1, plot: bool = False, 
                title: str = "Model Benchmark Results") -> Dict[str, Dict[str, float]]:
        """
        Run benchmarks and optionally plot results.
        
        Args:
            num_runs: Number of runs for each model
            plot: If True, automatically plot the results
            title: Title for the plot (if plot=True)
        
        Returns:
            Dictionary with timing statistics for each model
        """
        stats = self.run(num_runs)  # This runs the benchmarks
        
        if plot:
            self.plot_results(stats, title)
        
        return stats


# Example usage with your actual models
def example_usage():
    timer = ModelTimer()
    
    # Example 1: Add functions
    # timer.add_function("MACE, 1 layer", model_a_function, arg1, arg2)
    # timer.add_function("MACE, 2 layers", model_b_function, arg1, arg2)
    # timer.add_function("MACE, 3 layer", model_a_function, arg1, arg2)
    # timer.add_function("MACE, 4 layers", model_b_function, arg1, arg2)

    # Example 2: Add commands
    # timer.add_command("GAP(zeta = 1)", "python run_model.py --input data.xyz")
    #timer.add_command("GAP(zeta = 2)", "gap_fit energy_parameter_name=e_diff do_copy_at_file=F sparse_separate_file=T gp_file=GAP.joke.xml at_file=train.xyz default_sigma={0.008 0.04 0 0} gap={soap_turbo sparse_method=file sparse_file=train_sparse n_sparse=10 l_max=4 alpha_max={{7 7 7 7 7 7 7 7 7 7}} atom_sigma_r={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} atom_sigma_t={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} rcut_hard=5 rcut_soft=4 central_weight={{1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0}} zeta=2 delta=0.2 covariance_type=dot_product n_species=10 species_Z={{6 8 1 17 7 53 16 15 9 35}} central_index=1 add_species=F basis=poly3 compress_mode="trivial" : soap_turbo sparse_method=file sparse_file=train_sparse n_sparse=10 l_max=4 alpha_max={{7 7 7 7 7 7 7 7 7 7}} atom_sigma_r={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} atom_sigma_t={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} rcut_hard=5 rcut_soft=4 central_weight={{1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0}} zeta=2 delta=0.2 covariance_type=dot_product n_species=10 species_Z={{6 8 1 17 7 53 16 15 9 35}} central_index=2 add_species=F basis=poly3 compress_mode="trivial"} e0=0")
    # timer.add_command("GAP(zeta = 3)", "python run_model.py --input data.xyz")
    # timer.add_command("GAP(zeta = 4)", "python run_model.py --input data.xyz")
    # timer.add_command("GAP, descriptors on all atoms", "python run_model.py --input data.xyz")
    # timer.add_command("GAP, big dataset", "python run_model.py --input data.xyz")
    # timer.add_command("GAP, connectivity", "python run_model.py --input data.xyz")
    
    # Run comparison
    timer.compare(num_runs=1)


# More flexible version with warmup and detailed reporting
class DetailedModelTimer:
    """Advanced timer with warmup, detailed stats, and export."""
    
    def __init__(self):
        self.models = {}
    
    def register_model(self, name: str, run_func: Callable, warmup_func: Callable = None):
        """
        Register a model with its run function.
        
        Args:
            name: Model name
            run_func: Function that executes the model and returns result
            warmup_func: Optional function to run before timing (for JIT compilation)
        """
        self.models[name] = {
            'run': run_func,
            'warmup': warmup_func
        }
    
    def benchmark(self, num_runs: int = 1, num_warmup: int = 0) -> pd.DataFrame:
        """
        Run comprehensive benchmarks.
        
        Args:
            num_runs: Number of timing runs
            num_warmup: Number of warmup runs (excluded from timing)
        """
        
        results = []
        
        for name, model in self.models.items():
            print(f"\nBenchmarking {name}...")
            
            # Warmup
            if model['warmup']:
                print(f"  Warming up ({num_warmup} runs)...")
                for _ in range(num_warmup):
                    model['warmup']()
            elif model['run']:
                print(f"  Warming up ({num_warmup} runs)...")
                for _ in range(num_warmup):
                    model['run']()
            
            # Actual timing runs
            times = []
            for run in range(num_runs):
                start = time.perf_counter()
                result = model['run']()
                end = time.perf_counter()
                elapsed = end - start
                times.append(elapsed)
                print(f"  Run {run + 1}: {elapsed:.4f}s")
            
            # Statistics
            stats = {
                'model': name,
                'mean': np.mean(times),
                'std': np.std(times),
                'min': np.min(times),
                'max': np.max(times),
                'median': np.median(times),
                'runs': times
            }
            results.append(stats)
        
        return pd.DataFrame(results)


# Simple decorator for timing individual functions
def timer_decorator(func):
    """Decorator to time a function and print execution time."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        end = time.perf_counter()
        print(f"{func.__name__} took {end - start:.4f} seconds")
        return result
    return wrapper

def plot_results(self, timing_stats: Dict[str, Dict[str, float]], 
                     title: str = "Model Benchmark Results"):
        """
        Plot benchmark results directly from the timer.
        """
        # Extract data
        models = list(timing_stats.keys())
        avg_times = [timing_stats[m]['avg'] for m in models]
        min_times = [timing_stats[m]['min'] for m in models]
        max_times = [timing_stats[m]['max'] for m in models]
        
        # Sort by average time (fastest first)
        sorted_indices = np.argsort(avg_times)
        models = [models[i] for i in sorted_indices]
        avg_times = [avg_times[i] for i in sorted_indices]
        min_times = [min_times[i] for i in sorted_indices]
        max_times = [max_times[i] for i in sorted_indices]
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 7))
        
        # Color scheme
        colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(models)))
        
        # Create bars
        bars = ax.bar(models, avg_times, color=colors, edgecolor='black', 
                      linewidth=1.2, alpha=0.85, zorder=2)
        
        # Add error bars (min to max)
        errors = [[avg - min_t for avg, min_t in zip(avg_times, min_times)],
                  [max_t - avg for avg, max_t in zip(avg_times, max_times)]]
        ax.errorbar(models, avg_times, yerr=errors, fmt='none', 
                   ecolor='black', capsize=5, capthick=1.5, elinewidth=1.5, zorder=3)
        
        # Add value labels
        fastest_time = min(avg_times)
        for bar, avg, min_t, max_t in zip(bars, avg_times, min_times, max_times):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + (max(avg_times) * 0.01),
                    f'{avg:.3f}s', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        # Highlight fastest bar
        fastest_idx = np.argmin(avg_times)
        bars[fastest_idx].set_color('#2ecc71')
        bars[fastest_idx].set_edgecolor('darkgreen')
        bars[fastest_idx].set_linewidth(2)
        
        # Customize
        ax.set_xlabel('Model', fontsize=13, fontweight='bold')
        ax.set_ylabel('Time (seconds)', fontsize=13, fontweight='bold')
        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        
        xticks(rotation=45, ha='right', fontsize=11)
        ax.grid(axis='y', alpha=0.3, linestyle='--', zorder=0)
        ax.set_axisbelow(True)
        ax.set_facecolor('#f8f9fa')
        
        # Add fastest model annotation
        ax.annotate(f'★ Fastest: {fastest_time:.3f}s', 
                   xy=(0.98, 0.97), xycoords='axes fraction',
                   fontsize=11, fontweight='bold', ha='right', va='top',
                   bbox=dict(boxstyle='round', facecolor='#2ecc71', alpha=0.2))
        
        plt.tight_layout()
        plt.show()
        
        return fig, ax
# Quick comparison for two functions
def quick_compare(func1: Callable, func2: Callable, name1: str = "Model 1", name2: str = "Model 2", num_runs: int = 1):
    """Quickly compare two functions."""
    times1 = []
    times2 = []
    
    print(f"Running {num_runs} iterations each...")
    
    for i in range(num_runs):
        # Time function 1
        start = time.perf_counter()
        func1()
        times1.append(time.perf_counter() - start)
        
        # Time function 2
        start = time.perf_counter()
        func2()
        times2.append(time.perf_counter() - start)
    
    avg1 = sum(times1) / num_runs
    avg2 = sum(times2) / num_runs
    
    print(f"\n{name1}: {avg1:.4f}s average")
    print(f"{name2}: {avg2:.4f}s average")
    print(f"Ratio: {avg1/avg2:.2f}x" if avg1 > avg2 else f"Ratio: {avg2/avg1:.2f}x")

    def plot_benchmark_results(timing_stats: Dict[str, Dict[str, float]], 
                          title: str = "Model Benchmark Results",
                          figsize: tuple = (12, 7),
                          color: str = "steelblue",
                          show_error_bars: bool = True):
        """
        Create a beautiful bar chart from timer.compare() output.
    
        Args:
        timing_stats: The dictionary returned by timer.compare()
        title: Chart title
        figsize: Figure size (width, height)
        color: Bar color or colormap name
        show_error_bars: Show min/max error bars
        """
        # Extract data
        models = list(timing_stats.keys())
        avg_times = [timing_stats[m]['avg'] for m in models]
        min_times = [timing_stats[m]['min'] for m in models]
        max_times = [timing_stats[m]['max'] for m in models]
    
        # Sort by average time (fastest first)
        sorted_indices = np.argsort(avg_times)
        models = [models[i] for i in sorted_indices]
        avg_times = [avg_times[i] for i in sorted_indices]
        min_times = [min_times[i] for i in sorted_indices]
        max_times = [max_times[i] for i in sorted_indices]
    
        # Create figure
        fig, ax = plt.subplots(figsize=figsize)
    
        # Color scheme
        if isinstance(color, str) and color in plt.colormaps():
            colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(models)))
        else:
            colors = [color] * len(models)
    
        # Create bars
        bars = ax.bar(models, avg_times, color=colors, edgecolor='black', 
                  linewidth=1.2, alpha=0.85, zorder=2)
    
        # Add error bars (min to max)
        if show_error_bars:
            errors = [[avg - min_t for avg, min_t in zip(avg_times, min_times)],
                  [max_t - avg for avg, max_t in zip(avg_times, max_times)]]
            ax.errorbar(models, avg_times, yerr=errors, fmt='none', 
                   ecolor='black', capsize=5, capthick=1.5, elinewidth=1.5, zorder=3)
    
        # Add value labels on top of bars
        for bar, avg, min_t, max_t in zip(bars, avg_times, min_times, max_times):
            height = bar.get_height()
            # Average label
            ax.text(bar.get_x() + bar.get_width()/2., height + (max(avg_times) * 0.01),
                f'{avg:.3f}s', ha='center', va='bottom', fontsize=10, fontweight='bold')
            # Range label (smaller, below average)
            ax.text(bar.get_x() + bar.get_width()/2., height - (max(avg_times) * 0.02),
                f'[{min_t:.3f}–{max_t:.3f}]', ha='center', va='top', 
                fontsize=7, alpha=0.7, fontstyle='italic')
    
        # Find fastest model
        fastest_idx = np.argmin(avg_times)
        fastest_model = models[fastest_idx]
        fastest_time = avg_times[fastest_idx]
    
        # Add speedup labels on x-axis
        for i, (model, avg) in enumerate(zip(models, avg_times)):
            speedup = avg / fastest_time
            if model != fastest_model:
                ax.text(i, -max(avg_times) * 0.05, f'{speedup:.1f}x', 
                    ha='center', va='top', fontsize=9, color='red', fontweight='bold')
    
        # Highlight fastest bar
        bars[fastest_idx].set_color('#2ecc71')
        bars[fastest_idx].set_edgecolor('darkgreen')
        bars[fastest_idx].set_linewidth(2)
    
        # Customize axes
        ax.set_xlabel('Model', fontsize=13, fontweight='bold')
        ax.set_ylabel('Time (seconds)', fontsize=13, fontweight='bold')
        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    
        # Rotate x-axis labels
        plt.xticks(rotation=45, ha='right', fontsize=11)
        plt.yticks(fontsize=11)
    
        # Add grid
        ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.7, zorder=0)
        ax.set_axisbelow(True)
    
        # Add subtle background
        ax.set_facecolor('#f8f9fa')
        fig.patch.set_facecolor('white')
    
        # Add annotation for fastest model
        ax.annotate(f'★ Fastest: {fastest_time:.3f}s', 
               xy=(0.98, 0.97), xycoords='axes fraction',
               fontsize=11, fontweight='bold',
               ha='right', va='top',
               bbox=dict(boxstyle='round', facecolor='#2ecc71', alpha=0.2))
    
        # Adjust layout
        plt.tight_layout()
    
        return fig, ax





# Example: Compare different ML models
if __name__ == "__main__":
    # Example model functions (replace with your actual models)
    def model_light():
        time.sleep(0.1)  # Simulate light model
        return "result"
    
    def model_heavy():
        time.sleep(0.3)  # Simulate heavy model
        return "result"
    
    def model_medium():
        time.sleep(0.2)
        return "result"
    
    # Method 1: Simple comparison
    timer = ModelTimer()
    timer.add_command("GAP(zeta = 2)", """gap_fit energy_parameter_name=e_diff do_copy_at_file=F sparse_separate_file=T gp_file=GAP.joke.xml at_file=train.xyz default_sigma={0.008 0.04 0 0} gap={soap_turbo sparse_method=random n_sparse=10 l_max=4 alpha_max={{7 7 7 7 7 7 7 7 7 7}} atom_sigma_r={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} atom_sigma_t={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} rcut_hard=5 rcut_soft=4 central_weight={{1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0}} zeta=2 delta=0.2 covariance_type=dot_product n_species=10 species_Z={{6 8 1 17 7 53 16 15 9 35}} central_index=1 add_species=F basis=poly3 compress_mode="trivial" : soap_turbo sparse_method=random n_sparse=10 l_max=4 alpha_max={{7 7 7 7 7 7 7 7 7 7}} atom_sigma_r={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} atom_sigma_t={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} rcut_hard=5 rcut_soft=4 central_weight={{1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0}} zeta=2 delta=0.2 covariance_type=dot_product n_species=10 species_Z={{6 8 1 17 7 53 16 15 9 35}} central_index=2 add_species=F basis=poly3 compress_mode="trivial"} e0=0""")
    timer.add_command("GAP(zeta = 1)", """gap_fit energy_parameter_name=e_diff do_copy_at_file=F sparse_separate_file=T gp_file=GAP.joke.xml at_file=train.xyz default_sigma={0.008 0.04 0 0} gap={soap_turbo sparse_method=random n_sparse=10 l_max=4 alpha_max={{7 7 7 7 7 7 7 7 7 7}} atom_sigma_r={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} atom_sigma_t={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} rcut_hard=5 rcut_soft=4 central_weight={{1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0}} zeta=1 delta=0.2 covariance_type=dot_product n_species=10 species_Z={{6 8 1 17 7 53 16 15 9 35}} central_index=1 add_species=F basis=poly3 compress_mode="trivial" : soap_turbo sparse_method=random n_sparse=10 l_max=4 alpha_max={{7 7 7 7 7 7 7 7 7 7}} atom_sigma_r={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} atom_sigma_t={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} rcut_hard=5 rcut_soft=4 central_weight={{1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0}} zeta=1 delta=0.2 covariance_type=dot_product n_species=10 species_Z={{6 8 1 17 7 53 16 15 9 35}} central_index=2 add_species=F basis=poly3 compress_mode="trivial"} e0=0""")
    timer.add_command("GAP(zeta = 3)", """gap_fit energy_parameter_name=e_diff do_copy_at_file=F sparse_separate_file=T gp_file=GAP.joke.xml at_file=train.xyz default_sigma={0.008 0.04 0 0} gap={soap_turbo sparse_method=random n_sparse=10 l_max=4 alpha_max={{7 7 7 7 7 7 7 7 7 7}} atom_sigma_r={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} atom_sigma_t={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} rcut_hard=5 rcut_soft=4 central_weight={{1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0}} zeta=3 delta=0.2 covariance_type=dot_product n_species=10 species_Z={{6 8 1 17 7 53 16 15 9 35}} central_index=1 add_species=F basis=poly3 compress_mode="trivial" : soap_turbo sparse_method=random n_sparse=10 l_max=4 alpha_max={{7 7 7 7 7 7 7 7 7 7}} atom_sigma_r={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} atom_sigma_t={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} rcut_hard=5 rcut_soft=4 central_weight={{1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0}} zeta=3 delta=0.2 covariance_type=dot_product n_species=10 species_Z={{6 8 1 17 7 53 16 15 9 35}} central_index=2 add_species=F basis=poly3 compress_mode="trivial"} e0=0""")
    timer.add_command("GAP(zeta = 4)", """gap_fit energy_parameter_name=e_diff do_copy_at_file=F sparse_separate_file=T gp_file=GAP.joke.xml at_file=train.xyz default_sigma={0.008 0.04 0 0} gap={soap_turbo sparse_method=random n_sparse=10 l_max=4 alpha_max={{7 7 7 7 7 7 7 7 7 7}} atom_sigma_r={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} atom_sigma_t={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} rcut_hard=5 rcut_soft=4 central_weight={{1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0}} zeta=4 delta=0.2 covariance_type=dot_product n_species=10 species_Z={{6 8 1 17 7 53 16 15 9 35}} central_index=1 add_species=F basis=poly3 compress_mode="trivial" : soap_turbo sparse_method=random n_sparse=10 l_max=4 alpha_max={{7 7 7 7 7 7 7 7 7 7}} atom_sigma_r={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} atom_sigma_t={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} rcut_hard=5 rcut_soft=4 central_weight={{1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0}} zeta=4 delta=0.2 covariance_type=dot_product n_species=10 species_Z={{6 8 1 17 7 53 16 15 9 35}} central_index=2 add_species=F basis=poly3 compress_mode="trivial"} e0=0""")
    timer.add_command("CIGIN","cd ../CIGIN/CIGIN_V2 && python main.py && cd ../../new")
    timer.add_command("CIGIN, bond lengths","cd ../CIGIN/CIGIN_V2 && python main2.py && cd ../../new")
    
    #timer.compare(num_runs=5)
      # Example 1: Add functions
    timer.add_function("MACE, 1 layer", train_mace, config_file_path = "config3.yml")
    timer.add_function("MACE, 2 layers",train_mace,config_file_path ="config.yml") 
    timer.add_function("MACE, 3 layers", train_mace, config_file_path ="config2.yml")

    # Example 2: Add commands
    timer.add_command("GAP, descriptors on all atoms", """gap_fit energy_parameter_name=e_diff do_copy_at_file=F sparse_separate_file=T gp_file=GAP.joke.xml at_file=train.xyz default_sigma={0.008 0.04 0 0} gap={soap_turbo sparse_method=random n_sparse=10 l_max=4 alpha_max={{7 7 7 7 7 7 7 7 7 7}} atom_sigma_r={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} atom_sigma_t={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} rcut_hard=5 rcut_soft=4 central_weight={{1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0}} zeta=3 delta=0.2 covariance_type=dot_product n_species=10 species_Z={{6 8 1 17 7 53 16 15 9 35}} add_species=T basis=poly3 compress_mode="trivial"} e0=0""")
    timer.add_command("GAP, big dataset", """gap_fit energy_parameter_name=e_diff do_copy_at_file=F sparse_separate_file=T gp_file=GAP.joke.xml at_file=train_ext.xyz default_sigma={0.008 0.04 0 0} gap={soap_turbo sparse_method=random n_sparse=100 l_max=4 alpha_max={{7 7 7 7 7 7 7 7 7 7}} atom_sigma_r={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} atom_sigma_t={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} rcut_hard=5 rcut_soft=4 central_weight={{1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0}} zeta=2 delta=0.2 covariance_type=dot_product n_species=10 species_Z={{6 8 1 17 7 53 16 15 9 35}} central_index=1 add_species=F basis=poly3 compress_mode="trivial" : soap_turbo sparse_method=random n_sparse=100 l_max=4 alpha_max={{7 7 7 7 7 7 7 7 7 7}} atom_sigma_r={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} atom_sigma_t={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} rcut_hard=5 rcut_soft=4 central_weight={{1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0}} zeta=2 delta=0.2 covariance_type=dot_product n_species=10 species_Z={{6 8 1 17 7 53 16 15 9 35}} central_index=2 add_species=F basis=poly3 compress_mode="trivial"} e0=0""")
    # timer.add_command("GAP, connectivity", "python run_model.py --input data.xyz")

    # Run comparison AND plot automatically
    results = timer.compare(num_runs=1, plot=True)
    
    # Or run without plot
    # results = timer.compare(num_runs=3, plot=False)
    
    print("\nResults:", results)
    plt.savefig("benchmark_bar_chart.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    # Method 2: Quick compare
    #quick_compare(model_light, model_heavy, "Light Model", "Heavy Model")
    
    # Method 3: Command line comparison
    # timer.add_command("External Program", "python external_script.py")
