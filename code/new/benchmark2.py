import time
import subprocess
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List, Tuple, Callable, Optional
import pandas as pd
import os
import sys
from mace.cli.eval_configs import main as mace_eval_configs_main
from train_mace import train_mace

# Import analyzeOne from analyze.py
# This works for single models (not committees)
from analyze import analyzeOne2, analyzeOne 

def eval_mace(configs, model, output):
        sys.argv = ["program", "--configs", configs, "--model", model, "--output", output]
        mace_eval_configs_main()

class ModelBenchmark:
    """
    Benchmark models by measuring training time, evaluation time, and performance.
    """
    
    def __init__(self):
        self.models = {}
    
    
    
    def add_model(self, name: str, train_func: Callable, eval_func: Callable, 
                  train_args: tuple = (), eval_args: tuple = (),
                  performance_metric: str = "MAE (kcal/mol)"):
        """
        Add a model to benchmark.
        
        Args:
            name: Model name
            train_func: Function to train the model
            eval_func: Function to evaluate the model (returns performance metric)
            train_args: Arguments for train_func
            eval_args: Arguments for eval_func
            performance_metric: Name of the performance metric
        """
        self.models[name] = {
            'train_func': train_func,
            'eval_func': eval_func,
            'train_args': train_args,
            'eval_args': eval_args,
            'performance_metric': performance_metric
        }
    
    def add_analyze_model(self, name: str, train_func: Callable, 
                          folder: str, test_file: str, energy_key: str,
                          train_args: tuple = (),
                          performance_metric: str = "MAE (kcal/mol)"):
        """
        Add a model that uses analyzeOne() from analyze.py for evaluation.
        
        Args:
            name: Model name
            train_func: Function to train the model
            folder: Folder containing predictions
            test_file: Test file path
            energy_key: Energy key for reference energies
            train_args: Arguments for train_func
            performance_metric: Name of the performance metric
        """
        def eval_func():
            mae = analyzeOne2(folder, test_file, energy_key)
            return mae
        
        self.add_model(
            name=name,
            train_func=train_func,
            eval_func=eval_func,
            train_args=train_args,
            eval_args=(),
            performance_metric=performance_metric
        )
    
    def add_gap_model(self, name: str, 
                  train_cmd: str, 
                  xml_file: str,
                  test_file: str, 
                  energy_key: str,
                  performance_metric: str = "MAE (kcal/mol)"):
        """
        Add a GAP model that uses analyzeOne() for evaluation.
        analyzeOne takes the XML file directly.
        """
        def train_func():
            # ====== Use the correct gap_fit ======
            gap_fit_path = "/Users/aapohaavisto/QUIP/builddir/src/Programs/gap_fit"
            fixed_train_cmd = train_cmd.replace("gap_fit", gap_fit_path)
        
            # Run the training command
            print(f"\n>>> Training {name}...")
            result = subprocess.run(fixed_train_cmd, shell=True, capture_output=True, text=True)
        
            if result.stdout:
                print(result.stdout)
            if result.stderr:
                print(result.stderr)
        
            if result.returncode != 0:
                print(f"ERROR: Training failed with code {result.returncode}")
                return result.returncode
        
            return result.returncode
    
        def eval_func():
            # analyzeOne takes the XML file directly
            print(f"\n>>> Analyzing with analyzeOne: xml_file={xml_file}, test_file={test_file}")
            mae,std = analyzeOne2(xml_file, test_file, energy_key)
            print(f">>> MAE returned: {mae}")
            return mae
    
        self.add_model(
        name=name,
        train_func=train_func,
        eval_func=eval_func,
        train_args=(),
        eval_args=(),
        performance_metric=performance_metric
        )
    
    def add_mace_model(self, name: str,
                       folder: str, test_file: str, energy_key: str,
                       config_path: str,
                       real_folder: str,
                       performance_metric: str = "MAE (kcal/mol)"
                       ):
        """
        Add a MACE model that uses analyzeOne() for evaluation.
        
        Args:
            name: Model name
            train_func: Function to train the MACE model
            folder: Folder containing predictions
            test_file: Test file path
            energy_key: Energy key for reference energies
            train_args: Arguments for train_func
            performance_metric: Name of the performance metric
        """
        def train_func():
            # Navigate to CIGIN folder and run main.py
            train_mace(config_path)

        def eval_func():
            eval_mace(configs="test.xyz",
                model=f"{real_folder}/mace_run_0_run-123_stagetwo.model",
                output=folder)
            mae,std = analyzeOne(folder, test_file, energy_key)
            return mae
        
        self.add_model(
            name=name,
            train_func=train_func,
            eval_func=eval_func,
            train_args=(),
            eval_args=(),
            performance_metric=performance_metric
        )
    
    def add_cigin_model(self, name: str,
                        train_script: str, 
                        cigin_dir: str,
                        test_file: str,
                        energy_key: str,
                        train_args: tuple = (),
                        predict_script: str = "predict.py",
                        performance_metric: str = "MAE (kcal/mol)"):
        """
        Add a CIGIN model trained by calling main.py in the CIGIN folder.
        
        Args:
            name: Model name
            cigin_dir: Path to the CIGIN folder
            test_file: Test file path
            energy_key: Energy key for reference energies
            train_args: Arguments for train_func
            predict_script: Path to predict.py (default: "predict.py")
            performance_metric: Name of the performance metric
        """
        def train_func():
            # Navigate to CIGIN folder and run main.py
            cmd = f"cd {cigin_dir} && python {train_script}"
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            print(result.stdout)
            if result.stderr:
                print(result.stderr)
            return result.returncode
        
        def eval_func():
            # Run predict.py in the CIGIN folder
            cmd = f"cd {cigin_dir} && python {predict_script}"
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            # The last line of predict.py should print the MAE
            output_lines = result.stdout.strip().split('\n')
            last_line = output_lines[-1] if output_lines else ""
            # Try to extract a number from the last line
            try:
                import re
                numbers = re.findall(r"[-+]?\d*\.?\d+", last_line)
                if numbers:
                    return float(numbers[-1])
            except:
                pass
            return float('nan')
        
        self.add_model(
            name=name,
            train_func=train_func,
            eval_func=eval_func,
            train_args=(),
            eval_args=(),
            performance_metric=performance_metric
        )
    
    def benchmark(self, num_runs: int = 1, warmup: int = 0) -> pd.DataFrame:
        """
        Run benchmarks for all models.
        
        Args:
            num_runs: Number of times to run each model
            warmup: Number of warmup runs (excluded from timing)
        
        Returns:
            DataFrame with results
        """
        results = []
        
        for name, model in self.models.items():
            print(f"\n{'='*50}")
            print(f"Benchmarking: {name}")
            print(f"{'='*50}")
            
            train_times = []
            eval_times = []
            performances = []
            
            # Warmup
            for w in range(warmup):
                print(f"  Warmup {w+1}/{warmup}...")
                if model['train_args']:
                    model['train_func'](*model['train_args'])
                else:
                    model['train_func']()
            
            # Actual runs
            for run in range(num_runs):
                print(f"  Run {run+1}/{num_runs}...")
                
                # Train
                start = time.perf_counter()
                if model['train_args']:
                    train_result = model['train_func'](*model['train_args'])
                else:
                    train_result = model['train_func']()
                train_time = time.perf_counter() - start
                train_times.append(train_time)
                print(f"    Training: {train_time:.4f}s")
                
                # Evaluate
                start = time.perf_counter()
                if model['eval_args']:
                    performance = model['eval_func'](*model['eval_args'])
                else:
                    performance = model['eval_func']()
                eval_time = time.perf_counter() - start
                eval_times.append(eval_time)
                performances.append(performance)
                print(f"    Evaluation: {eval_time:.4f}s")
                print(f"    Performance: {performance:.4f} {model['performance_metric']}")
            
            # Statistics
            results.append({
                'model': name,
                'train_time_mean': np.mean(train_times),
                'train_time_std': np.std(train_times),
                'eval_time_mean': np.mean(eval_times),
                'eval_time_std': np.std(eval_times),
                'total_time_mean': np.mean(train_times) + np.mean(eval_times),
                'performance_mean': np.mean(performances),
                'performance_std': np.std(performances),
                'train_times': train_times,
                'eval_times': eval_times,
                'performances': performances,
                'performance_metric': model['performance_metric']
            })
        
        return pd.DataFrame(results)
    
    def plot_results(self, results: pd.DataFrame, 
                     title: str = "Model Performance vs Time",
                     figsize: tuple = (14, 8)):
        """
        Plot performance vs time for all models.
        
        Args:
            results: DataFrame from benchmark()
            title: Plot title
            figsize: Figure size
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        models = results['model'].tolist()
        total_times = results['total_time_mean'].tolist()
        performances = results['performance_mean'].tolist()
        perf_stds = results['performance_std'].tolist()
        train_times = results['train_time_mean'].tolist()
        eval_times = results['eval_time_mean'].tolist()
        
        # Sort by performance (best performance first)
        sorted_indices = np.argsort(performances)
        models_sorted = [models[i] for i in sorted_indices]
        performances_sorted = [performances[i] for i in sorted_indices]
        perf_stds_sorted = [perf_stds[i] for i in sorted_indices]
        total_times_sorted = [total_times[i] for i in sorted_indices]
        train_times_sorted = [train_times[i] for i in sorted_indices]
        eval_times_sorted = [eval_times[i] for i in sorted_indices]
        
        # Color scheme
        colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(models)))
        
        # Plot 1: Performance bars with time annotation
        bars = ax1.bar(models_sorted, performances_sorted, 
                      yerr=perf_stds_sorted if any(perf_stds_sorted) else None,
                      color=colors, edgecolor='black', linewidth=1.2, 
                      alpha=0.85, capsize=5)
        
        # Add time labels on top of performance bars
        for bar, total_time, train_time, eval_time in zip(bars, total_times_sorted, 
                                                          train_times_sorted, eval_times_sorted):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + max(performances)*0.02,
                    f'{total_time:.2f}s total\n({train_time:.2f}s train, {eval_time:.2f}s eval)',
                    ha='center', va='bottom', fontsize=8)
        
        # Highlight best performer
        best_idx = np.argmin(performances_sorted)
        bars[best_idx].set_color('#2ecc71')
        bars[best_idx].set_edgecolor('darkgreen')
        bars[best_idx].set_linewidth(2)
        
        ax1.set_xlabel('Model', fontsize=12, fontweight='bold')
        ax1.set_ylabel(results.iloc[0]['performance_metric'], fontsize=12, fontweight='bold')
        ax1.set_title('Model Performance', fontsize=14, fontweight='bold')
        ax1.grid(axis='y', alpha=0.3, linestyle='--')
        ax1.set_axisbelow(True)
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # Annotate best model
        best_model = models_sorted[best_idx]
        best_perf = performances_sorted[best_idx]
        ax1.annotate(f'★ Best: {best_perf:.3f}',
                    xy=(0.98, 0.97), xycoords='axes fraction',
                    fontsize=10, fontweight='bold', ha='right', va='top',
                    bbox=dict(boxstyle='round', facecolor='#2ecc71', alpha=0.2))
        
        # Plot 2: Time breakdown (stacked bar)
        x = np.arange(len(models_sorted))
        width = 0.6
        
        ax2.bar(x, train_times_sorted, width, label='Training Time', 
                color='#3498db', alpha=0.8, edgecolor='black', linewidth=0.5)
        ax2.bar(x, eval_times_sorted, width, bottom=train_times_sorted,
                label='Evaluation Time', color='#e74c3c', alpha=0.8, 
                edgecolor='black', linewidth=0.5)
        
        # Add total time labels on top
        for i, (total_time, train_time, eval_time) in enumerate(zip(total_times_sorted, 
                                                                     train_times_sorted, eval_times_sorted)):
            ax2.text(i, total_time + max(total_times)*0.02,
                    f'{total_time:.2f}s',
                    ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        ax2.set_xlabel('Model', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Time (seconds)', fontsize=12, fontweight='bold')
        ax2.set_title('Time Breakdown', fontsize=14, fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(models_sorted, rotation=45, ha='right')
        ax2.legend(loc='upper right', framealpha=0.9)
        ax2.grid(axis='y', alpha=0.3, linestyle='--')
        ax2.set_axisbelow(True)
        
        # Overall title
        fig.suptitle(title, fontsize=16, fontweight='bold', y=1.02)
        
        plt.tight_layout()
        
        return fig, (ax1, ax2)
    
    def plot_scatter(self, results: pd.DataFrame,
                     title: str = "Performance vs Time Scatter",
                     figsize: tuple = (10, 8)):
        """
        Create a scatter plot of performance vs total time.
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        total_times = results['total_time_mean'].tolist()
        performances = results['performance_mean'].tolist()
        perf_stds = results['performance_std'].tolist()
        models = results['model'].tolist()
        
        # Color by performance (better performance = greener)
        scatter = ax.scatter(total_times, performances, s=200, 
                            c=performances, cmap='RdYlGn_r',
                            edgecolor='black', linewidth=1.5, zorder=2)
        #plt.colorbar(scatter, ax=ax, label='Performance (lower is better)')
        
        # Add labels
        for i, model in enumerate(models):
            ax.annotate(model, (total_times[i], performances[i]),
                       xytext=(5, 5), textcoords='offset points',
                       fontsize=12, fontweight='bold')
        
        # Add error bars
        if any(perf_stds):
            ax.errorbar(total_times, performances, yerr=perf_stds,
                       fmt='none', ecolor='gray', alpha=0.5, capsize=3)
        
        ax.set_xlabel('Total Time (seconds)', fontsize=16, fontweight='bold')
        ax.set_ylabel(results.iloc[0]['performance_metric'], fontsize=16, fontweight='bold')
        ax.set_title(title, fontsize=16, fontweight='bold')
        
        # Add quadrant lines
        avg_time = np.mean(total_times)
        avg_perf = np.mean(performances)
        #ax.axvline(avg_time, color='gray', linestyle='--', alpha=0.5, label='Average Time')
        #ax.axhline(avg_perf, color='gray', linestyle='--', alpha=0.5, label='Average Performance')
        
        # Annotate quadrants
        """ax.text(avg_time + max(total_times)*0.05, avg_perf + max(performances)*0.05,
                'Slow & Poor', fontsize=9, color='red', alpha=0.5)
        ax.text(0.02, avg_perf + max(performances)*0.05,
                'Fast & Poor', fontsize=9, color='orange', alpha=0.5,
                transform=ax.transAxes)
        ax.text(0.02, 0.02,
                'Fast & Good', fontsize=9, color='green', alpha=0.5,
                transform=ax.transAxes)
        ax.text(avg_time + max(total_times)*0.05, 0.02,
                'Slow & Good', fontsize=9, color='blue', alpha=0.5,
                transform=ax.transAxes)"""
        
        ax.legend(loc='upper left', framealpha=0.9)
        ax.grid(alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)
        
        plt.tight_layout()
        
        return fig, ax


# Example usage
def example_usage():
    bench = ModelBenchmark()
    
    # ============================================
    # GAP models using analyzeOne() from analyze.py
    # ============================================
    
   #bench.add_gap_model(
    #    name="GAP (zeta=1)",
     #   train_cmd="""gap_fit energy_parameter_name=e_diff do_copy_at_file=F sparse_separate_file=T gp_file=GAP.zeta1.xml at_file=train.xyz default_sigma={0.008 0.04 0 0} gap={soap_turbo sparse_method=random n_sparse=10 l_max=4 alpha_max={{7 7 7 7 7 7 7 7 7 7}} atom_sigma_r={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} atom_sigma_t={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} rcut_hard=5 rcut_soft=4 central_weight={{1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0}} zeta=1 delta=0.2 covariance_type=dot_product n_species=10 species_Z={{6 8 1 17 7 53 16 15 9 35}} central_index=1 add_species=F basis=poly3 compress_mode="trivial" : soap_turbo sparse_method=random n_sparse=10 l_max=4 alpha_max={{7 7 7 7 7 7 7 7 7 7}} atom_sigma_r={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} atom_sigma_t={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} rcut_hard=5 rcut_soft=4 central_weight={{1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0}} zeta=1 delta=0.2 covariance_type=dot_product n_species=10 species_Z={{6 8 1 17 7 53 16 15 9 35}} central_index=2 add_species=F basis=poly3 compress_mode="trivial"} e0=0""",
      #  xml_file="GAP.zeta1.xml",
       # test_file="test.xyz",
        #energy_key="e_diff"
    #)
    
    #bench.add_gap_model(
     #   name="GAP (zeta=2)",
      #  train_cmd="""gap_fit energy_parameter_name=e_diff do_copy_at_file=F sparse_separate_file=T gp_file=GAP.zeta2.xml at_file=train.xyz default_sigma={0.008 0.04 0 0} gap={soap_turbo sparse_method=random n_sparse=10 l_max=4 alpha_max={{7 7 7 7 7 7 7 7 7 7}} atom_sigma_r={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} atom_sigma_t={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} rcut_hard=5 rcut_soft=4 central_weight={{1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0}} zeta=2 delta=0.2 covariance_type=dot_product n_species=10 species_Z={{6 8 1 17 7 53 16 15 9 35}} central_index=1 add_species=F basis=poly3 compress_mode="trivial" : soap_turbo sparse_method=random n_sparse=10 l_max=4 alpha_max={{7 7 7 7 7 7 7 7 7 7}} atom_sigma_r={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} atom_sigma_t={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} rcut_hard=5 rcut_soft=4 central_weight={{1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0}} zeta=2 delta=0.2 covariance_type=dot_product n_species=10 species_Z={{6 8 1 17 7 53 16 15 9 35}} central_index=2 add_species=F basis=poly3 compress_mode="trivial"} e0=0""",
       # xml_file="GAP.zeta2.xml",
        #test_file="test.xyz",
        #energy_key="e_diff"
    #)

    #bench.add_gap_model(
     #   name="GAP (big dataset)",
      #  train_cmd="""gap_fit energy_parameter_name=energy2 do_copy_at_file=F sparse_separate_file=T gp_file=GAP.big.xml at_file=train_big.xyz default_sigma={0.008 0.04 0 0} gap={soap_turbo sparse_method=random n_sparse=10 l_max=4 alpha_max={{7 7 7 7 7 7 7 7 7 7}} atom_sigma_r={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} atom_sigma_t={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} rcut_hard=5 rcut_soft=4 central_weight={{1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0}} zeta=2 delta=0.2 covariance_type=dot_product n_species=10 species_Z={{6 8 1 17 7 53 16 15 9 35}} central_index=1 add_species=F basis=poly3 compress_mode="trivial" : soap_turbo sparse_method=random n_sparse=10 l_max=4 alpha_max={{7 7 7 7 7 7 7 7 7 7}} atom_sigma_r={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} atom_sigma_t={{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}} rcut_hard=5 rcut_soft=4 central_weight={{1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0}} zeta=2 delta=0.2 covariance_type=dot_product n_species=10 species_Z={{6 8 1 17 7 53 16 15 9 35}} central_index=2 add_species=F basis=poly3 compress_mode="trivial"} e0=0""",
       # xml_file="GAP.big.xml",
        #test_file="test_big.xyz",
        #energy_key="energy2"
    #)
    
    # ============================================
    # MACE models using analyzeOne() from analyze.py
    # ============================================
    
    
    
    """bench.add_mace_model(
         name="MACE (1 layer)",
         folder="MACE_1layer.xyz",
         test_file="test.xyz",
         energy_key="e_diff",
         config_path=("../mace/config.yml")
     )"""
    
    bench.add_mace_model(
         name="MACE (2 layers)",
         folder="MACE_2layer.xyz",
         test_file="test.xyz",
         energy_key="e_diff",
         config_path=("../mace/config2.yml"),
         real_folder="mace_models_1"
     )
    
    bench.add_mace_model(
         name="MACE (3 layers)",
         folder="MACE_3layer.xyz",
         test_file="test.xyz",
         energy_key="e_diff",
         config_path=("../mace/config3.yml"),
         real_folder="mace_models_2"
     )
    
    # ============================================
    # CIGIN trained by calling main.py
    # ============================================
    
    bench.add_cigin_model(
        name="CIGIN",
        train_script="main.py",
        cigin_dir="../CIGIN/CIGIN_V2",  # Path to CIGIN folder
        test_file="test.xyz",
        energy_key="e_diff",
        predict_script="predict.py",  # Script that prints MAE as last line
        performance_metric="MAE (kcal/mol)"
    )

    bench.add_cigin_model(
        name="CIGIN (with bond lengths)",
        train_script="main2.py",
        cigin_dir="../CIGIN/CIGIN_V2",  # Path to CIGIN folder
        test_file="test.xyz",
        energy_key="e_diff",
        predict_script="predict2.py",  # Script that prints MAE as last line
        performance_metric="MAE (kcal/mol)"
    )
    
    # ============================================
    # Run benchmarks
    # ============================================
    
    print("Starting benchmarks...")
    results = bench.benchmark(num_runs=1, warmup=0)
    
    # Print results
    print("\n" + "="*60)
    print("RESULTS SUMMARY")
    print("="*60)
    print(results[['model', 'train_time_mean', 'eval_time_mean', 
                   'total_time_mean', 'performance_mean']].to_string())
    
    # Create plots
    #fig, axes = bench.plot_results(results, title="Model Performance vs Time")
    #plt.savefig("performance_vs_time.png", dpi=300, bbox_inches='tight')
    #plt.show()
    
    fig2, ax2 = bench.plot_scatter(results, title="Performance vs Time Scatter")
    plt.savefig("performance_vs_time_scatter.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    return results


if __name__ == "__main__":
    results = example_usage()