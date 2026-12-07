# digiworld.py
import torch
import config
import os
import json
import numpy as np
from datetime import datetime
from simulation_state import create_simulation_tensors
import initialization_kernels
import aging_kernels
import battle_kernels
import evolution_kernels
import natural_spawning_kernel


class CustomEncoder(json.JSONEncoder):
    """
    A custom JSON encoder to handle non-standard Python/Torch/NumPy types.
    """

    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, torch.Tensor):
            return obj.item()
        if isinstance(obj, float) and (obj == float('inf') or obj == float('-inf')):
            return str(obj)
        return json.JSONEncoder.default(self, obj)


class Digiworld:
    """
    Manages the entire GPU-based simulation state and orchestrates the
    execution of simulation steps by calling the appropriate kernels.
    """

    def __init__(self):
        """
        Initializes the Digiworld, setting up the device, uploading the config,
        allocating tensors, and spawning the initial population.
        """
        self.device = config.GPU_SETTINGS['DEVICE']
        self.max_population = config.GPU_SETTINGS['MAX_POPULATION']

        self.gpu_config = self._prepare_gpu_config()
        self.tensors = create_simulation_tensors(self.max_population, self.device)
        self.time = 0

        self.log_data = []
        self.run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # <<< CHANGE START >>>
        self.monthly_battle_count = 0  # To store the battle count for logging
        # <<< CHANGE END >>>

        initial_pop_size = config.WORLD['initial_population']
        self.tensors = initialization_kernels.spawn_kernel(
            self.tensors, initial_pop_size, 0, 'Digiegg', self.gpu_config
        )

    def _prepare_gpu_config(self):
        """
        Reads necessary values from the CPU-based config module and creates
        a dictionary of single-value tensors stored directly on the GPU.
        """
        print("Uploading configuration constants to GPU...")

        evol_thresholds = [
            0.0,  # Egg
            0.0,  # Baby
            config.EVOLUTION['stages']['Rookie']['evolution_threshold'],
            config.EVOLUTION['stages']['Champion']['evolution_threshold'],
            config.EVOLUTION['stages']['Ultimate']['evolution_threshold'],
            config.EVOLUTION['stages']['Mega']['evolution_threshold'],
        ]

        gpu_conf = {
            'total_data_size': torch.tensor(config.WORLD['total_data_size'], dtype=torch.float32, device=self.device),
            'hunger_rate': torch.tensor(config.DIGIMON['hunger_rate'], dtype=torch.uint8, device=self.device),
            'starvation_threshold': torch.tensor(config.DIGIMON['starvation_threshold'], dtype=torch.uint8,
                                                 device=self.device),
            'metabolic_rate': torch.tensor(config.DIGIMON['metabolic_rate'], dtype=torch.float32, device=self.device),
            'hunger_to_battle_threshold': torch.tensor(config.DIGIMON['hunger_to_battle_threshold'], dtype=torch.uint8,
                                                       device=self.device),
            'stage_advantage_multiplier': torch.tensor(config.BATTLE['stage_advantage_multiplier'], dtype=torch.float32,
                                                       device=self.device),
            'data_reward_factor': torch.tensor(config.BATTLE['data_reward_factor'], dtype=torch.float32,
                                               device=self.device),
            'prey_range_base': torch.tensor(config.BATTLE['PREY_RANGE_BASE'], dtype=torch.float32, device=self.device),
            'prey_range_scale': torch.tensor(config.BATTLE['PREY_RANGE_SCALING_FACTOR'], dtype=torch.float32,
                                             device=self.device),
            'search_window_size': config.BATTLE['SEARCH_WINDOW_SIZE'],
            'evo_mod_mean': torch.tensor(config.EVOLUTION['evolution_modifier_mean'], dtype=torch.float32,
                                         device=self.device),
            'evo_mod_sigmaR': torch.tensor(config.EVOLUTION['evolution_modifier_sigmaR'], dtype=torch.float32,
                                           device=self.device),
            'evo_mod_sigmaL': torch.tensor(config.EVOLUTION['evolution_modifier_sigmaL'], dtype=torch.float32,
                                           device=self.device),
            'evo_mod_min': torch.tensor(config.EVOLUTION['evolution_modifier_min'], dtype=torch.float32,
                                        device=self.device),
            'evo_mod_max': torch.tensor(config.EVOLUTION['evolution_modifier_max'], dtype=torch.float32,
                                        device=self.device),
            'growth_factors_by_stage': self._create_stage_tensor(
                [0.0, 0.0] + list(config.DIGIMON['natural_growth_factors_by_stage'].values()), dtype=torch.float32),
            'growth_blocks_by_stage': self._create_stage_tensor(
                [0.0, 0.0] + list(config.DIGIMON['natural_growth_blocks_by_stage'].values()), dtype=torch.float32),
            'evol_thresholds_by_stage': self._create_stage_tensor(evol_thresholds, dtype=torch.float32),
            'ranks_by_stage': self._create_stage_tensor([s['rank'] for s in config.EVOLUTION['stages'].values()],
                                                        dtype=torch.int8),
            'evol_age_thresholds_by_stage': self._create_stage_tensor(
                [config.EVOLUTION['stages']['Digiegg']['evol_age_threshold'],
                 config.EVOLUTION['stages']['Baby']['evol_age_threshold']] + [-1] * 4, dtype=torch.int16),
            'stage_index_to_name_map': list(config.EVOLUTION['stages'].keys())
        }

        print("Configuration upload complete.")
        return gpu_conf

    def _create_stage_tensor(self, values, dtype):
        return torch.tensor(values, dtype=dtype, device=self.device)

    def _handle_logging(self):
        """
        Handles all logging operations: collecting data, printing to console,
        and saving to a file, each at its own configured interval.
        """
        current_month = self.time + 1

        # --- 1. Data Collection (Fast, in-memory) ---
        if current_month % config.LOGGING['COLLECT_DATA_INTERVAL'] == 0:
            active_mask = self.tensors['is_active']
            active_count = torch.sum(active_mask).item()

            if active_count == 0:
                report = {'month': current_month, 'world_status': 'extinct'}
            else:
                used_data = torch.sum(self.tensors['data_size'][active_mask])

                num_stages = len(self.gpu_config['stage_index_to_name_map'])
                active_stages = self.tensors['evol_stage'][active_mask]
                active_data = self.tensors['data_size'][active_mask]

                stage_counts_gpu = torch.bincount(active_stages, minlength=num_stages)

                data_by_stage_gpu = torch.zeros(num_stages, device=self.device, dtype=torch.float32)
                data_by_stage_gpu.scatter_add_(0, active_stages.long(), active_data)

                stage_counts_cpu = stage_counts_gpu.cpu().numpy()
                data_by_stage_cpu = data_by_stage_gpu.cpu().numpy()

                distribution = {
                    name: int(count) for name, count in
                    zip(self.gpu_config['stage_index_to_name_map'], stage_counts_cpu)
                }
                data_distribution = {
                    name: float(data) for name, data in
                    zip(self.gpu_config['stage_index_to_name_map'], data_by_stage_cpu)
                }

                report = {
                    'month': current_month,
                    'world_status': {
                        'population_count': active_count,
                        'used_data_size_gb': used_data.item(),
                        # <<< CHANGE START >>>
                        'battles_this_month': self.monthly_battle_count
                        # <<< CHANGE END >>>
                    },
                    'population_distribution': distribution,
                    'data_distribution_gb': data_distribution
                }
            self.log_data.append(report)

        # --- 2. Console Output (Fast) ---
        if current_month % config.LOGGING['PRINT_CONSOLE_INTERVAL'] == 0:
            if self.log_data and self.log_data[-1]['month'] == current_month:
                last_report = self.log_data[-1]
                print(f"--- Month {last_report['month']} ---")
                if last_report['world_status'] == 'extinct':
                    print("Population is extinct.")
                else:
                    pop_dist_str = ", ".join(
                        [f"{k}: {v:,}" for k, v in last_report['population_distribution'].items() if v > 0])
                    data_dist_str = ", ".join(
                        [f"{k}: {v:,.2f} GB" for k, v in last_report['data_distribution_gb'].items() if v > 0])

                    # <<< CHANGE START >>>
                    print(
                        f"Population: {last_report['world_status']['population_count']:,} | Total Data: {last_report['world_status']['used_data_size_gb']:.2f} GB | Battles: {last_report['world_status']['battles_this_month']:,}")
                    # <<< CHANGE END >>>
                    print(f"Pop Distribution: {pop_dist_str}")
                    print(f"Data Distribution: {data_dist_str}")

        # --- 3. File Saving (Slow, infrequent) ---
        if current_month % config.LOGGING['SAVE_FILE_INTERVAL'] == 0:
            self.save_log_to_file()

    def save_log_to_file(self):
        """Saves the simulation configuration and log data to a timestamped JSON file."""
        filename = f"simulation_log_{self.run_timestamp}.json"
        log_filepath = os.path.join(config.LOGGING['output_directory'], filename)

        os.makedirs(config.LOGGING['output_directory'], exist_ok=True)

        final_log = {
            'simulation_config': {
                'WORLD': config.WORLD,
                'DIGIMON': config.DIGIMON,
                'BATTLE': config.BATTLE,
                'EVOLUTION': config.EVOLUTION
            },
            'run_data': self.log_data
        }

        with open(log_filepath, 'w') as f:
            json.dump(final_log, f, indent=4, cls=CustomEncoder)

        print(f"--- Periodically saved log to: {log_filepath} ---")

    def update_step(self):
        """
        Runs a single time step (one month) of the simulation.
        """
        self.tensors = aging_kernels.aging_kernel(self.tensors, self.gpu_config)
        # <<< CHANGE START >>>
        self.tensors, self.monthly_battle_count = battle_kernels.battle_kernel(self.tensors, self.gpu_config)
        # <<< CHANGE END >>>
        self.tensors = evolution_kernels.evolution_kernel(self.tensors, self.gpu_config)
        self.tensors = natural_spawning_kernel.natural_spawning_kernel(self.tensors, self.gpu_config)

        self._handle_logging()

        self.time += 1

    def run_simulation(self):
        """
        Executes the main simulation loop for the configured number of months.
        """
        print(f"\n--- Simulation Starting (Running on device: {self.device}) ---")
        num_months = config.WORLD['simulation_length_months']
        for _ in range(num_months):
            self.update_step()

        print("\n--- Simulation Complete ---")
        print("Saving final log file...")
        self.save_log_to_file()
