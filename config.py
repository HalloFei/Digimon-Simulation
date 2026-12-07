# config.py

# ==============================================================================
# GPU & SIMULATION SETTINGS
# ==============================================================================
GPU_SETTINGS = {
    'DEVICE': 'cuda',  # 'cuda' for NVIDIA GPUs, 'cpu' for testing
    'MAX_POPULATION': 10_000_000,
}

# ==============================================================================
# WORLD SETTINGS
# ==============================================================================
WORLD = {
    'initial_population': 400000,
    'total_data_size': float(20 * 10 ** 9),
    'number_of_islands': 2,  # 1 Nursery + 8 Battle Islands
    'ISLAND_SIZE': 500.0,  # Side length of each island square
    'NURSERY_ISLAND_ID': 0,
    'simulation_length_months': 400
}

# ==============================================================================
# DIGIMON SETTINGS
# ==============================================================================
DIGIMON = {
    # --- Spawning and Lifespan ---
    'age_limit_variability': 0.2,

    # --- Initial Stats for Spawning ---
    'INITIAL_STATS_BY_STAGE': {
        'Digiegg': {
            'initial_data_size': 0.01,
            'initial_data_size_variability': 0.0
        },
        'Baby': {
            'initial_data_size': 0.8,
            'initial_data_size_variability': 0.2
        }
    },

    # --- Growth and Hunger ---
    'metabolic_rate': 0.01,

    # --- Quantized Hunger Settings (Range 0-255) ---
    'hunger_rate': 32,
    'starvation_threshold': 193,
    'hunger_to_battle_threshold': 63,

    # --- Stage-Specific Growth Settings ---
    'natural_growth_factors_by_stage': {
        'Rookie': 0.1306,
        'Champion': 0.04856,
        'Ultimate': 0.02489,
        'Mega': 0.0  # No natural growth for Mega
    },
    'natural_growth_blocks_by_stage': {
        'Rookie': 0.95,
        'Champion': 0.7,
        'Ultimate': 0.4,
        'Mega': 0.0
    }
}

# ==============================================================================
# BATTLE SETTINGS
# ==============================================================================
BATTLE = {
    'stage_advantage_multiplier': 10.0,
    'data_reward_factor': 0.99,
    'brutality_loss_count': 1,

    # --- Dynamic Prey Range Settings ---
    'PREY_RANGE_BASE': 5.0,  # Minimum range for any Digimon
    'PREY_RANGE_SCALING_FACTOR': 1.5,  # Multiplier for the data size effect
    # The formula will be: base + scale * (data_size ^ (1/3))
    'SEARCH_WINDOW_SIZE': 15,

    'GRID_CELL_SIZE': 100.0  # Size of each cell in the spatial hash grid
}

# ==============================================================================
# EVOLUTION SETTINGS
# ==============================================================================
EVOLUTION = {
    # --- Variability ---
    'evolution_modifier_mean': 1.0,
    'evolution_modifier_sigmaR': 0.3,
    'evolution_modifier_sigmaL': 0.1,
    'evolution_modifier_min': 0.1,
    'evolution_modifier_max': 5.0,

    # --- Evolution Requirements ---
    'stages': {
        'Digiegg': {  # Stage 0
            'evolves_to': 'Baby',
            'nominal_age_limit': 3,
            'evol_age_threshold': 1,
            'rank': 0
        },
        'Baby': {  # Stage 1
            'evolves_to': 'Rookie',
            'nominal_age_limit': 4,
            'evol_age_threshold': 2,
            'rank': 1
        },
        'Rookie': {  # Stage 2
            'evolves_to': 'Champion',
            'nominal_age_limit': 50,
            'evolution_threshold': 50.0,
            'rank': 2
        },
        'Champion': {  # Stage 3
            'evolves_to': 'Ultimate',
            'nominal_age_limit': 250,
            'evolution_threshold': 3700.0,
            'rank': 3
        },
        'Ultimate': {  # Stage 4
            'evolves_to': 'Mega',
            'nominal_age_limit': 500,
            'evolution_threshold': 370000.0,
            'rank': 4
        },
        'Mega': {  # Stage 5
            'evolves_to': None,
            'nominal_age_limit': 800,
            'evolution_threshold': float(2 * 10 ** 9),
            'rank': 5
        }
    }
}

# ==============================================================================
# LOGGING SETTINGS
# ==============================================================================
LOGGING = {
    'output_directory': 'simulation_logs',
    'COLLECT_DATA_INTERVAL': 5,  # How often to calculate stats and store in memory.
    'PRINT_CONSOLE_INTERVAL': 30,  # How often to print a summary to the console.
    'SAVE_FILE_INTERVAL': 50     # How often to write the collected data to a JSON file.
}
