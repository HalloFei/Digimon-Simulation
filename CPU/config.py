# config.py
# import random

# ==============================================================================
# WORLD SETTINGS
# ==============================================================================
WORLD = {
    'initial_population': 40000,
    'total_data_size': float(20*10**9),  # Using underscores for readability
    'number_of_islands': 64,
    'simulation_length_months': 150  # e.g., 10 years
}

# ==============================================================================
# DIGIMON SETTINGS
# ==============================================================================
DIGIMON = {
    # --- Spawning and Lifespan ---
    'initial_data_size': 0.8,
    'hatch_timer_months': 2,
    'initial_data_size_variability': 0.2,  # initial data size of babies can vary
    'age_limit_variability': 0.2,  # Lifespan can vary by +/- 20%

    # --- Growth and Hunger ---
    'natural_growth_block': 0.8,    # Growth stops at 80% of the next evolution requirement
    'hunger_rate': 0.1,             # Hunger increase per month
    'starvation_threshold': 0.6,    # Hunger level at which data loss begins
    'metabolic_rate': 0.2,          # Data loss per month when starving 
    
    # --- NEW: Stage-Specific Natural Growth Factors ---
    # Calculated for a Digimon to reach the growth block in ~70% of its lifespan
    'natural_growth_factors_by_stage': {
        'Rookie': 0.1106,   # Approx. 11.1% per month
        'Champion': 0.0494, # Approx. 4.9% per month
        'Ultimate': 0.013,  # Approx. 1.3% per month
        'Mega': 0.00005        # No natural growth
    }
}

# ==============================================================================
# BATTLE SETTINGS
# ==============================================================================
BATTLE = {
    'hunger_to_battle_threshold': 0.4,
    'stage_advantage_multiplier': 10.0,
    'data_reward_factor': 0.5,      # Winner gets loser's data
    'predator_prey_chance': 0.8,  # 80% chance to attack a weaker opponent if available
    'history_length': 5,
    'brutality_loss_count': 4        # Dies after 2 losses in the last 3 battles
}


# ==============================================================================
# EVOLUTION SETTINGS
# ==============================================================================
EVOLUTION = {
    # --- Variability ---
    # Each Digimon gets a random modifier within this range upon creation
    'evolution_modifier_mean': 1.1,
    'evolution_modifier_sigma': 0.5,

    # --- Lifespan by Stage ---
    'nominal_age_limits': {
        'Baby': 4,
        'Rookie': 50,
        'Champion': 150,
        'Ultimate': 200,
        'Mega': 200
    },

    # --- Evolution Requirements ---
    'stages': {
        'Baby': {
            'evolves_to': 'Rookie',
            'age_threshold': 3,
            # 'evolution_threshold': 1.0,
            'rank': 1
        },
        'Rookie': {
            'evolves_to': 'Champion',
            'evolution_threshold': 50.0,
            'rank': 2
        },
        'Champion': {
            'evolves_to': 'Ultimate',
            'evolution_threshold': 3700.0,
            'rank': 3
        },
        'Ultimate': {
            'evolves_to': 'Mega',
            'evolution_threshold': 370000.0,
            'rank': 4
        },
        'Mega': {
            'evolves_to': None,
            'evolution_threshold': float(2*10**9),
            'rank': 5
        }
    }
}


# ==============================================================================
# LOGGING SETTINGS
# ==============================================================================
LOGGING = {
    'output_directory': 'simulation_logs',
    'log_interval_months': 5,
    'save_interval_months': 20 # Save the log file to disk every 20 months
}
