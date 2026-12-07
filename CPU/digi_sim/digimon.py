# import numpy as np
from .. import config
import random
from .digiegg import Digiegg


class Digimon:
    # define the core attributes of a digimon
    def __init__(self, new_id, start_data_size, age_limit, island_id):
        # === identification ====
        self.id = new_id  # a unique id, not sure what's the most effective and cheap way to define it.
        self.island_id = island_id  # location of that digimon

        # === aging ===
        self.age = 0  # age of digimon measured in month
        self.age_limit = age_limit  # an integer for each digimon

        # === evolution
        # --- Unique Modifier ---
        mean = config.EVOLUTION['evolution_modifier_mean']
        sigma = config.EVOLUTION['evolution_modifier_sigma']
        # Use a loop to ensure the modifier is a positive number
        modifier = 0
        while modifier <= 0:
            modifier = random.gauss(mean, sigma)
        self.evolution_modifier = modifier

        self.evol_stage = 'Baby'  # string baby level

        # === data size ===
        self.data_size = start_data_size  # a starting data size measured in GB
        # self.data_size_limit = data_size_limit  # limit of how much data a digimon can have at this evol stage

        # === battle ===
        self.hunger = 0  # a normalized value from [0,1]
        self.battle_history = []  # stored W, L history, like [1,1,1] for W,W,W

    # === age up of digimon, check death, natural growth ===
    def _update_hunger(self):
        """Increases hunger and handles starvation effects."""
        self.hunger += config.DIGIMON['hunger_rate']
        if self.hunger > 1.0:
            self.hunger = 1.0  # Clamp hunger at a max of 1.0

        # Handle Metabolism (Starvation)
        if self.hunger > config.DIGIMON['starvation_threshold']:
            self.data_size *= (1 - config.DIGIMON['metabolic_rate'])

    def _handle_natural_growth(self):
        """Applies natural data growth if the Digimon is not starving."""
        if self.hunger <= config.DIGIMON['starvation_threshold']:
            current_stage_info = config.EVOLUTION['stages'].get(self.evol_stage, {})
            next_stage_name = current_stage_info.get('evolves_to')

            if not next_stage_name:
                return # Cannot grow if there is no next stage

            next_stage_threshold = config.EVOLUTION['stages'][next_stage_name]['evolution_threshold']
            growth_limit = next_stage_threshold * config.DIGIMON['natural_growth_block']
            
            if self.data_size < growth_limit:
                # --- MODIFIED LOGIC ---
                # Look up the stage-specific growth factor. Default to 0 if not found.
                growth_factor = config.DIGIMON['natural_growth_factors_by_stage'].get(self.evol_stage, 0)
                self.data_size *= (1 + growth_factor)

    def age_up(self) -> bool:
        """
        Ages the Digimon by one month, updating all related stats.
        Returns True if the Digimon dies of old age.
        """
        # 1. Handle primary aging and check for death by age limit
        self.age += 1
        if self.age >= self.age_limit:
            return True  # Died of old age

        # 2. Call helper methods for other monthly tasks
        self._update_hunger()
        self._handle_natural_growth()

        # Did not die of old age this turn
        return False

    def _is_ready_to_evolve(self) -> bool:
        """Checks the conditions for evolution based on the current stage."""
        current_stage_info = config.EVOLUTION['stages'][self.evol_stage]

        # --- Special check for Babies (Age-based) ---
        if self.evol_stage == 'Baby':
            return self.age >= current_stage_info.get('age_threshold', float('inf'))

        # --- Standard check for all other stages (Data-based) ---
        else:
            personal_threshold = current_stage_info['evolution_threshold'] * self.evolution_modifier
            return self.data_size >= personal_threshold

    def _perform_evolution(self):
        """Updates the Digimon's attributes to its new stage."""
        current_stage_info = config.EVOLUTION['stages'][self.evol_stage]
        next_stage = current_stage_info['evolves_to']

        # print(f"Digimon {self.id} ({self.evol_stage}) has evolved to {next_stage}!")
        self.evol_stage = next_stage

        # Update the age limit based on the new stage
        nominal_age = config.EVOLUTION['nominal_age_limits'][next_stage]
        variability = config.DIGIMON['age_limit_variability']
        self.age_limit = int(nominal_age * random.uniform(1 - variability, 1 + variability))
        # print(f"Digimon {self.id}'s lifespan has been extended to {self.age_limit} months!")

    def check_evolution(self):
        """
        Checks if the Digimon should evolve and updates it if the conditions are met.
        """
        # Stop if it's already at the max level
        if config.EVOLUTION['stages'][self.evol_stage]['evolves_to'] is None:
            return

        if self._is_ready_to_evolve():
            self._perform_evolution()

    def _calculate_win_chance(self, opponent: 'Digimon') -> float:
        """Calculates this Digimon's chance to win against an opponent."""
        my_rank = config.EVOLUTION['stages'][self.evol_stage]['rank']
        opponent_rank = config.EVOLUTION['stages'][opponent.evol_stage]['rank']

        my_power = self.data_size * (config.BATTLE['stage_advantage_multiplier'] ** my_rank)
        opponent_power = opponent.data_size * (config.BATTLE['stage_advantage_multiplier'] ** opponent_rank)

        return my_power / (my_power + opponent_power)

    def _apply_battle_outcome(self, opponent: 'Digimon', did_i_win: bool):
        """Applies data rewards, hunger changes, and updates battle history for both Digimon."""
        winner, loser = (self, opponent) if did_i_win else (opponent, self)

        # Apply rewards to the winner
        winner.data_size += loser.data_size * config.BATTLE['data_reward_factor']
        winner.hunger = 0.0

        # Update battle histories
        winner.battle_history.append(1)  # 1 for win
        loser.battle_history.append(0)  # 0 for loss

        # Keep battle histories to the last battles
        if len(winner.battle_history) > config.BATTLE['history_length']:
            winner.battle_history.pop(0)
        if len(loser.battle_history) > config.BATTLE['history_length']:
            loser.battle_history.pop(0)

    def battle(self, opponent: 'Digimon'):
        """
        Manages a battle between this Digimon and an opponent.
        """
        if not isinstance(opponent, Digimon):
            raise TypeError("Battle opponent must be a Digimon object.")

        win_chance = self._calculate_win_chance(opponent)
        is_win = random.random() < win_chance

        self._apply_battle_outcome(opponent, is_win)

    def check_battle_death(self) -> bool:
        """Checks if the Digimon should die based on its battle history."""
        # We only care if there's a full history of 3 battles.
        if len(self.battle_history) < config.BATTLE['history_length']:
            return False

        # Count the number of losses (represented by 0) in the history.
        number_of_losses = self.battle_history.count(0)

        # Check if the number of losses meets or exceeds the brutality threshold.
        if number_of_losses >= config.BATTLE['brutality_loss_count']:
            # print(f"Digimon {self.id} has succumbed to battle fatigue after {number_of_losses} losses.")
            return True

        return False

    def reproduce(self) -> Digiegg | None:
        """If the Digimon is Champion or higher, it leaves a Digiegg upon death."""
        current_rank = config.EVOLUTION['stages'][self.evol_stage]['rank']
        champion_rank = config.EVOLUTION['stages']['Champion']['rank']

        if current_rank >= champion_rank:
            # print(f"Digimon {self.id} left behind a Digiegg!")
            return Digiegg()

        return None  # Returns None if it's too low-level to reproduce
