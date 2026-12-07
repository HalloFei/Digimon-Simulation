import random
from .. import config
import numpy as np
from multiprocessing import Pool
import os
import json
from datetime import datetime
from .digimon import Digimon
from .digiegg import Digiegg

# ==============================================================================
# --- Custom JSON Encoder for Logging ---
# ==============================================================================
class CustomEncoder(json.JSONEncoder):
    """
    A custom JSON encoder to handle non-standard values like float('inf').
    """
    def default(self, obj):
        if obj == float('inf'):
            return "Infinity"
        # Let the base class default method raise the TypeError
        return json.JSONEncoder.default(self, obj)

# ==============================================================================
# --- Top-Level Worker Functions for Multiprocessing ---
# ==============================================================================

def battle_worker(island_fighters):
    """Worker for the battle phase. Processes one island."""
    random.seed()

    def get_fighters_by_rank(all_fighters):
        fighters_by_rank = {}
        for fighter in all_fighters:
            rank = config.EVOLUTION['stages'][fighter.evol_stage]['rank']
            if rank not in fighters_by_rank:
                fighters_by_rank[rank] = []
            # FIX: This line was incorrectly indented, causing only one
            # fighter to ever be assigned to a rank.
            fighters_by_rank[rank].append(fighter)
        return fighters_by_rank

    def find_opponent(attacker, fighters_by_rank, fought_this_turn):
        attacker_rank = config.EVOLUTION['stages'][attacker.evol_stage]['rank']
        potential_opponents = []
        for rank_offset in [-1, 0, 1]:
            target_rank = attacker_rank + rank_offset
            if target_rank in fighters_by_rank:
                potential_opponents.extend(fighters_by_rank[target_rank])

        # Break down list comprehension for clarity
        valid_opponents = []
        for opp in potential_opponents:
            is_valid = opp != attacker and opp not in fought_this_turn
            if is_valid:
                valid_opponents.append(opp)

        if not valid_opponents:
            return None

        # Break down list comprehension for clarity
        weaker_opponents = []
        for opp in valid_opponents:
            if config.EVOLUTION['stages'][opp.evol_stage]['rank'] < attacker_rank:
                weaker_opponents.append(opp)
        
        if weaker_opponents and random.random() < config.BATTLE['predator_prey_chance']:
            return random.choice(weaker_opponents)
        else:
            return random.choice(valid_opponents)

    fighters_by_rank = get_fighters_by_rank(island_fighters)
    fought_this_turn = set()
    for attacker in island_fighters:
        if attacker in fought_this_turn:
            continue
        chosen_opponent = find_opponent(attacker, fighters_by_rank, fought_this_turn)
        if chosen_opponent:
            attacker.battle(chosen_opponent)
            fought_this_turn.add(attacker)
            fought_this_turn.add(chosen_opponent)
    return island_fighters

def evolution_worker(digimon_chunk):
    """Worker for the evolution phase."""
    random.seed()
    for digimon in digimon_chunk:
        digimon.check_evolution()
    return digimon_chunk

def aging_worker(digimon_chunk):
    """Worker for the aging and death phase."""
    random.seed()
    survivors = []
    new_eggs = []
    for digimon in digimon_chunk:
        died_of_age = digimon.age_up()
        died_in_battle = digimon.check_battle_death()
        if died_of_age or died_in_battle:
            egg = digimon.reproduce()
            if egg:
                new_eggs.append(egg)
        else:
            survivors.append(digimon)
    return survivors, new_eggs

def hatching_worker(egg_chunk):
    """Worker for the egg hatching phase."""
    random.seed()
    unhatched_eggs = []
    num_hatched = 0
    for egg in egg_chunk:
        if egg.age_up():
            num_hatched += 1
        else:
            unhatched_eggs.append(egg)
    return unhatched_eggs, num_hatched

# ==============================================================================
# --- Main Digiworld Class ---
# ==============================================================================

class Digiworld:
    """Manages the entire simulation state and runs the simulation steps."""
    def __init__(self, initial_population_size: int, world_data_size: float):
        self.population: list[Digimon] = []
        self.eggs: list[Digiegg] = []
        self.time: int = 0
        self.world_data_size: float = world_data_size
        self.next_digimon_id: int = 0
        self.log_data: list = [] # To store periodic state snapshots
        self.run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S") # Unique ID for this simulation run
        
        print(f"Generating a new Digiworld with {initial_population_size} Digimon...")
        for _ in range(initial_population_size):
            self._create_new_digimon()

    @property
    def used_data_size(self) -> float:
        return sum(digimon.data_size for digimon in self.population)

    def update_step(self):
        """Runs a single time step for the entire world, executing all phases."""
        print(f"\n--- Month {self.time + 1} ---")
        self._handle_battles()
        self._handle_evolution()
        self._handle_egg_hatching()
        self._handle_aging_and_death()
        self._handle_natural_spawning()
        self._handle_logging()
        self.time += 1

        stage_dist = self._get_stage_distribution()
        # Break down list comprehension for clarity
        dist_parts = []
        for stage, count in stage_dist.items():
            if count > 0:
                dist_parts.append(f"{stage}: {count}")
        dist_str = ", ".join(dist_parts)
        
        print(f"World Status: {len(self.population)} Digimon, {len(self.eggs)} eggs. Used Data: {self.used_data_size:.2f} GB")
        if dist_str:
             print(f"Distribution: {dist_str}")

    def save_log_to_file(self, final_save=False):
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
        
        if final_save:
            print(f"\nFinal simulation log saved to: {log_filepath}")
        else:
            print(f"--- Periodically saved log to: {log_filepath} ---")

    def _get_next_id(self) -> int:
        current_id = self.next_digimon_id
        self.next_digimon_id += 1
        return current_id

    def _get_stage_distribution(self) -> dict:
        """Counts the number of Digimon at each evolution stage."""
        stage_names = config.EVOLUTION['stages'].keys()
        stage_counts = {stage_name: 0 for stage_name in stage_names}
        for digimon in self.population:
            stage_counts[digimon.evol_stage] += 1
        return stage_counts

    def _create_new_digimon(self):
        new_id = self._get_next_id()
        variability = config.DIGIMON['initial_data_size_variability']
        start_size = config.DIGIMON['initial_data_size'] * random.uniform(1 - variability, 1 + variability)
        
        # FIX: A Baby's age limit must be GREATER than its evolution age threshold
        # to give it a chance to evolve before dying of old age.
        age_limit = config.EVOLUTION['stages']['Baby']['age_threshold'] + 1
        
        island_id = random.randint(0, config.WORLD['number_of_islands'] - 1)
        new_digimon = Digimon(new_id=new_id, start_data_size=start_size, age_limit=age_limit, island_id=island_id)
        self.population.append(new_digimon)

    def _handle_battles(self):
        all_fighters = []
        for d in self.population:
            is_fighter = d.hunger >= config.BATTLE['hunger_to_battle_threshold'] and d.evol_stage != 'Baby'
            if is_fighter:
                all_fighters.append(d)

        fighters_by_island = {}
        for fighter in all_fighters:
            island_id = fighter.island_id
            if island_id not in fighters_by_island:
                fighters_by_island[island_id] = []
            fighters_by_island[island_id].append(fighter)
        
        islands_to_process = list(fighters_by_island.values())
        if not islands_to_process:
            return
        
        with Pool(processes=config.WORLD['number_of_islands']) as pool:
            results = pool.map(battle_worker, islands_to_process)
        
        updated_digimon_map = {}
        for island in results:
            for digimon in island:
                updated_digimon_map[digimon.id] = digimon
        
        for i, digimon in enumerate(self.population):
            if digimon.id in updated_digimon_map:
                self.population[i] = updated_digimon_map[digimon.id]

    def _handle_evolution(self):
        if not self.population:
            return
        
        num_workers = config.WORLD['number_of_islands']
        # Use np.array_split to divide the work into chunks for parallel processing
        population_chunks = np.array_split(self.population, num_workers)
        
        with Pool(processes=num_workers) as pool:
            results = pool.map(evolution_worker, population_chunks)
        
        # Reassemble the population from the processed chunks
        self.population = [digimon for chunk in results for digimon in chunk]

    def _handle_egg_hatching(self):
        if not self.eggs:
            return
        
        num_workers = config.WORLD['number_of_islands']
        egg_chunks = np.array_split(self.eggs, num_workers)
        
        with Pool(processes=num_workers) as pool:
            results = pool.map(hatching_worker, egg_chunks)
        
        self.eggs.clear()
        total_hatched = 0
        for unhatched_chunk, hatched_count in results:
            self.eggs.extend(unhatched_chunk)
            total_hatched += hatched_count
        
        for _ in range(total_hatched):
            self._create_new_digimon()
            # print(f"An egg has hatched into a new Digimon!")

    def _handle_aging_and_death(self):
        if not self.population:
            return
        
        num_workers = config.WORLD['number_of_islands']
        population_chunks = np.array_split(self.population, num_workers)
        
        with Pool(processes=num_workers) as pool:
            results = pool.map(aging_worker, population_chunks)
        
        self.population.clear()
        # self.eggs.clear()
        for survivors_chunk, new_eggs_chunk in results:
            self.population.extend(survivors_chunk)
            self.eggs.extend(new_eggs_chunk)

    def _handle_natural_spawning(self):
        available_data = self.world_data_size - self.used_data_size
        spawn_chance_per_chunk = 0.001
        data_chunk_size = config.DIGIMON['initial_data_size'] * 1000
        if available_data > 0 and data_chunk_size > 0:
            num_chunks = int(available_data // data_chunk_size)
            for _ in range(num_chunks):
                if random.random() < spawn_chance_per_chunk:
                    self.eggs.append(Digiegg())
                    # print("A new Digiegg has naturally appeared in the world!")

    def _handle_logging(self):
        """Records a snapshot and periodically saves the entire log to a file."""
        # Record a snapshot at the configured interval
        log_interval = config.LOGGING['log_interval_months']
        if (self.time + 1) % log_interval == 0:
            report = {
                'month': self.time + 1,
                'world_status': {
                    'population_count': len(self.population),
                    'egg_count': len(self.eggs),
                    'used_data_size_gb': self.used_data_size
                },
                'population_distribution': self._get_stage_distribution()
            }
            self.log_data.append(report)
            print(f"--- Logged state at month {self.time + 1} ---")

        # Periodically save the entire log to disk to prevent data loss
        save_interval = config.LOGGING.get('save_interval_months', 0)
        if save_interval > 0 and (self.time + 1) % save_interval == 0:
            self.save_log_to_file()
