# initialization_kernels.py
import torch
import config


def reproduction_kernel(tensors, death_mask, gpu_config):
    """
    Handles reproduction for Digimon that have died. Checks if the deceased
    are of a high enough rank to leave behind a Digiegg, and then spawns them.
    """
    if not death_mask.any():
        return tensors

    dead_indices = torch.where(death_mask)[0]
    dead_stages = tensors['evol_stage'][dead_indices]
    dead_ranks = gpu_config['ranks_by_stage'][dead_stages.long()]

    can_reproduce_mask = dead_ranks >= 3
    num_new_eggs = torch.sum(can_reproduce_mask).item()

    if num_new_eggs > 0:
        tensors = spawn_kernel(
            tensors,
            num_new_eggs,
            initial_stage_idx=0,
            initial_stage_name='Digiegg',
            gpu_config=gpu_config
        )

    return tensors


def assign_evolution_modifier(tensors, indices, gpu_config):
    """
    Assigns a skewed random evolution modifier to a batch of individuals.
    This represents the innate "talent" of a Digimon.
    """
    num_to_init = len(indices)
    if num_to_init == 0:
        return

    mean, sigma_r, sigma_l, min_val, max_val = (
        gpu_config['evo_mod_mean'], gpu_config['evo_mod_sigmaR'],
        gpu_config['evo_mod_sigmaL'], gpu_config['evo_mod_min'], gpu_config['evo_mod_max']
    )

    noise = torch.randn(num_to_init, device=tensors['id'].device)
    skewed_noise = torch.where(noise >= 0, noise * sigma_r, noise * sigma_l)
    modifiers = (skewed_noise + mean).clamp(min_val, max_val)
    tensors['evolution_modifier'][indices] = modifiers.half()


def randomize_age_limit(tensors, indices, stage_name):
    """
    Assigns a randomized age limit to a batch of individuals based on their
    new evolution stage.
    """
    num_to_init = len(indices)
    if num_to_init == 0:
        return

    evol_config = config.EVOLUTION['stages'][stage_name]
    nominal_age = evol_config['nominal_age_limit']
    age_variability = config.DIGIMON['age_limit_variability']

    random_factor = torch.rand(num_to_init, device=tensors['id'].device) * (2 * age_variability) + (1 - age_variability)
    tensors['age_limit'][indices] = (nominal_age * random_factor).short()


# <<< CHANGE START >>>
def initialize_location(tensors, indices, island_ids):
    """
    Assigns a local (x, y) location to a batch of individuals.
    - If on Nursery Island, location is fixed at (0,0).
    - If on a Battle Island, location is a random coordinate on that island.
    """
    num_to_init = len(indices)
    if num_to_init == 0:
        return

    # --- Nursery Island Logic ---
    nursery_mask = island_ids == config.WORLD['NURSERY_ISLAND_ID']
    nursery_indices = indices[nursery_mask]
    if len(nursery_indices) > 0:
        tensors['location_x'][nursery_indices] = 0.0
        tensors['location_y'][nursery_indices] = 0.0
        tensors['island_id'][nursery_indices] = config.WORLD['NURSERY_ISLAND_ID']

    # --- Battle Island Logic ---
    battle_mask = ~nursery_mask
    battle_indices = indices[battle_mask]
    battle_island_ids = island_ids[battle_mask]
    num_battle = len(battle_indices)

    if num_battle > 0:
        # Assign a random local coordinate within the island's area
        island_size = config.WORLD['ISLAND_SIZE']
        # <<< CHANGE START >>>
        # Ensure the random numbers are created with the same dtype as the destination tensor (float16)
        random_x = torch.rand(num_battle, device=tensors['id'].device, dtype=torch.float16) * island_size
        random_y = torch.rand(num_battle, device=tensors['id'].device, dtype=torch.float16) * island_size
        # <<< CHANGE END >>>

        tensors['location_x'][battle_indices] = random_x
        tensors['location_y'][battle_indices] = random_y
        tensors['island_id'][battle_indices] = battle_island_ids


# <<< CHANGE END >>>

def initialize_stage_specific_attributes(tensors, indices, stage_name):
    """
    Sets attributes specific to a new stage, like data_size and initial age_limit.
    """
    num_to_init = len(indices)
    if num_to_init == 0:
        return

    stage_stats_config = config.DIGIMON['INITIAL_STATS_BY_STAGE'][stage_name]
    evol_config = config.EVOLUTION['stages'][stage_name]

    base_size = stage_stats_config['initial_data_size']
    variability = stage_stats_config['initial_data_size_variability']
    random_factor = torch.rand(num_to_init, device=tensors['id'].device) * (2 * variability) + (1 - variability)
    tensors['data_size'][indices] = base_size * random_factor

    tensors['age_limit'][indices] = evol_config['nominal_age_limit']


def spawn_kernel(tensors, num_to_spawn, initial_stage_idx, initial_stage_name, gpu_config):
    """
    Spawns new Digieggs on the nursery island.
    """
    if num_to_spawn == 0:
        return tensors

    inactive_indices = torch.where(~tensors['is_active'])[0]

    if len(inactive_indices) < num_to_spawn:
        num_to_spawn = len(inactive_indices)
        if num_to_spawn == 0:
            return tensors

    spawn_indices = inactive_indices[:num_to_spawn]

    tensors['is_active'][spawn_indices] = True
    tensors['evol_stage'][spawn_indices] = initial_stage_idx
    tensors['age'][spawn_indices] = 0
    tensors['hunger'][spawn_indices] = 0
    tensors['win_streak'][spawn_indices] = 0
    tensors['recent_losses'][spawn_indices] = 0

    initialize_stage_specific_attributes(tensors, spawn_indices, initial_stage_name)
    # Assign to nursery island by default
    nursery_id = torch.full_like(spawn_indices, config.WORLD['NURSERY_ISLAND_ID'])
    initialize_location(tensors, spawn_indices, nursery_id)
    assign_evolution_modifier(tensors, spawn_indices, gpu_config)

    # print(f"Successfully spawned {num_to_spawn} new {initial_stage_name}(s) on the nursery island.")
    return tensors
