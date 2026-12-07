# evolution_kernels.py
import torch
import config
import initialization_kernels as init_kernels


def _handle_age_evolution(tensors, active_mask, gpu_config):
    """
    Handles evolution for stages that evolve based on age (Digiegg, Baby).
    """
    age_evol_mask = (tensors['evol_stage'] <= 1) & active_mask
    if not age_evol_mask.any():
        return

    ages = tensors['age'][age_evol_mask]
    current_stages = tensors['evol_stage'][age_evol_mask]
    age_thresholds = gpu_config['evol_age_thresholds_by_stage'][current_stages.long()]

    ready_to_evolve_mask = ages >= age_thresholds

    if ready_to_evolve_mask.any():
        evolving_indices_global = torch.where(age_evol_mask)[0][ready_to_evolve_mask]

        # <<< CHANGE START >>>
        # --- Isolate Digieggs and Babies BEFORE evolving either group ---
        # This prevents a Digimon from evolving twice in the same month.

        # Get the stage of each potential evolver
        evolving_stages = tensors['evol_stage'][evolving_indices_global]

        # Identify which ones are Digieggs
        digiegg_evol_mask = evolving_stages == 0
        digiegg_indices = evolving_indices_global[digiegg_evol_mask]

        # Identify which ones are Babies
        baby_evol_mask = evolving_stages == 1
        baby_indices = evolving_indices_global[baby_evol_mask]

        # --- Now, perform the evolutions separately ---
        if len(digiegg_indices) > 0:
            tensors['evol_stage'][digiegg_indices] += 1  # Stage 0 -> 1
            # Initialize ONLY the attributes that change for a new Baby
            init_kernels.initialize_stage_specific_attributes(tensors, digiegg_indices, 'Baby')

        if len(baby_indices) > 0:
            tensors['evol_stage'][baby_indices] += 1  # Stage 1 -> 2
            # Randomize the new Rookie's age limit for the first time
            init_kernels.randomize_age_limit(tensors, baby_indices, 'Rookie')

            # --- The Great Migration ---
            num_migrating = len(baby_indices)
            new_island_ids = torch.randint(
                1, config.WORLD['number_of_islands'],
                (num_migrating,),
                device=tensors['id'].device,
                dtype=torch.int8
            )
            # Re-initialize location on their new battle island
            init_kernels.initialize_location(tensors, baby_indices, new_island_ids)
        # <<< CHANGE END >>>


def _handle_data_evolution(tensors, active_mask, gpu_config):
    """
    Handles evolution for stages that evolve based on data size (Rookie+).
    """
    data_evol_mask = (tensors['evol_stage'] >= 2) & (tensors['evol_stage'] < 5) & active_mask
    if not data_evol_mask.any():
        return

    current_stages = tensors['evol_stage'][data_evol_mask]
    data_sizes = tensors['data_size'][data_evol_mask]
    modifiers = tensors['evolution_modifier'][data_evol_mask]

    thresholds = gpu_config['evol_thresholds_by_stage'][current_stages.long()]
    personal_thresholds = thresholds * modifiers
    ready_to_evolve_mask = data_sizes >= personal_thresholds

    if ready_to_evolve_mask.any():
        evolving_indices = torch.where(data_evol_mask)[0][ready_to_evolve_mask]
        tensors['evol_stage'][evolving_indices] += 1

        new_stages_indices = tensors['evol_stage'][evolving_indices]
        unique_new_stages = torch.unique(new_stages_indices)

        for stage_idx in unique_new_stages:
            stage_mask = new_stages_indices == stage_idx
            indices_for_stage = evolving_indices[stage_mask]
            stage_name = gpu_config['stage_index_to_name_map'][stage_idx.item()]
            init_kernels.randomize_age_limit(tensors, indices_for_stage, stage_name)


def evolution_kernel(tensors, gpu_config):
    """
    Handles evolution checks for all active Digimon.
    """
    active_mask = tensors['is_active']
    if not active_mask.any():
        return tensors

    _handle_age_evolution(tensors, active_mask, gpu_config)
    _handle_data_evolution(tensors, active_mask, gpu_config)

    return tensors
