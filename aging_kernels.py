# aging_kernels.py
import torch
# <<< CHANGE START >>>
import initialization_kernels


# <<< CHANGE END >>>

def _increment_age_and_handle_death(tensors, active_mask):
    """Increments age and deactivates Digimon that die of old age."""
    tensors['age'][active_mask] += 1

    died_of_old_age_mask = (tensors['age'] >= tensors['age_limit']) & active_mask
    if died_of_old_age_mask.any():
        tensors['is_active'][died_of_old_age_mask] = False

    return died_of_old_age_mask


def _update_hunger_and_starvation(tensors, active_mask, gpu_config):
    """Updates hunger levels and applies starvation effects."""
    # <<< CHANGE START >>>
    # To prevent uint8 overflow (wraparound), we cast to a larger integer type
    # for the calculation, clamp the result, and then cast back.
    current_hunger = tensors['hunger'][active_mask].short()  # Cast to int16
    new_hunger = current_hunger + gpu_config['hunger_rate'].short()
    tensors['hunger'][active_mask] = torch.clamp(new_hunger, max=255).byte()  # Cast back to uint8
    # <<< CHANGE END >>>

    starving_mask = (tensors['hunger'] > gpu_config['starvation_threshold']) & active_mask

    if torch.sum(starving_mask) > 0:
        tensors['data_size'][starving_mask] *= (1 - gpu_config['metabolic_rate'])

    return starving_mask


def _apply_natural_growth(tensors, not_starving_mask, gpu_config):
    """Applies natural data size growth to non-starving Digimon."""
    # Get the current stage for all non-starving individuals
    current_stages = tensors['evol_stage'][not_starving_mask]
    current_stages_long = current_stages.long()

    # Gather stage-specific values from config tensors
    growth_factors = gpu_config['growth_factors_by_stage'][current_stages_long]
    growth_blocks = gpu_config['growth_blocks_by_stage'][current_stages_long]
    next_stage_thresholds = gpu_config['evol_thresholds_by_stage'][current_stages_long]

    # Calculate the personal growth limit for each individual
    growth_limits = next_stage_thresholds * growth_blocks

    # Create a mask for those who are below their growth limit
    can_grow_mask = tensors['data_size'][not_starving_mask] < growth_limits

    # Apply growth factor only to those who can grow
    if can_grow_mask.any():
        # We need to index the growth_factors tensor again to match the can_grow_mask
        applicable_growth_factors = growth_factors[can_grow_mask]
        tensors['data_size'][not_starving_mask][can_grow_mask] *= (1 + applicable_growth_factors)


def aging_kernel(tensors, gpu_config):
    """
    Handles the monthly aging process for all active Digimon by calling
    specialized helper kernels.
    """
    active_mask = tensors['is_active']
    if not active_mask.any():
        return tensors

    # Step 1: Age up and handle death by old age
    died_of_old_age_mask = _increment_age_and_handle_death(tensors, active_mask)

    # <<< CHANGE START >>>
    # Step 1.5: Handle reproduction for those who just died
    if died_of_old_age_mask.any():
        tensors = initialization_kernels.reproduction_kernel(tensors, died_of_old_age_mask, gpu_config)
        # Update active_mask to exclude those who just died
        active_mask = tensors['is_active']
    # <<< CHANGE END >>>

    # Step 2: Update hunger and apply starvation
    starving_mask = _update_hunger_and_starvation(tensors, active_mask, gpu_config)

    # Step 3: Apply natural growth to those who are not starving
    not_starving_mask = ~starving_mask & active_mask
    if not_starving_mask.any():
        _apply_natural_growth(tensors, not_starving_mask, gpu_config)

    return tensors
