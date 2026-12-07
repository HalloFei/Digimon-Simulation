# battle_kernels.py
import torch
import config
import initialization_kernels as init_kernels


def _handle_battle_outcomes(tensors, attacker_indices, defender_indices, gpu_config):
    """
    Calculates battle outcomes and applies results (data transfer, death, movement).
    """
    num_battles = len(attacker_indices)
    if num_battles == 0: return tensors

    attacker_ranks = gpu_config['ranks_by_stage'][tensors['evol_stage'][attacker_indices].long()]
    defender_ranks = gpu_config['ranks_by_stage'][tensors['evol_stage'][defender_indices].long()]
    attacker_data = tensors['data_size'][attacker_indices]
    defender_data = tensors['data_size'][defender_indices]

    attacker_power = attacker_data * (gpu_config['stage_advantage_multiplier'] ** attacker_ranks)
    defender_power = defender_data * (gpu_config['stage_advantage_multiplier'] ** defender_ranks)
    total_power = attacker_power + defender_power
    total_power[total_power == 0] = 1.0
    attacker_win_chance = attacker_power / total_power

    random_outcomes = torch.rand(num_battles, device=tensors['id'].device)
    attackers_win_mask = random_outcomes < attacker_win_chance

    winner_indices = torch.where(attackers_win_mask, attacker_indices, defender_indices)
    loser_indices = torch.where(attackers_win_mask, defender_indices, attacker_indices)

    loser_data_reward = tensors['data_size'][loser_indices] * gpu_config['data_reward_factor']

    winner_locations_x = tensors['location_x'][loser_indices]
    winner_locations_y = tensors['location_y'][loser_indices]
    tensors['location_x'][winner_indices] = winner_locations_x
    tensors['location_y'][winner_indices] = winner_locations_y

    tensors['data_size'][winner_indices] += loser_data_reward
    tensors['hunger'][winner_indices] = 0
    tensors['is_active'][loser_indices] = False

    death_mask = torch.zeros_like(tensors['is_active'])
    death_mask[loser_indices] = True
    tensors = init_kernels.reproduction_kernel(tensors, death_mask, gpu_config)

    return tensors


def _find_opponents_1D_hash(tensors, fighter_mask, gpu_config):
    """
    High-performance, memory-efficient opponent finding algorithm using
    1D spatial hashing and parallel conflict resolution.
    """
    all_attackers = []
    all_defenders = []

    for island_id in range(1, config.WORLD['number_of_islands']):
        on_island_mask = tensors['island_id'] == island_id
        island_fighter_mask = fighter_mask & on_island_mask

        if torch.sum(island_fighter_mask) < 2:
            continue

        fighter_indices = torch.where(island_fighter_mask)[0]
        num_fighters = len(fighter_indices)

        # --- 1. Linearize 2D Space ---
        loc_x = tensors['location_x'][fighter_indices]
        loc_y = tensors['location_y'][fighter_indices]
        spatial_keys = _compute_interleaved_key(loc_x, loc_y)

        # Sort fighters by their 1D spatial key
        _, sorted_local_indices = torch.sort(spatial_keys)

        # --- 2. Propose Targets in Parallel ---
        window = config.BATTLE['SEARCH_WINDOW_SIZE'] // 2

        # Create tensors of neighbors for all fighters simultaneously
        neighbor_indices = torch.arange(-window, window + 1, device=tensors['id'].device)
        neighbor_indices = neighbor_indices[neighbor_indices != 0]  # Exclude self

        # Use broadcasting to get the indices of all neighbors for every fighter
        candidate_indices = torch.arange(num_fighters, device=tensors['id'].device).unsqueeze(1) + neighbor_indices
        candidate_indices.clamp_(0, num_fighters - 1)  # Clamp to valid range

        # Gather stats for all candidates
        candidate_global_indices = fighter_indices[sorted_local_indices[candidate_indices]]
        candidate_loc_x = tensors['location_x'][candidate_global_indices]
        candidate_loc_y = tensors['location_y'][candidate_global_indices]

        # Calculate distances only to neighbors
        sorted_loc_x = loc_x[sorted_local_indices].unsqueeze(1)
        sorted_loc_y = loc_y[sorted_local_indices].unsqueeze(1)
        distances = torch.sqrt((sorted_loc_x - candidate_loc_x) ** 2 + (sorted_loc_y - candidate_loc_y) ** 2)

        # Filter by prey range
        sorted_data_sizes = tensors['data_size'][fighter_indices[sorted_local_indices]]
        prey_ranges = gpu_config['prey_range_base'] + (gpu_config['prey_range_scale'] * sorted_data_sizes.pow(1 / 2))

        in_range_mask = distances <= prey_ranges.unsqueeze(1)

        # Find the best target (strongest in range) for each fighter
        candidate_data = tensors['data_size'][candidate_global_indices]
        masked_data = torch.where(in_range_mask, candidate_data, -1.0)

        best_target_in_window_idx = torch.argmax(masked_data, dim=1)

        # Get the global index of the proposed defender for each attacker
        proposed_defender_indices = candidate_global_indices.gather(1, best_target_in_window_idx.unsqueeze(1)).squeeze(
            1)

        # --- 3. Resolve Conflicts Atomically ---
        attacker_global_indices = fighter_indices[sorted_local_indices]

        # Create a tensor to store the data size of the strongest attacker for each defender
        defender_claims = torch.zeros(config.GPU_SETTINGS['MAX_POPULATION'], dtype=torch.float32,
                                      device=tensors['id'].device)

        # Use scatter_reduce to perform an atomic-like "max" operation.
        # Each attacker "votes" for its target with its data size. The max value wins.
        defender_claims.scatter_reduce_(0, proposed_defender_indices, attacker_global_indices.float(), reduce='amax',
                                        include_self=False)

        # Check which attackers won their claim
        winning_attackers_mask = defender_claims[proposed_defender_indices] == attacker_global_indices.float()

        # Filter out proposals where no valid target was found
        valid_proposal_mask = masked_data.max(dim=1).values != -1.0
        final_mask = winning_attackers_mask & valid_proposal_mask

        final_attackers = attacker_global_indices[final_mask]
        final_defenders = proposed_defender_indices[final_mask]

        all_attackers.append(final_attackers)
        all_defenders.append(final_defenders)

    if not all_attackers:
        return (torch.tensor([], dtype=torch.long, device=tensors['id'].device),
                torch.tensor([], dtype=torch.long, device=tensors['id'].device))

    return torch.cat(all_attackers), torch.cat(all_defenders)


def _compute_interleaved_key(x, y):
    """
    Computes a 1D spatial key from 2D coordinates using bit interleaving.
    This is a simplified Morton code, effective for spatial sorting.
    """
    x = x.long()
    y = y.long()

    def spread_bits(n):
        n = (n | (n << 8)) & 0x00FF00FF
        n = (n | (n << 4)) & 0x0F0F0F0F
        n = (n | (n << 2)) & 0x33333333
        n = (n | (n << 1)) & 0x55555555
        return n

    return spread_bits(x) | (spread_bits(y) << 1)


def battle_kernel(tensors, gpu_config):
    """
    Manages the entire battle phase.
    """
    active_mask = tensors['is_active']
    hungry_mask = tensors['hunger'] >= gpu_config['hunger_to_battle_threshold']
    can_fight_mask = tensors['evol_stage'] > 1
    fighter_mask = active_mask & hungry_mask & can_fight_mask

    if torch.sum(fighter_mask) < 2:
        # <<< CHANGE START >>>
        return tensors, 0  # Return 0 battles if no one can fight
        # <<< CHANGE END >>>

    attacker_indices, defender_indices = _find_opponents_1D_hash(tensors, fighter_mask, gpu_config)

    # <<< CHANGE START >>>
    num_battles = len(attacker_indices)
    if num_battles > 0:
        tensors = _handle_battle_outcomes(tensors, attacker_indices, defender_indices, gpu_config)

    return tensors, num_battles  # Return the updated tensors and the battle count
    # <<< CHANGE END >>>
