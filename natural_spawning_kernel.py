# natural_spawning_kernel.py
import torch
import initialization_kernels as init_kernels


def natural_spawning_kernel(tensors, gpu_config):
    """
    Handles the natural spawning of new Digieggs based on the amount of
    available, unused data in the Digiworld.
    """
    # Calculate the total data currently used by the active population
    active_mask = tensors['is_active']
    used_data = torch.sum(tensors['data_size'][active_mask])

    # Calculate the amount of data available for spawning
    available_data = gpu_config['total_data_size'] - used_data

    if available_data <= 0:
        return tensors

    # --- Probabilistic Spawning ---
    # The chance to spawn is proportional to the amount of free data.
    # We define a "chunk" of data and a spawn chance per chunk.
    data_chunk_size = 1000.0  # e.g., every 1000 GB of free data is one "chance"
    spawn_chance_per_chunk = 0.08  # 0.1% chance per chunk per month

    num_chunks = available_data / data_chunk_size

    # The number of new eggs is determined by a binomial distribution,
    # which is the proper way to model a series of independent chances.
    # For large numbers, this can be approximated by sampling.
    spawn_chances = torch.full((int(num_chunks),), spawn_chance_per_chunk, device=tensors['id'].device)
    num_new_eggs = torch.sum(torch.rand_like(spawn_chances) < spawn_chances).item()

    if num_new_eggs > 0:
        # print(f"The world's free data has led to the natural appearance of {num_new_eggs} new Digieggs.")
        tensors = init_kernels.spawn_kernel(
            tensors,
            num_new_eggs,
            initial_stage_idx=0,
            initial_stage_name='Digiegg',
            gpu_config=gpu_config
        )

    return tensors
