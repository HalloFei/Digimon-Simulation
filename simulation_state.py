# simulation_state.py
import torch


def create_simulation_tensors(max_population, device):
    """
    Initializes and returns a dictionary of tensors representing the entire
    simulation state, pre-allocated to the maximum population size.

    Args:
        max_population (int): The maximum number of individuals the simulation can hold.
        device (str): The compute device ('cuda' or 'cpu') to store the tensors on.

    Returns:
        dict: A dictionary where keys are attribute names and values are PyTorch tensors.
    """
    print(f"Allocating memory for {max_population:,} individuals on device '{device}'...")

    tensors = {
        # --- Core Attributes ---
        "id": torch.arange(max_population, dtype=torch.int32, device=device),
        "is_active": torch.zeros(max_population, dtype=torch.bool, device=device),
        "evol_stage": torch.zeros(max_population, dtype=torch.int8, device=device),

        # --- State Attributes with Optimized Types ---
        "age": torch.zeros(max_population, dtype=torch.int16, device=device),
        "age_limit": torch.zeros(max_population, dtype=torch.int16, device=device),
        "data_size": torch.zeros(max_population, dtype=torch.float32, device=device),
        "hunger": torch.zeros(max_population, dtype=torch.uint8, device=device),
        "evolution_modifier": torch.ones(max_population, dtype=torch.float16, device=device),

        # --- Battle & Location Attributes ---
        "win_streak": torch.zeros(max_population, dtype=torch.int16, device=device),
        "island_id": torch.zeros(max_population, dtype=torch.int8, device=device),
        "recent_losses": torch.zeros(max_population, dtype=torch.int8, device=device),
        # <<< CHANGE START >>>
        "location_x": torch.zeros(max_population, dtype=torch.float16, device=device),
        "location_y": torch.zeros(max_population, dtype=torch.float16, device=device),
        # <<< CHANGE END >>>
    }

    print("Memory allocation complete.")
    return tensors
