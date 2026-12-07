import config
from digi_sim.digiworld import Digiworld


def main():
    """
    Main simulation entry point.
    Initializes and runs the Digiworld simulation.
    """
    print("--- Digiworld Simulation Starting ---")

    # Initialize the world using parameters from the config file
    my_world = Digiworld(
        initial_population_size=config.WORLD['initial_population'],
        world_data_size=config.WORLD['total_data_size']
    )

    # Run the simulation for the configured number of months
    for _ in range(config.WORLD['simulation_length_months']):
        my_world.update_step()

    my_world.save_log_to_file()  # <--- ADD THIS LINE
    print("\n--- Simulation Complete ---")


# This standard entry point check is crucial for multiprocessing to work correctly on all platforms.
if __name__ == "__main__":
    main()
