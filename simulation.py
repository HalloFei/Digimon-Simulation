# simulation.py
from digiworld import Digiworld


def main():
    """
    Main simulation entry point.
    Initializes and runs the Digiworld simulation.
    """
    print("--- GPU-Based Digiworld Simulation Starting ---")

    # Create an instance of the Digiworld
    my_world = Digiworld()

    # Run the simulation
    my_world.run_simulation()


if __name__ == "__main__":
    main()
