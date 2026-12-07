Project Briefing: GPU-Based Digimon Simulation
Project Goal
I want to convert my existing CPU-based, object-oriented Digimon simulation into a GPU-accelerated version. The goal is to simulate millions of Digimon efficiently by redesigning the model to be data-parallel.

Core Concepts
The current simulation is an Agent-Based Model (ABM) where each Digimon is a complex Python object with its own state and methods. The new GPU model will be Data-Parallel, representing the entire population as large numerical arrays (tensors) and applying mathematical operations to them simultaneously.

Agent State (Digimon Attributes)
Each Digimon is defined by the following core attributes, which will need to become large arrays in the new model:

id: Unique identifier.

age: In months.

age_limit: Max lifespan.

evol_stage: An integer representing the stage (e.g., 1=Baby, 2=Rookie).

data_size: A float representing its power.

hunger: A float from 0.0 to 1.0.

win_streak: An integer for consecutive battle wins.

island_id: An integer for parallel processing.

Simulation Rules & Logic
The simulation progresses in monthly time steps, with the following key rules that need to be approximated in the new model:

Evolution:

Babies evolve to Rookies at a fixed age (age_threshold).

Other stages evolve when their data_size exceeds a stage-specific evolution_threshold.

This threshold is randomized for each Digimon using a variability factor.

Special Rule: Champions must also achieve a win_streak_required (e.g., 5 consecutive wins) to be eligible to evolve to Ultimate.

Natural Growth:

Digimon naturally gain a percentage of data_size each month.

This growth factor is different for each evolution stage.

Growth stops when a Digimon reaches 80% of the data needed for its next evolution (natural_growth_block).

Battle:

Digimon fight when their hunger exceeds a threshold.

They can only fight Digimon on the same island_id.

They can fight opponents one stage above, one stage below, or at the same stage.

There is a high probability (predator_prey_chance) of attacking a weaker opponent if one is available.

Winning a battle increases data_size and win_streak; losing resets win_streak.

Death:

Digimon die if their age exceeds their age_limit.

They also die if they accumulate a certain number of losses (brutality_loss_count) in their recent battle history (history_length).

Reproduction & Spawning:

Champions and higher stages leave behind a Digiegg when they die.

New Digieggs can also spawn naturally based on the amount of available data in the world.

Current Implementation
I have a complete, working CPU-based version of this simulation in Python using multiprocessing. The files (config.py, digimon.py, digiworld.py) are available as a detailed reference for the specific formulas and logic.