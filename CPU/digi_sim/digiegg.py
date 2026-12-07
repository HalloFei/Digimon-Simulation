from CPU import config


class Digiegg:
    def __init__(self):  # Hatches in 3 months (1/4 of a year)
        self.hatch_timer = config.DIGIMON['hatch_timer_months']

    def age_up(self):
        self.hatch_timer -= 1
        return self.hatch_timer <= 0  # Returns True if it's ready to hatch
