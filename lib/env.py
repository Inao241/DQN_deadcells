from lib import Actions, GetHp, timing
from lib.SendKey import PressKey, ReleaseKey
import time
import torch

UP_ARROW = 0x26
R = 0x52
device = 'cuda'


class env:
    def __init__(self):
        self.hp_getter = GetHp.Hp_getter()
        self.win = 0
        self.round = 0
        self.last_walk_extra_s = 0.0  # extra walking the last reset needed until the boss HP showed up
        self.door_missed = False  # the last reset's R did not load the level (3x only), no walk was done

    def _reset(self):
        self.round += 1
        # Real time (loading is not sped up by the speedhack): the death screen / respawn and the
        # level load after the 2nd R (shorter at 3x, see lib/timing.py). Game time (timing.gsleep,
        # x 2/speed): everything the character does while a key is held - walking right while
        # pressing R (too long at 5x and it walks past the door, 2026-10-31 14:22) and the walk into
        # the boss room.
        fast = timing.fast_reset()
        Actions.Nothing()
        time.sleep(timing.FAST_DEATH_WAIT_S if fast else timing.DEATH_WAIT_S)  # death screen + respawn

        Actions.Move_Right()

        PressKey(R)
        timing.gsleep(0.1)
        ReleaseKey(R)
        timing.gsleep(0.5)  # still walking right (game time)
        Actions.Nothing()

        # PressKey(UP_ARROW)
        # time.sleep(3.5)
        # ReleaseKey(UP_ARROW)
        # Actions.Move_Right()
        # time.sleep(2.5)
        # Actions.Nothing()
        PressKey(R)
        timing.gsleep(0.1)
        ReleaseKey(R)
        self.door_missed = False
        if fast:
            self.door_missed = not self._wait_level_load()
            if self.door_missed:
                return  # stay by the door: walking on would pass it, see GameSession.reset
        else:
            time.sleep(timing.LOAD_WAIT_S)  # level load (real time)
        self._walk_in()

    def retry_door(self, step_right):
        # The level did not load. The reset's 1st R opens the gate at the respawn point, the 2nd (after
        # the walk right) enters the Concierge door. Either was lost, so press R where the player stands
        # (it does whichever is due), with small steps towards the door. Never left: the hub's other
        # doors are on that side.
        if step_right:
            Actions.Move_Right()
            timing.gsleep(timing.DOOR_STEP_G)
            Actions.Nothing()
        PressKey(R)
        timing.gsleep(0.1)
        ReleaseKey(R)
        self.door_missed = not self._wait_level_load()
        if not self.door_missed:
            self._walk_in()

    def _walk_in(self):
        Actions.Move_Right()
        timing.gsleep(4)  # walk into the boss room: same game time (= same distance) at every speed
        # if the load took longer, part of that walk was lost: keep holding right until the boss
        # HP can be read (= the level is loaded), at most WALK_EXTRA_MAX_S real seconds
        self.last_walk_extra_s = 0.0
        while not self.hp_getter.get_boss_hp() and self.last_walk_extra_s < timing.WALK_EXTRA_MAX_S:
            time.sleep(timing.WALK_POLL_S)
            self.last_walk_extra_s += timing.WALK_POLL_S
        Actions.Nothing()

    def _wait_level_load(self):
        # The boss HP can be read once the level is loaded, before the walk. False = it never showed
        # (the R was lost).
        waited = 0.0
        while waited < timing.FAST_LOAD_TIMEOUT_S:
            if self.hp_getter.get_boss_hp() > 1:
                time.sleep(timing.FAST_LOAD_MARGIN_S)
                return True
            time.sleep(timing.WALK_POLL_S)
            waited += timing.WALK_POLL_S
        return False

    def step(self, move, action, pre_player_hp, pre_Boss_hp):
        Actions.take_move(move)
        Actions.take_action(action)
        player_hp = self.hp_getter.get_self_hp()
        boss_hp = self.hp_getter.get_boss_hp()
        is_done = player_hp <= 1

        boss_damaged = 0
        player_damaged = 0

        # Win and lose conditions
        if player_hp > 1 and boss_hp <= 1:
            self.win += 1
            print(f'\nwin,total_win:{self.win},win_rate:{self.win/self.round}')
            # Win
            return (100, True, player_hp, boss_hp, player_damaged, boss_damaged)

        if player_hp <= 1:
            print(
                f'\nloss,total_win:{self.win},win_rate:{self.win/self.round}')
            # Loss
            return (-10, True, player_hp, boss_hp, player_damaged, boss_damaged)

        boss_damaged = pre_Boss_hp - boss_hp
        player_damaged = pre_player_hp - player_hp

        normalized_boss_damage = min(boss_damaged / 2000, 1)
        normalized_player_damage = min(player_damaged / 1000, 1)

        boss_damaged_reward = 3 * normalized_boss_damage
        player_damaged_penalty = 5 * normalized_player_damage

        # Reward for dodging
        dodge_reward = 0.1 if action in {
            1, 2, 3} and player_damaged == 0 else 0

        # Calculate total reward
        total_reward = boss_damaged_reward - player_damaged_penalty + dodge_reward-0.01
        total_reward = max(min(total_reward, 5), -5)

        return (total_reward, is_done, player_hp, boss_hp, player_damaged, boss_damaged)
