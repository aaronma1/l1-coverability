import tiles3 as tc
import numpy as np

class MountainCarTileCoder:
    def __init__(self, iht_size=4096, num_tilings=8, num_tiles=8, s_dim = 2, act_dim=1):
        """
        Initializes the MountainCar Tile Coder
        Initializers:
        iht_size -- int, the size of the index hash table, typically a power of 2
        num_tilings -- int, the number of tilings
        num_tiles -- int, the number of tiles. Here both the width and height of the
                     tile coder are the same
        Class Variables:
        self.iht -- tc.IHT, the index hash table that the tile coder will use
        self.num_tilings -- int, the number of tilings the tile coder will use
        self.num_tiles -- int, the number of tiles the tile coder will use
        """
        self.state_upper = np.array([0.5, 0.07])
        self.state_lower = np.array([-1.2, -0.07])

        self.act_upper = np.array(1)
        self.act_lower = np.array(-1)

        self.iht = tc.IHT(iht_size)
        self.num_tilings = num_tilings
        self.num_tiles = num_tiles

    def tile_state(self, state):
        """
        Takes in a position and velocity from the mountaincar environment
        and returns a numpy array of active tiles.
        
        Arguments:
        position -- float, the position of the agent between -1.2 and 0.5
        velocity -- float, the velocity of the agent between -0.07 and 0.07
        returns:
        tiles - np.array, active tiles
        """
        state_normalized = self.num_tiles  * np.divide(state - self.state_lower, self.state_upper - self.state_lower)
        tiles = tc.tiles(self.iht, self.num_tilings, list(state_normalized))
        return np.array(tiles)    
    
    def tile_action(self, action):
        """
        Takes in a position and velocity from the mountaincar environment
        and returns a numpy array of active tiles.
        
        Arguments:
        position -- float, the position of the agent between -1.2 and 0.5
        velocity -- float, the velocity of the agent between -0.07 and 0.07
        returns:
        tiles - np.array, active tiles
        """
        action_normalized = self.num_act_tiles * np.divide(action)

        return np.array(tiles)



# class RandomAgent:


class QLearningAgent:

    def __init__(self, tilecoder):
        self.tilecoder =  tilecoder
        self.Q_w = np.zeros(tilecoder.sa_shape())


        # We initialize self.w to three times the iht_size. Recall this is because
        # we need to have one set of weights for each action.
        self.w = np.ones(shape=tilecoder.sa_shape) * self.initial_weights
        
    def learn_offline_policy(transitions, reward_fn=None):
        pass

    
    def select_action_epsilon_greedy(self, state):





    def learn_policy(env, T, episodes,  reward_fn = None):
        # train q learning agent by interacting with the environment

        for i in range(episodes):
            env = env.reset()


            for i in range(T):




            





import itertools
if __name__ == "__main__":

    pos_tests = np.linspace(-1.2, 0.5, num=5)
    vel_tests = np.linspace(-0.07, 0.07, num=5)
    tests = list(itertools.product(pos_tests, vel_tests))
    mctc = MountainCarTileCoder(iht_size=1024, num_tilings=8, num_tiles=2)
