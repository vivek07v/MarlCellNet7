# MARLCellNet: Multi-Agent Reinforcement Learning for Adaptive Power Control in Multi-Cell Massive MIMO Networks
# Developed by Vivek Vignesh

"""
Environment Wrapper for Ray RLlib Compatibility
Converts PettingZoo multi-agent environment to single-agent environment for Ray RLlib
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Any, Tuple, Optional
from .marl_environment import MARLCellEnv


class MARLCellWrapper(gym.Env):
    """
    Wrapper to convert multi-agent MARLCellEnv to single-agent environment for Ray RLlib
    
    This wrapper treats the multi-agent environment as a single-agent environment
    where the agent controls all base stations simultaneously.
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize the wrapper
        
        Args:
            config: Configuration dictionary for the environment
        """
        super().__init__()
        
        if config is None:
            config = {}
        
        # Create the multi-agent environment
        self.marl_env = MARLCellEnv(
            N=config.get('N', 7),
            M=config.get('M', 32),
            K=config.get('K', 10),
            Ns=config.get('Ns', 10),
            min_P=config.get('min_P', -20),
            max_P=config.get('max_P', 23),
            num_P=config.get('num_P', 10),
            dtype=config.get('dtype', np.float32),
            enable_mobility=config.get('enable_mobility', True),
            enable_traffic_patterns=config.get('enable_traffic_patterns', True),
            enable_channel_aging=config.get('enable_channel_aging', True),
            enable_interference_coordination=config.get('enable_interference_coordination', True)
        )
        
        # Single-agent action space: flattened actions for all agents
        self.num_agents = len(self.marl_env.possible_agents)
        self.action_space_size = self.marl_env.action_spaces[self.marl_env.possible_agents[0]].n
        
        # Action space: flattened discrete actions (total combinations)
        self.total_action_space_size = self.action_space_size ** self.num_agents
        self.action_space = spaces.Discrete(self.total_action_space_size)
        
        # Observation space: concatenated observations for all agents
        self.obs_dim = self.marl_env.observation_spaces[self.marl_env.possible_agents[0]].shape[0]
        self.observation_space = spaces.Box(
            low=np.tile(self.marl_env.observation_spaces[self.marl_env.possible_agents[0]].low, self.num_agents),
            high=np.tile(self.marl_env.observation_spaces[self.marl_env.possible_agents[0]].high, self.num_agents),
            dtype=self.marl_env.dtype
        )
        
        # State variables
        self.current_observations = None
        self.current_rewards = None
        self.current_terminations = None
        self.current_truncations = None
        self.current_infos = None
        
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[np.ndarray, dict]:
        """
        Reset the environment
        
        Returns:
            observation: Concatenated observations from all agents
            info: Information dictionary
        """
        # Reset the multi-agent environment
        observations, infos = self.marl_env.reset(seed=seed, options=options)
        
        # Concatenate observations from all agents
        obs_list = []
        for agent in self.marl_env.possible_agents:
            obs_list.append(observations[agent])
        
        self.current_observations = np.concatenate(obs_list)
        
        # Create info dictionary
        info = {
            'agent_observations': observations,
            'agent_infos': infos,
            'num_agents': self.num_agents,
            'global_sum_rate': infos[self.marl_env.possible_agents[0]].get('global_sum_rate', 0.0),
            'total_power': infos[self.marl_env.possible_agents[0]].get('total_power', 0.0)
        }
        
        return self.current_observations, info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """
        Execute one step in the environment
        
        Args:
            action: Single integer action representing combination of all agent actions
            
        Returns:
            observation: Concatenated observations from all agents
            reward: Global reward (sum of all agent rewards)
            terminated: Whether any agent is terminated
            truncated: Whether any agent is truncated
            info: Information dictionary
        """
        # Convert single action to multi-agent actions using base conversion
        actions = {}
        remaining_action = action
        
        for i, agent in enumerate(self.marl_env.possible_agents):
            agent_action = remaining_action % self.action_space_size
            actions[agent] = agent_action
            remaining_action = remaining_action // self.action_space_size
        
        # Step the multi-agent environment
        observations, rewards, terminations, truncations, infos = self.marl_env.step(actions)
        
        # Concatenate observations from all agents
        obs_list = []
        for agent in self.marl_env.possible_agents:
            obs_list.append(observations[agent])
        
        self.current_observations = np.concatenate(obs_list)
        
        # Calculate global reward (sum of all agent rewards)
        global_reward = sum(rewards.values())
        
        # Check if any agent is terminated or truncated
        terminated = any(terminations.values())
        truncated = any(truncations.values())
        
        # Create info dictionary
        info = {
            'agent_observations': observations,
            'agent_rewards': rewards,
            'agent_terminations': terminations,
            'agent_truncations': truncations,
            'agent_infos': infos,
            'num_agents': self.num_agents,
            'global_sum_rate': infos[self.marl_env.possible_agents[0]].get('global_sum_rate', 0.0),
            'total_power': infos[self.marl_env.possible_agents[0]].get('total_power', 0.0),
            'individual_rewards': list(rewards.values())
        }
        
        return self.current_observations, global_reward, terminated, truncated, info
    
    def render(self):
        """Render the environment"""
        self.marl_env.render()
    
    def close(self):
        """Close the environment"""
        self.marl_env.close()
    
    def get_env_info(self):
        """Get environment information"""
        env_info = self.marl_env.get_env_info()
        env_info['wrapper_type'] = 'single_agent'
        env_info['action_space_size'] = self.action_space_size
        env_info['observation_space_dim'] = self.observation_space.shape[0]
        return env_info
