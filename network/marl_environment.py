# MARLCellNet: Multi-Agent Reinforcement Learning for Adaptive Power Control in Multi-Cell Massive MIMO Networks
# Developed by Vivek Vignesh

"""
Multi-Agent Environment Implementation for MARLCellNet
Converts single-agent SmartCellRL to multi-agent MARL using PettingZoo API
"""
import numpy as np
from pettingzoo import ParallelEnv
from gymnasium import spaces
from . import network_utils
import random
from typing import Dict, List, Tuple, Any, Optional


class MARLCellEnv(ParallelEnv):
    """
    Multi-Agent Environment for Base Station Power Control
    
    Each base station (BS) is an independent agent that learns to control its transmission power
    to maximize the global network sum-rate while minimizing interference and power consumption.
    """
    
    metadata = {"render_modes": ["human"], "name": "marl_cell_v0"}
    
    def __init__(
        self,
        N=7,  # Number of base stations (agents)
        M=32,  # Number of antennas per base station
        K=10,  # Number of users per cell
        Ns=10,  # Number of channel samples
        min_P=-20,  # Minimum transmission power [dBm]
        max_P=23,  # Maximum transmission power [dBm]
        num_P=10,  # Number of discrete power levels
        dtype=np.float32,
        enable_mobility=True,
        enable_traffic_patterns=True,
        enable_channel_aging=True,
        enable_interference_coordination=True,
        render_mode=None,
    ):
        """
        Initialize the multi-agent MARLCell environment
        
        Args:
            N: Number of base stations (agents)
            M: Number of antennas per base station
            K: Number of users per cell
            Ns: Number of channel samples
            min_P: Minimum transmission power [dBm]
            max_P: Maximum transmission power [dBm]
            num_P: Number of discrete power levels
            dtype: Data type for computations
            enable_mobility: Enable user mobility simulation
            enable_traffic_patterns: Enable dynamic traffic patterns
            enable_channel_aging: Enable channel aging effects
            enable_interference_coordination: Enable advanced interference coordination
            render_mode: Rendering mode
        """
        super().__init__()
        
        self.dtype = dtype
        self.N = N  # number of base stations (agents)
        self.M = M  # number of BS transmission antennas
        self.K = K  # number of UEs in a cell
        self.Ns = Ns  # number of samples
        self.min_P = min_P  # minimum transmission power [dBm]
        self.max_P = max_P  # maximum transmission power [dBm]
        self.num_P = num_P  # number of action space
        self.render_mode = render_mode
        
        # Enhanced features
        self.enable_mobility = enable_mobility
        self.enable_traffic_patterns = enable_traffic_patterns
        self.enable_channel_aging = enable_channel_aging
        self.enable_interference_coordination = enable_interference_coordination
        
        # Define agent names (one for each base station)
        self.possible_agents = [f"bs_{i}" for i in range(self.N)]
        self.agents = self.possible_agents[:]
        
        # Initialize power levels
        self.action_value = self.get_power()
        self.action_num = len(self.action_value)
        
        # Define action and observation spaces for each agent
        self.action_spaces = {
            agent: spaces.Discrete(self.action_num) for agent in self.possible_agents
        }
        
        # Local observation space for each agent: [power, local_sinr, local_rate, interference, mobility_factor, traffic_load, channel_age]
        self.observation_spaces = {
            agent: spaces.Box(
                low=np.array([
                    self.min_P,  # power
                    -100.0,      # local_sinr
                    -100.0,      # local_rate
                    0.0,         # interference
                    0.0,         # mobility factor
                    0.0,         # traffic load
                    0.0          # channel age
                ], dtype=self.dtype),
                high=np.array([
                    self.max_P,  # power
                    100.0,       # local_sinr
                    100.0,       # local_rate
                    100.0,       # interference
                    1.0,         # mobility factor
                    1.0,         # traffic load
                    1.0          # channel age
                ], dtype=self.dtype),
                dtype=dtype,
            ) for agent in self.possible_agents
        }
        
        # Initialize state variables
        self.states = {agent: None for agent in self.possible_agents}
        self.downlink_rates = None
        self.rate_history = []
        self.count = 0
        
        # Enhanced environment dynamics
        self.mobility_factor = 0.0
        self.traffic_load = 0.5
        self.channel_age = 0.0
        self.interference_history = []
        self.power_history = []
        
        # Dynamic parameters
        self.time_step = 0
        self.channel_update_interval = 5
        self.traffic_pattern_phase = 0.0
        
        # Initialize the channel matrices
        self.H, self.H_gain = network_utils.get_local_scatter(
            self.N, self.M, self.K, self.Ns
        )
        self.precoding = network_utils.antenna_selection(self.H, ant_sel=False)
        
        # Initialize mobility and traffic patterns
        if self.enable_mobility:
            self.user_positions = self._initialize_user_positions()
            self.mobility_speed = np.random.uniform(0.1, 0.5, (self.N, self.K))
        
        if self.enable_traffic_patterns:
            self.traffic_demands = np.random.uniform(0.1, 1.0, (self.N, self.K))
    
    def _initialize_user_positions(self):
        """Initialize random user positions within cells"""
        positions = np.random.uniform(-50, 50, (self.N, self.K, 2))
        return positions
    
    def _update_mobility(self):
        """Update user positions based on mobility model"""
        if not self.enable_mobility:
            return
            
        movement = np.random.normal(0, 0.5, (self.N, self.K, 2))
        self.user_positions += movement * self.mobility_speed[:, :, np.newaxis]
        self.user_positions = np.clip(self.user_positions, -50, 50)
        
        avg_movement = np.mean(np.linalg.norm(movement, axis=2))
        self.mobility_factor = min(1.0, avg_movement * 2.0)
    
    def _update_traffic_patterns(self):
        """Update traffic patterns based on time and user behavior"""
        if not self.enable_traffic_patterns:
            return
            
        self.traffic_pattern_phase += 0.1
        base_traffic = 0.5 + 0.3 * np.sin(self.traffic_pattern_phase)
        
        noise = np.random.normal(0, 0.1, (self.N, self.K))
        self.traffic_demands = np.clip(base_traffic + noise, 0.1, 1.0)
        self.traffic_load = np.mean(self.traffic_demands)
    
    def _update_channel_aging(self):
        """Update channel aging effects"""
        if not self.enable_channel_aging:
            return
            
        self.channel_age = min(1.0, self.time_step * 0.01)
        
        if self.time_step % self.channel_update_interval == 0:
            self.H, self.H_gain = network_utils.get_local_scatter(
                self.N, self.M, self.K, self.Ns
            )
            self.precoding = network_utils.antenna_selection(self.H, ant_sel=False)
    
    def get_power(self):
        """Generate power levels with enhanced granularity"""
        power_set = np.hstack([
            np.zeros((1), dtype=self.dtype),
            1e-3 * pow(10.0, np.linspace(self.min_P, self.max_P, self.num_P - 1) / 10.0),
        ])
        return power_set
    
    def get_rate(self, channel, precoding, power_allocation):
        """
        Calculate enhanced downlink user-rate with dynamic conditions
        
        Args:
            channel: channel matrix
            precoding: precoding matrix
            power_allocation: power allocation for each base station
            
        Returns:
            rate: downlink user-rate [bits/s/Hz] for each cell
        """
        H, V = channel, precoding
        W = network_utils.complex_normalize(V, -1)
        
        interval, N, K, M = H.shape[0], H.shape[1], H.shape[3], H.shape[4]
        intercell_intf = np.zeros((N, K))
        intracell_intf = np.zeros((interval, N, K))
        sig = np.zeros((interval, N, K), dtype=self.dtype)
        
        # Apply channel aging effects
        if self.enable_channel_aging:
            aging_factor = 1.0 - 0.3 * self.channel_age
            H = H * aging_factor
        
        # Apply mobility effects
        if self.enable_mobility:
            mobility_factor = 1.0 - 0.2 * self.mobility_factor
            H = H * mobility_factor
        
        for n in range(interval):
            for l in range(N):
                H_l = H[n, l]  # (N, K, M)
                for k in range(K):
                    w_l = W[n, l]  # (K, M)
                    H_llk = H_l[l, k]  # (M, ) the channel between l-th BS to user k
                    p_l = np.abs(np.dot(w_l.conj(), H_llk)) ** 2
                    sig[n, l, k] = p_l[k]
                    intracell_intf[n, l, k] = p_l.sum() - p_l[k]
                    
                    if N > 1:
                        idx_othercell = list(range(N))
                        idx_othercell.remove(l)
                        H_intercell = H[n, idx_othercell, l : l + 1, k]
                        w_intercell = W[n, idx_othercell]
                        p_inter = np.abs(w_intercell @ H_intercell.swapaxes(-1, -2)) ** 2
                        intercell_intf[l, k] = intercell_intf[l, k] + p_inter.sum() / interval
        
        # Enhanced interference calculation with coordination
        if self.enable_interference_coordination:
            coordination_factor = 0.8
            intercell_intf *= coordination_factor
        
        # Apply power allocation for each base station
        int_noise = np.zeros_like(intercell_intf)
        for l in range(N):
            int_noise[l] = power_allocation[l] * intercell_intf[l] + power_allocation[l] * intracell_intf[n, l] + 1
        
        self.sinr = np.zeros_like(sig)
        for l in range(N):
            self.sinr[:, l] = power_allocation[l] * sig[:, l] / int_noise[l]
        
        # Apply traffic demand scaling
        if self.enable_traffic_patterns:
            rate = np.log2(1 + self.sinr).mean(axis=0) * self.traffic_demands
        else:
            rate = np.log2(1 + self.sinr).mean(axis=0)
        
        return rate
    
    def _calculate_local_observation(self, agent_idx: int, power: float, rates: np.ndarray, sinr: np.ndarray) -> np.ndarray:
        """
        Calculate local observation for a specific agent (base station)
        
        Args:
            agent_idx: Index of the base station agent
            power: Current power level for this agent
            rates: Rate matrix for all cells
            sinr: SINR matrix for all cells
            
        Returns:
            Local observation for the agent
        """
        # Local metrics for this base station
        if agent_idx < len(rates):
            local_rate = float(np.mean(rates[agent_idx])) if hasattr(rates[agent_idx], '__len__') else float(rates[agent_idx])
        else:
            local_rate = 0.0
            
        if agent_idx < sinr.shape[1]:
            local_sinr = float(np.mean(sinr[:, agent_idx]))
        else:
            local_sinr = 0.0
        
        # Calculate interference experienced by this cell
        interference = 0.0
        if hasattr(self, 'sinr') and self.sinr.size > 0:
            # Interference from other cells to this cell
            other_cells = [i for i in range(self.N) if i != agent_idx]
            if other_cells:
                interference = float(np.mean([np.mean(self.sinr[:, i]) for i in other_cells]))
        
        # Local traffic demand
        if agent_idx < len(self.traffic_demands):
            local_traffic = float(np.mean(self.traffic_demands[agent_idx])) if hasattr(self.traffic_demands[agent_idx], '__len__') else float(self.traffic_demands[agent_idx])
        else:
            local_traffic = 0.5
        
        observation = np.array([
            float(power),              # current power
            local_sinr,                # local SINR
            local_rate,                # local rate
            interference,              # interference level
            float(self.mobility_factor),  # mobility factor
            local_traffic,             # local traffic load
            float(self.channel_age)    # channel age
        ], dtype=self.dtype)
        
        return observation
    
    def _calculate_global_reward(self, rates: np.ndarray, power_allocation: np.ndarray) -> float:
        """
        Calculate global reward signal for all agents
        
        Args:
            rates: Rate matrix for all cells
            power_allocation: Power allocation for all base stations
            
        Returns:
            Global reward value
        """
        # Global sum-rate
        global_sum_rate = np.sum(rates)
        
        # Power efficiency penalty
        total_power = np.sum(power_allocation)
        power_penalty = 0.1 * total_power
        
        # Interference penalty
        interference_penalty = 0.0
        if hasattr(self, 'sinr') and self.sinr.size > 0:
            avg_interference = np.mean(self.sinr)
            interference_penalty = 0.05 * avg_interference
        
        # Mobility penalty
        mobility_penalty = 0.02 * self.mobility_factor
        
        # Traffic satisfaction bonus
        traffic_bonus = 0.1 * self.traffic_load
        
        # Channel aging penalty
        aging_penalty = 0.03 * self.channel_age
        
        # Fairness bonus (encourage balanced rates across cells)
        fairness_bonus = 0.0
        if len(self.rate_history) > 1:
            rate_variance = np.var([np.sum(r) for r in self.rate_history[-5:]])
            fairness_bonus = 0.05 * (1.0 - min(1.0, rate_variance))
        
        # Stability bonus (reward consistent performance)
        stability_bonus = 0.0
        if len(self.power_history) > 3:
            power_stability = 1.0 - np.std(self.power_history[-3:]) / (np.mean(self.power_history[-3:]) + 1e-6)
            stability_bonus = 0.02 * max(0, power_stability)
        
        total_reward = (
            global_sum_rate 
            - power_penalty 
            - interference_penalty 
            - mobility_penalty 
            + traffic_bonus 
            - aging_penalty 
            + fairness_bonus 
            + stability_bonus
        )
        
        return float(total_reward)
    
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[Dict[str, np.ndarray], Dict[str, dict]]:
        """
        Reset the multi-agent environment to initial state
        
        Returns:
            observations: Dictionary of observations for each agent
            infos: Dictionary of info for each agent
        """
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
        
        # Reset dynamic parameters
        self.time_step = 0
        self.mobility_factor = 0.0
        self.traffic_load = 0.5
        self.channel_age = 0.0
        self.traffic_pattern_phase = 0.0
        
        # Initialize the channel matrices
        self.H, self.H_gain = network_utils.get_local_scatter(
            self.N, self.M, self.K, self.Ns
        )
        self.precoding = network_utils.antenna_selection(self.H, ant_sel=False)
        
        # Initialize mobility and traffic
        if self.enable_mobility:
            self.user_positions = self._initialize_user_positions()
            self.mobility_speed = np.random.uniform(0.1, 0.5, (self.N, self.K))
        
        if self.enable_traffic_patterns:
            self.traffic_demands = np.random.uniform(0.1, 1.0, (self.N, self.K))
        
        # Reset counters and history
        self.count = 0
        self.rate_history = []
        self.interference_history = []
        self.power_history = []
        
        # Initialize observations for all agents
        observations = {}
        infos = {}
        
        # Calculate initial rates with zero power
        initial_power = np.zeros(self.N)
        initial_rates = self.get_rate(self.H, self.precoding, initial_power)
        
        for i, agent in enumerate(self.possible_agents):
            observations[agent] = self._calculate_local_observation(
                i, initial_power[i], initial_rates, self.sinr
            )
            infos[agent] = {
                "mobility_factor": self.mobility_factor,
                "traffic_load": self.traffic_load,
                "channel_age": self.channel_age,
                "agent_id": agent
            }
        
        return observations, infos
    
    def step(self, actions: Dict[str, int]) -> Tuple[Dict[str, np.ndarray], Dict[str, float], Dict[str, bool], Dict[str, bool], Dict[str, dict]]:
        """
        Execute one step in the multi-agent environment
        
        Args:
            actions: Dictionary of actions for each agent
            
        Returns:
            observations: Dictionary of observations for each agent
            rewards: Dictionary of rewards for each agent (same global reward for all)
            terminations: Dictionary of termination flags for each agent
            truncations: Dictionary of truncation flags for each agent
            infos: Dictionary of info for each agent
        """
        # Convert actions to power allocation
        power_allocation = np.zeros(self.N)
        for i, agent in enumerate(self.possible_agents):
            if agent in actions:
                power_allocation[i] = self.action_value[actions[agent]]
            else:
                power_allocation[i] = self.action_value[0]  # Default to minimum power
        
        self.time_step += 1
        
        # Update dynamic conditions
        self._update_mobility()
        self._update_traffic_patterns()
        self._update_channel_aging()
        
        # Calculate rates with current power allocation
        downlink_rates = self.get_rate(self.H, self.precoding, power_allocation)
        self.rate_history.append(downlink_rates)
        self.power_history.append(np.sum(power_allocation))
        
        # Calculate global reward
        global_reward = self._calculate_global_reward(downlink_rates, power_allocation)
        
        # Calculate observations for all agents
        observations = {}
        rewards = {}
        terminations = {}
        truncations = {}
        infos = {}
        
        for i, agent in enumerate(self.possible_agents):
            # Calculate local observation
            observations[agent] = self._calculate_local_observation(
                i, power_allocation[i], downlink_rates, self.sinr
            )
            
            # All agents receive the same global reward
            rewards[agent] = global_reward
            
            # Termination and truncation logic
            terminated = self.time_step >= 100  # Episode length limit
            truncated = self.time_step >= 100
            
            terminations[agent] = terminated
            truncations[agent] = truncated
            
            # Info for each agent
            infos[agent] = {
                "downlink_rate": downlink_rates[i] if i < len(downlink_rates) else 0.0,
                "mobility_factor": self.mobility_factor,
                "traffic_load": self.traffic_load,
                "channel_age": self.channel_age,
                "interference_level": np.mean(self.sinr[:, i]) if i < self.sinr.shape[1] else 0.0,
                "power_efficiency": downlink_rates[i] / (power_allocation[i] + 1e-6) if i < len(downlink_rates) else 0.0,
                "agent_id": agent,
                "global_sum_rate": np.sum(downlink_rates),
                "total_power": np.sum(power_allocation)
            }
        
        self.count += 1
        
        return observations, rewards, terminations, truncations, infos
    
    def render(self):
        """Render the environment (placeholder for future implementation)"""
        if self.render_mode == "human":
            print(f"Time step: {self.time_step}, Global sum-rate: {np.sum(self.rate_history[-1]) if self.rate_history else 0.0}")
    
    def close(self):
        """Close the environment"""
        pass
    
    def get_env_info(self):
        """Get comprehensive environment information"""
        return {
            "num_agents": self.N,
            "agent_names": self.possible_agents,
            "observation_space_dim": self.observation_spaces[self.possible_agents[0]].shape[0],
            "action_space_size": self.action_num,
            "features_enabled": {
                "mobility": self.enable_mobility,
                "traffic_patterns": self.enable_traffic_patterns,
                "channel_aging": self.enable_channel_aging,
                "interference_coordination": self.enable_interference_coordination
            },
            "current_state": {
                "mobility_factor": self.mobility_factor,
                "traffic_load": self.traffic_load,
                "channel_age": self.channel_age,
                "time_step": self.time_step
            }
        }
