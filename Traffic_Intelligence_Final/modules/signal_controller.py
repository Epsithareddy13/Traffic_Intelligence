"""
Adaptive Traffic Signal Controller
Implements dynamic green light timing based on PCE lane density and
Emergency Vehicle Preemption (instant green priority).
"""
import time
from typing import Dict, List, Optional
from config import SIGNAL_TIMING

class SignalState:
    GREEN = "GREEN"
    YELLOW = "YELLOW"
    ALL_RED = "ALL_RED"

class TrafficSignalController:
    """
    Controls dynamic signal phases for a single intersection.
    Phases can be individual lanes or grouped directions (e.g. ['lane_north', 'lane_east', ...]).
    """
    def __init__(self, intersection_id: str, phase_lanes: List[str]):
        self.intersection_id = intersection_id
        self.phase_lanes = phase_lanes # Ordered list of lane IDs controlled
        self.current_phase_index = 0
        self.state = SignalState.GREEN
        self.time_in_state = 0.0
        self.allocated_duration = float(SIGNAL_TIMING["MIN_GREEN_SEC"])
        
        # Priority preemption state
        self.preemption_lane: Optional[str] = None
        self.preemption_active = False
        self.audio_high_alert = False
        self.audio_alert_timer = 0.0

        # Diagnostics & metrics
        self.total_cycles = 0
        self.last_switch_time = time.time()

    @property
    def active_lane_id(self) -> str:
        return self.phase_lanes[self.current_phase_index]

    def get_signal_for_lane(self, lane_id: str) -> str:
        """Returns 'GREEN', 'YELLOW', or 'RED' for a specific lane."""
        if lane_id == self.active_lane_id:
            return self.state
        return "RED"

    def compute_dynamic_green(self, pce_score: float, max_wait_sec: float = 0.0) -> float:
        """
        Dynamically computes green light duration based on vehicle PCE load.
        Formula: clamp(Min, Base + (Alpha * PCE) + (Beta * WaitBonus), Max)
        """
        base = SIGNAL_TIMING["BASE_GREEN_SEC"]
        alpha = SIGNAL_TIMING["ALPHA_PCE"]
        wait_bonus = max_wait_sec * SIGNAL_TIMING["MAX_IDLE_WAIT_BONUS"]
        
        raw_duration = base + (alpha * pce_score) + wait_bonus
        clamped = max(SIGNAL_TIMING["MIN_GREEN_SEC"], min(raw_duration, SIGNAL_TIMING["MAX_GREEN_SEC"]))
        return round(clamped, 1)

    def trigger_emergency_preemption(self, emergency_lane_id: str):
        """Called when an emergency vehicle is spotted or siren located in a lane."""
        if emergency_lane_id not in self.phase_lanes:
            return

        self.preemption_lane = emergency_lane_id
        self.preemption_active = True

        # If already green on this lane, extend it
        if self.active_lane_id == emergency_lane_id and self.state == SignalState.GREEN:
            self.allocated_duration = max(self.allocated_duration, 25.0)
        elif self.state == SignalState.GREEN:
            # Force transition to Yellow immediately to clear intersection safely
            self.state = SignalState.YELLOW
            self.time_in_state = 0.0
            self.allocated_duration = float(SIGNAL_TIMING["YELLOW_SEC"])

    def clear_emergency_preemption(self):
        """Called when the emergency vehicle has cleared the intersection."""
        self.preemption_active = False
        self.preemption_lane = None

    def set_audio_alert(self, active: bool, duration: float = 10.0):
        """Feature A: siren heard -> sets high alert."""
        self.audio_high_alert = active
        self.audio_alert_timer = duration if active else 0.0

    def update(self, dt: float, lane_pce_map: Dict[str, float], lane_wait_map: Optional[Dict[str, float]] = None) -> Dict[str, any]:
        """
        Update the signal state machine by dt (seconds).
        Returns a dict of current status.
        """
        if lane_wait_map is None:
            lane_wait_map = {}

        self.time_in_state += dt
        if self.audio_alert_timer > 0:
            self.audio_alert_timer = max(0.0, self.audio_alert_timer - dt)
            if self.audio_alert_timer == 0.0:
                self.audio_high_alert = False

        # State transition logic
        if self.state == SignalState.GREEN:
            # Check if duration expired or if preemption wants another lane
            should_switch = (self.time_in_state >= self.allocated_duration)
            if self.preemption_active and self.preemption_lane != self.active_lane_id:
                should_switch = True

            if should_switch:
                self.state = SignalState.YELLOW
                self.time_in_state = 0.0
                self.allocated_duration = float(SIGNAL_TIMING["YELLOW_SEC"])

        elif self.state == SignalState.YELLOW:
            if self.time_in_state >= self.allocated_duration:
                self.state = SignalState.ALL_RED
                self.time_in_state = 0.0
                self.allocated_duration = float(SIGNAL_TIMING["ALL_RED_SEC"])

        elif self.state == SignalState.ALL_RED:
            if self.time_in_state >= self.allocated_duration:
                # Transition to next phase
                if self.preemption_active and self.preemption_lane in self.phase_lanes:
                    self.current_phase_index = self.phase_lanes.index(self.preemption_lane)
                else:
                    # Choose next lane: prioritize highest waiting PCE or simple round-robin
                    self._pick_next_phase(lane_pce_map)

                self.state = SignalState.GREEN
                self.time_in_state = 0.0
                active_pce = lane_pce_map.get(self.active_lane_id, 0.0)
                active_wait = lane_wait_map.get(self.active_lane_id, 0.0)
                self.allocated_duration = self.compute_dynamic_green(active_pce, active_wait)
                self.total_cycles += 1

        remaining = max(0.0, self.allocated_duration - self.time_in_state)
        return {
            "intersection_id": self.intersection_id,
            "active_lane": self.active_lane_id,
            "state": self.state,
            "time_in_state": round(self.time_in_state, 1),
            "allocated_duration": round(self.allocated_duration, 1),
            "remaining_seconds": round(remaining, 1),
            "preemption_active": self.preemption_active,
            "preemption_lane": self.preemption_lane,
            "audio_alert": self.audio_high_alert
        }

    def _pick_next_phase(self, lane_pce_map: Dict[str, float]):
        """
        Smart phase selection:
        Find the lane with significant PCE demand, or advance round-robin.
        """
        num_lanes = len(self.phase_lanes)
        best_index = (self.current_phase_index + 1) % num_lanes
        highest_pce = lane_pce_map.get(self.phase_lanes[best_index], 0.0)

        # Look for heavy queues
        for offset in range(1, num_lanes):
            idx = (self.current_phase_index + offset) % num_lanes
            pce = lane_pce_map.get(self.phase_lanes[idx], 0.0)
            if pce > highest_pce * 1.5: # Significantly heavier lane gets priority
                highest_pce = pce
                best_index = idx

        self.current_phase_index = best_index
