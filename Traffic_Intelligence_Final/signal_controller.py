"""
Adaptive Traffic Signal Controller Module
Implements safety-aware dynamic traffic signal optimization using weighted priority scoring,
starvation prevention, emergency vehicle preemption, and fixed-time benchmarking mode.
Guarantees zero simultaneous conflicting greens with safe yellow and all-red clearance intervals.
"""
import time
from typing import Dict, Any, Optional, List, Tuple
from config import SIGNAL_TIMING
from database import log_signal_phase

class TrafficSignalController:
    """
    Finite State Machine for a 4-way intersection:
    Phases: 'GREEN' -> 'YELLOW' -> 'ALL_RED' -> (Next) 'GREEN'
    """
    APPROACHES = ["north", "east", "south", "west"]

    def __init__(self, mode: str = "adaptive"):
        self.mode = mode                                   # 'adaptive' or 'fixed'
        self.current_approach: str = "north"               # Currently active approach
        self.current_phase: str = "GREEN"                  # 'GREEN', 'YELLOW', 'ALL_RED'
        
        # Timing parameters (seconds)
        self.min_green: float = SIGNAL_TIMING["MIN_GREEN_SEC"]
        self.max_green: float = SIGNAL_TIMING["MAX_GREEN_SEC"]
        self.yellow_duration: float = SIGNAL_TIMING["YELLOW_SEC"]
        self.all_red_duration: float = SIGNAL_TIMING["ALL_RED_SEC"]
        self.fixed_green: float = SIGNAL_TIMING["DEFAULT_FIXED_GREEN_SEC"]
        
        # Scoring weights
        self.weight_queue: float = SIGNAL_TIMING["WEIGHT_QUEUE"]
        self.weight_wait: float = SIGNAL_TIMING["WEIGHT_WAIT"]
        self.weight_congestion: float = SIGNAL_TIMING["WEIGHT_CONGESTION"]
        self.weight_emergency: float = SIGNAL_TIMING["WEIGHT_EMERGENCY"]
        self.starvation_threshold: float = SIGNAL_TIMING["STARVATION_THRESHOLD_SEC"]
        self.starvation_boost: float = SIGNAL_TIMING["STARVATION_BOOST"]

        # State tracking
        self.phase_start_time: float = time.time()
        self.allocated_duration: float = self.min_green
        self.next_approach: str = "east"
        self.last_decision_reason: str = "System startup initialization."
        self.decision_logs: List[Dict[str, str]] = []
        
        # Approach wait timers (tracks how long each approach has been waiting without green)
        self.approach_wait_start: Dict[str, float] = {app: time.time() for app in self.APPROACHES}
        self.approach_wait_start["north"] = time.time()

        # Emergency preemption request
        self.emergency_approach: Optional[str] = None
        self.emergency_requested: bool = False

    def update_settings(self, min_green: float, max_green: float, yellow: float,
                        all_red: float, weight_q: float, weight_w: float):
        """Updates configurable parameters dynamically from settings panel."""
        self.min_green = max(5.0, min_green)
        self.max_green = max(self.min_green + 5.0, max_green)
        self.yellow_duration = max(2.0, yellow)
        self.all_red_duration = max(1.0, all_red)
        self.weight_queue = weight_q
        self.weight_wait = weight_w

    def set_mode(self, new_mode: str):
        """Switches between 'adaptive' and 'fixed' modes."""
        if new_mode in ("adaptive", "fixed"):
            self.mode = new_mode
            self._log_decision(f"Signal mode switched to {new_mode.upper()}.")

    def request_emergency_priority(self, approach: str):
        """
        Requests emergency preemption for an approach.
        Enforces safety: does NOT switch directly to green; initiates safe yellow clearance.
        """
        if approach in self.APPROACHES:
            self.emergency_approach = approach
            self.emergency_requested = True
            
            # If approach is already green, extend its green time
            if self.current_approach == approach and self.current_phase == "GREEN":
                elapsed = time.time() - self.phase_start_time
                self.allocated_duration = max(self.allocated_duration, elapsed + 15.0)
                self._log_decision(f"Emergency Priority: Extended GREEN on {approach.upper()} approach.")
            elif self.current_phase == "GREEN":
                # Currently another approach is green; safely transition to YELLOW immediately
                self.allocated_duration = 0.0 # Force phase transition on next tick
                self._log_decision(f"Emergency Preemption: Initiated clearance for emergency on {approach.upper()}.")

    def calculate_priority_score(self, approach: str, approach_summary: Dict[str, Any],
                                 congestion_severity: int = 1) -> Tuple[float, str]:
        """
        Calculates priority score using the formula:
        P_i = w_q * Queue + w_w * Wait + w_c * Congestion + E_i (+ Starvation Bonus)
        """
        queue_count = approach_summary.get("queue_count", 0)
        pce = approach_summary.get("pce_score", float(queue_count))
        
        # Elapsed wait time since this approach last received green
        wait_time = time.time() - self.approach_wait_start.get(approach, time.time())
        
        # Check emergency
        has_emergency = (approach == self.emergency_approach) or approach_summary.get("has_emergency", False)
        emergency_val = self.weight_emergency if has_emergency else 0.0

        # Check starvation
        starvation_val = self.starvation_boost if (wait_time > self.starvation_threshold) else 0.0

        score = (
            (self.weight_queue * pce) +
            (self.weight_wait * wait_time) +
            (self.weight_congestion * congestion_severity) +
            emergency_val +
            starvation_val
        )

        reason = (f"Q={pce:.1f} (wt={self.weight_queue}), Wait={wait_time:.1f}s (wt={self.weight_wait}), "
                  f"Cong={congestion_severity}" +
                  (f", EMERGENCY=+{emergency_val:.0f}" if emergency_val > 0 else "") +
                  (f", STARVATION=+{starvation_val:.0f}" if starvation_val > 0 else ""))
        
        return round(score, 2), reason

    def allocate_green_duration(self, priority_score: float, queue_count: int) -> float:
        """
        Allocates dynamic green duration:
        G = clamp(MIN_GREEN + scale * Priority, MIN_GREEN, MAX_GREEN)
        """
        if self.mode == "fixed":
            return self.fixed_green

        # Dynamic allocation
        # Extra 2.0 seconds per priority unit above base
        scaled = self.min_green + (priority_score * 0.8)
        # Cap between min and max green limits
        duration = max(self.min_green, min(self.max_green, scaled))
        return round(duration, 1)

    def tick(self, approach_summaries: Dict[str, Dict[str, Any]],
             congestion_report: Dict[str, Any]) -> Dict[str, Any]:
        """
        Main execution tick called every frame / interval.
        Updates phase timings, manages transitions, and allocates dynamic green times.
        """
        now = time.time()
        elapsed = now - self.phase_start_time

        # Check if current phase has expired
        if elapsed >= self.allocated_duration:
            self._transition_phase(approach_summaries, congestion_report)

        remaining = max(0.0, self.allocated_duration - (time.time() - self.phase_start_time))

        return {
            "mode": self.mode,
            "active_approach": self.current_approach,
            "phase": self.current_phase,
            "remaining_seconds": round(remaining, 1),
            "allocated_duration": round(self.allocated_duration, 1),
            "next_approach": self.next_approach,
            "signals": self.get_signal_states(),
            "reason": self.last_decision_reason
        }

    def _transition_phase(self, approach_summaries: Dict[str, Dict[str, Any]],
                          congestion_report: Dict[str, Any]):
        """Executes safe state transitions: GREEN -> YELLOW -> ALL_RED -> NEXT GREEN."""
        now = time.time()

        if self.current_phase == "GREEN":
            # Transition to YELLOW for current approach
            self.current_phase = "YELLOW"
            self.allocated_duration = self.yellow_duration
            self.phase_start_time = now
            log_signal_phase(self.current_approach, "YELLOW", self.yellow_duration, self.mode, "Caution transition")

        elif self.current_phase == "YELLOW":
            # Transition to ALL_RED safety clearance interval
            self.current_phase = "ALL_RED"
            self.allocated_duration = self.all_red_duration
            self.phase_start_time = now
            log_signal_phase("all", "ALL_RED", self.all_red_duration, self.mode, "Clearance interval")

        elif self.current_phase == "ALL_RED":
            # Determine next approach and switch to GREEN
            next_app, green_time, decision_reason = self._select_next_approach(approach_summaries, congestion_report)
            
            self.current_approach = next_app
            self.current_phase = "GREEN"
            self.allocated_duration = green_time
            self.phase_start_time = now
            self.approach_wait_start[next_app] = now
            
            # Reset emergency preemption if it was granted
            if self.emergency_approach == next_app:
                self.emergency_approach = None
                self.emergency_requested = False

            # Determine tentative next approach for UI preview
            curr_idx = self.APPROACHES.index(next_app)
            self.next_approach = self.APPROACHES[(curr_idx + 1) % len(self.APPROACHES)]

            self.last_decision_reason = decision_reason
            self._log_decision(decision_reason)
            log_signal_phase(self.current_approach, "GREEN", green_time, self.mode, decision_reason)

    def _select_next_approach(self, approach_summaries: Dict[str, Dict[str, Any]],
                              congestion_report: Dict[str, Any]) -> Tuple[str, float, str]:
        """Selects the next approach to receive GREEN."""
        # 1. FIXED-TIME MODE: Simple round-robin cycle
        if self.mode == "fixed":
            curr_idx = self.APPROACHES.index(self.current_approach)
            next_app = self.APPROACHES[(curr_idx + 1) % len(self.APPROACHES)]
            reason = f"Fixed-Time Cycle: Assigned {next_app.upper()} green for fixed {self.fixed_green:.0f}s."
            return next_app, self.fixed_green, reason

        # 2. ADAPTIVE MODE: Priority Score Evaluation
        # If emergency requested, highest priority is emergency approach
        if self.emergency_approach and self.emergency_approach in self.APPROACHES:
            app = self.emergency_approach
            duration = min(self.max_green, max(self.min_green + 10.0, 25.0))
            reason = f"EMERGENCY OVERRIDE: {app.upper()} priority granted for approaching emergency vehicle."
            return app, duration, reason

        scores = {}
        reasons = {}
        for app in self.APPROACHES:
            summary = approach_summaries.get(app, {})
            app_cong = congestion_report.get("approaches", {}).get(app, {})
            severity = app_cong.get("severity", 1)
            score, s_reason = self.calculate_priority_score(app, summary, severity)
            scores[app] = score
            reasons[app] = s_reason

        # Candidate approaches (prefer approaches other than the one that just had green, unless others empty)
        other_approaches = [app for app in self.APPROACHES if app != self.current_approach]
        
        # Pick approach with highest priority score among other approaches
        best_app = max(other_approaches, key=lambda a: scores[a])
        best_score = scores[best_app]

        # Calculate allocated green time
        summary = approach_summaries.get(best_app, {})
        queue_count = summary.get("queue_count", 0)
        allocated_green = self.allocate_green_duration(best_score, queue_count)

        detail_str = ", ".join([f"{a.upper()}={scores[a]:.1f}" for a in self.APPROACHES])
        reason = (f"Adaptive Selection: {best_app.upper()} chosen (Score: {best_score:.1f}) -> "
                  f"Allocated {allocated_green:.0f}s green. Details: [{detail_str}]")

        return best_app, allocated_green, reason

    def get_signal_states(self) -> Dict[str, str]:
        """
        Returns signal color ('RED', 'YELLOW', 'GREEN') for each of the 4 approaches.
        Guarantees safety: only active approach can be GREEN or YELLOW.
        """
        states = {}
        for app in self.APPROACHES:
            if self.current_phase == "ALL_RED":
                states[app] = "RED"
            elif app == self.current_approach:
                states[app] = self.current_phase
            else:
                states[app] = "RED"
        return states

    def _log_decision(self, text: str):
        """Maintains explainability log history for frontend."""
        entry = {
            "timestamp": time.strftime("%H:%M:%S"),
            "text": text
        }
        self.decision_logs.insert(0, entry)
        if len(self.decision_logs) > 25:
            self.decision_logs.pop()

    def get_decision_history(self) -> List[Dict[str, str]]:
        return list(self.decision_logs)
