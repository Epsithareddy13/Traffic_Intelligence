"""
Feature E: Multi-Intersection Green Wave Coordinator
Coordinates multiple sequential intersections along an arterial corridor
to create continuous green waves for emergency vehicles and heavy traffic clusters.
"""
import time
from typing import Dict, List, Optional, Any
from config import GREEN_WAVE_CONFIG
from modules.signal_controller import TrafficSignalController

class GreenWaveCorridor:
    """
    Coordinates traffic controllers across sequential intersections.
    E.g. Intersection-1 -> Arterial Link -> Intersection-2.
    """
    def __init__(self, controllers: Dict[str, TrafficSignalController]):
        self.controllers = controllers
        self.active_waves: List[Dict[str, Any]] = []
        self.corridor_distance = GREEN_WAVE_CONFIG["INTERSECTION_DISTANCE_PX"]
        self.cruise_speed = GREEN_WAVE_CONFIG["SPEED_PX_PER_SEC"]
        self.lead_buffer = GREEN_WAVE_CONFIG["LEAD_TIME_BUFFER_SEC"]

    def dispatch_emergency_green_wave(
        self,
        source_intersection_id: str,
        target_intersection_id: str,
        target_lane_id: str,
        emergency_vehicle_id: int,
        current_speed: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Dispatches a synchronized green wave request from source to downstream target intersection.
        Calculates ETA and schedules preemptive green window.
        """
        speed = current_speed if (current_speed and current_speed > 20.0) else self.cruise_speed
        travel_time_sec = self.corridor_distance / speed
        now = time.time()
        eta_time = now + travel_time_sec
        trigger_time = eta_time - self.lead_buffer

        wave_mission = {
            "mission_id": f"WAVE-{int(now * 1000) % 100000}",
            "source_int": source_intersection_id,
            "target_int": target_intersection_id,
            "target_lane": target_lane_id,
            "vehicle_id": emergency_vehicle_id,
            "dispatch_time": now,
            "eta_sec": round(travel_time_sec, 1),
            "trigger_time": trigger_time,
            "status": "DISPATCHED", # DISPATCHED -> SYNCHRONIZING -> ACTIVE -> COMPLETED
            "preemption_fired": False
        }

        # Avoid redundant duplicate missions for same vehicle
        for existing in self.active_waves:
            if existing["vehicle_id"] == emergency_vehicle_id and existing["status"] != "COMPLETED":
                return existing

        self.active_waves.append(wave_mission)
        return wave_mission

    def update(self, current_time: float) -> List[Dict[str, Any]]:
        """
        Checks active green wave missions and triggers downstream signal controllers when ETA window arrives.
        """
        active_events = []

        for wave in self.active_waves:
            if wave["status"] == "COMPLETED":
                continue

            target_int_id = wave["target_int"]
            target_controller = self.controllers.get(target_int_id)

            # Check if it is time to engage preemption on downstream intersection
            if current_time >= wave["trigger_time"] and not wave["preemption_fired"]:
                if target_controller:
                    target_controller.trigger_emergency_preemption(wave["target_lane"])
                    wave["preemption_fired"] = True
                    wave["status"] = "SYNCHRONIZING"
                    active_events.append({
                        "event": "GREEN_WAVE_SYNCHRONIZED",
                        "mission": wave,
                        "message": f"Intersection {target_int_id} set to preemptive GREEN for approaching Ambulance #{wave['vehicle_id']}"
                    })

            # Check if vehicle has arrived and cleared
            if current_time >= (wave["trigger_time"] + wave["eta_sec"] + 10.0):
                wave["status"] = "COMPLETED"
                if target_controller:
                    target_controller.clear_emergency_preemption()
                active_events.append({
                    "event": "CORRIDOR_CLEARED",
                    "mission": wave,
                    "message": f"Corridor cleared by Ambulance #{wave['vehicle_id']} - standard dynamic timing resumed."
                })

        return active_events

    def get_active_missions(self) -> List[Dict[str, Any]]:
        return [w for w in self.active_waves if w["status"] != "COMPLETED"]
