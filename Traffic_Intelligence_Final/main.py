"""
Main Entry Point: Intelligent Multi-Modal Vehicle Traffic Management System
Integrates:
- Lane-wise vehicle counting & PCE density calculation
- Adaptive Dynamic Signal Timing
- Feature A: Audio Siren + Vision Emergency Preemption
- Feature B: Congestion & Deadlock (Gridlock) Alerting
- Feature C: Red Light & Wrong-Way Violation Logging + Snapshot Evidence
- Feature E: Multi-Intersection Connected "Green Wave" Synchronization
"""
import sys
import time
import argparse
from pathlib import Path
import cv2
import numpy as np

from config import SNAPSHOT_DIR, AUDIO_SAMPLES_DIR
from simulation.traffic_world import TrafficWorld
from modules.audio_siren import SirenDetector, create_synthetic_siren_wav

def run_interactive_system(headless: bool = False, max_frames: int = 0):
    """
    Runs the main simulation loop with full Computer Vision telemetry.
    """
    print("=" * 70)
    print("  INTELLIGENT MULTI-MODAL TRAFFIC MANAGEMENT & GREEN WAVE SYSTEM")
    print("=" * 70)
    print("[INIT] Loading traffic environment and neural vision pipelines...")
    
    world = TrafficWorld(width=1280, height=720)
    
    print("[INIT] System ready!")
    print("\nInteractive Hotkeys:")
    print("  [A] - Spawn Ambulance + Siren Detection + Green Wave (Feat A & E)")
    print("  [V] - Spawn Red-Light Violator -> Logs Snapshot to /snapshots (Feat C)")
    print("  [W] - Spawn Wrong-Way Driver -> Checks Lane Heading Vector (Feat C)")
    print("  [C] - Induce Gridlock -> Tests Vehicle Velocity & Wait Alarms (Feat B)")
    print("  [S] - Test Siren Audio Detector directly")
    print("  [SPACE] - Pause/Resume | [Q/ESC] - Quit")
    print("=" * 70)

    window_name = "AI Traffic Management & Green Wave System"
    if not headless:
        try:
            cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        except Exception as e:
            print(f"[WARN] Unable to open GUI window ({e}). Switching to Headless Mode.")
            headless = True

    fps = 30
    dt = 1.0 / fps
    frame_count = 0
    start_time = time.time()

    try:
        while True:
            loop_start = time.time()

            # 1. Render physical world onto BGR canvas
            canvas = world.render_canvas()

            # 2. Update world physics, detectors, and signal states
            world.update(dt, current_frame_bgr=canvas)
            frame_count += 1

            # 3. Interactive display or Headless logging
            if not headless:
                cv2.imshow(window_name, canvas)
                key = cv2.waitKey(int(dt * 1000)) & 0xFF

                if key in (ord('q'), ord('Q'), 27): # ESC or Q
                    print("[EXIT] User requested shutdown.")
                    break
                elif key == ord('a') or key == ord('A'):
                    world.trigger_ambulance()
                elif key == ord('v') or key == ord('V'):
                    world.trigger_red_light_violator()
                elif key == ord('w') or key == ord('W'):
                    world.trigger_wrong_way_driver()
                elif key == ord('c') or key == ord('C'):
                    world.trigger_gridlock_induction()
                elif key == ord(' '):
                    world.is_paused = not world.is_paused
                    print(f"[STATUS] Paused: {world.is_paused}")
                elif key == ord('s') or key == ord('S'):
                    detector = SirenDetector()
                    wav_file = world.siren_wav_path
                    is_siren, conf, freq = detector.analyze_wav_file(wav_file)
                    print(f"\n[AUDIO SIREN TEST] Siren Detected: {is_siren} | Confidence: {conf*100:.1f}% | Pitch: {freq} Hz")
            else:
                # Automated event injection for headless test runs
                if frame_count == 30:
                    print("[HEADLESS TEST] Frame 30: Spawning Ambulance & Green Wave...")
                    world.trigger_ambulance()
                elif frame_count == 70:
                    print("[HEADLESS TEST] Frame 70: Spawning Red-Light Violator...")
                    world.trigger_red_light_violator()
                elif frame_count == 110:
                    print("[HEADLESS TEST] Frame 110: Spawning Wrong-Way Vehicle...")
                    world.trigger_wrong_way_driver()
                elif frame_count == 150:
                    print("[HEADLESS TEST] Frame 150: Inducing Lane Gridlock...")
                    world.trigger_gridlock_induction()

                time.sleep(0.01) # fast simulation

            if max_frames > 0 and frame_count >= max_frames:
                print(f"[HEADLESS TEST] Completed {max_frames} frames benchmark.")
                # Save snapshot of canvas
                sample_out = SNAPSHOT_DIR / "simulation_output.jpg"
                cv2.imwrite(str(sample_out), canvas)
                print(f"[HEADLESS TEST] Saved final canvas frame to: {sample_out}")
                break

    except KeyboardInterrupt:
        print("\n[STOP] Process interrupted by user.")
    finally:
        if not headless:
            cv2.destroyAllWindows()

        # Print Final Telemetry Summary
        elapsed = time.time() - start_time
        print("\n" + "=" * 70)
        print("                  SYSTEM SESSION SUMMARY")
        print("=" * 70)
        print(f"Total Frames Processed : {frame_count} ({frame_count/max(1, elapsed):.1f} FPS)")
        print(f"Total Violations Logged : {len(world.violation_detector.violations_log)}")
        for i, v in enumerate(world.violation_detector.violations_log[-5:], 1):
            print(f"  {i}. {v['violation_type']} by Track ID #{v['track_id']} at {v['time']}")
        print(f"Snapshots Stored in     : {SNAPSHOT_DIR}")
        print(f"Violation Log JSON      : {world.violation_detector.log_path}")
        print("=" * 70)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smart Traffic Management & Green Wave")
    parser.add_argument("--headless", action="store_true", help="Run without opening GUI window")
    parser.add_argument("--frames", type=int, default=0, help="Number of frames to process before exiting (0 for continuous)")
    args = parser.parse_args()

    run_interactive_system(headless=args.headless, max_frames=args.frames)
