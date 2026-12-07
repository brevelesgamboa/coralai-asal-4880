"""Optional file IPC at completed-update boundaries for the existing GGUI runner."""
import json
import os
from pathlib import Path
import time


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


class InteractiveControl:
    def __init__(self, directory, run_dir, metadata, state):
        self.directory, self.run_dir = Path(directory), Path(run_dir)
        self.metadata, self.state = metadata, state
        self.stopped = False
        self.last_frame_time = 0
        self.frame_update = 0
        self.paused = False
        launch = self.directory.parent / "launch.json"
        self.metadata["interactive"] = json.loads(launch.read_text())
        self.metadata["execution_id"] = self.directory.parent.name
        self.metadata["interactive_capture"] = "Passive live-state copies after complete updates; IPC and rendering can affect scheduling"
        self.publish(0, "running", force=True)

    def publish(self, update, status, force=False):
        import torch
        now = time.monotonic()
        if force or now - self.last_frame_time >= .1:
            temporary = self.directory / "live_state.tmp"
            torch.save({"state": self.state.detach().cpu(), "completed_updates": update,
                        "execution_id": self.metadata["execution_id"]}, temporary)
            temporary.replace(self.directory / "live_state.pt")
            self.frame_update = update
            self.last_frame_time = now
        self.metadata.update(status=status, completed_steps=update)
        atomic_json(self.run_dir / "meta.json", self.metadata)
        atomic_json(self.directory / "status.json", {
            "status": status, "completed_updates": update, "frame_update": self.frame_update,
            "execution_id": self.metadata["execution_id"],
            "physics_contract": self.metadata["physics_contract"],
        })

    def gate(self, update):
        """A paused/stopped worker never enters the next numerical update."""
        while True:
            request = json.loads((self.directory / "request.json").read_text())
            owner = self.metadata["interactive"].get("owner_pid")
            if owner is not None:
                try:
                    os.kill(owner, 0)
                except ProcessLookupError:
                    request = {"action": "stop"}
            action = request["action"]
            if action == "stop":
                self.stopped = True
                self.publish(update, "stopping", force=True)
                return False
            if action == "resume":
                if self.paused:
                    self.publish(update, "running")
                    self.paused = False
                return True
            if action != "pause":
                raise ValueError(f"Unknown interactive action: {action}")
            if not self.paused:
                self.publish(update, "paused", force=True)
                self.paused = True
            time.sleep(.03)

    def finish(self, update, status):
        self.publish(update, status, force=True)
